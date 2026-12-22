import json
import os
import re
import secrets
import shutil
import subprocess
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote, urlsplit

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import progress
from app.auth import CurrentUser, current_user
from app.config import Settings, get_settings
from app.db import SessionLocal, get_session
from app.models import Chart, LibraryEntry, Song, SongStatus
from app.pipeline.chart import bar_cells, bar_row, line_kind, parse_chordpro
from app.youtube import parse_youtube_id

HERE = Path(__file__).parent

UPLOAD_EXTS = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".webm"}
UPLOAD_CHUNK = 64 * 1024
MAX_UPLOAD_DURATION = 1800.0  # 30 minutes

# TODO(security): Auth uses Cloudflare Access JWT headers (no session cookies), so state-changing
# POST requests rely on CF Access + strict same-origin Origin header checks instead of CSRF cookies.
# TODO(security): Malware scanning/CDR on uploaded audio is omitted for this private single-user app;
# uploads are extension + magic-byte + ffprobe validated, stored non-executable outside the web root.

app = FastAPI(title="unplug", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
templates = Jinja2Templates(directory=HERE / "templates")


@app.middleware("http")
async def _security_middleware(request: Request, call_next):
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        origin = request.headers.get("origin")
        host = request.headers.get("host")
        if origin and host:
            origin_host = urlsplit(origin).netloc.lower()
            if origin_host != host.lower():
                from fastapi.responses import JSONResponse
                return JSONResponse({"detail": "Cross-origin request denied."}, status_code=403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; object-src 'none'; frame-ancestors 'none'"
    )
    return response


def _static_version() -> str:
    """A short fingerprint of the static files so browsers fetch updated assets automatically."""
    import hashlib

    digest = hashlib.sha256()
    for path in sorted((HERE / "static").iterdir()):
        if path.is_file():
            digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()[:10]


templates.env.globals["static_version"] = _static_version()
templates.env.filters["line_kind"] = line_kind
templates.env.filters["bar_cells"] = bar_cells
templates.env.filters["bar_row"] = bar_row

PENDING = (SongStatus.queued, SongStatus.processing)
STALE_AFTER = timedelta(minutes=30)


@app.exception_handler(HTTPException)
async def _friendly_errors(request: Request, exc: HTTPException):
    if exc.status_code in (400, 403, 404, 409, 413, 429, 503) and "text/html" in request.headers.get("accept", ""):
        return templates.TemplateResponse(request, "error.html", {"message": exc.detail, "user": None},
                                          status_code=exc.status_code)
    return await http_exception_handler(request, exc)


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


def _send_task(song_id: int) -> None:
    from app.tasks import process_song

    process_song.delay(song_id)


def _enqueue(song_id: int) -> None:
    """Send the job; if the broker is unreachable, mark the song failed so it can be retried."""
    try:
        _send_task(song_id)
    except Exception as exc:
        with SessionLocal() as s:
            s.execute(update(Song).where(Song.id == song_id).values(
                status=SongStatus.failed, error=f"Could not queue job: {type(exc).__name__}"))
            s.commit()


def _status_info(session: Session, song: Song) -> dict:
    pos = _queue_position(session, song)
    return {"pos": pos, "wait": progress.queue_wait(session, pos) if pos else None,
            "prog": progress.progress(session, song), "fmt": progress.fmt}


def _queue_position(session: Session, song: Song) -> int | None:
    if song.status != SongStatus.queued:
        return None
    ahead = session.scalar(
        select(func.count()).select_from(Song)
        .where(Song.status == SongStatus.queued, Song.queued_at < song.queued_at)
    )
    return ahead + 1


def _matches_audio_magic(ext: str, head: bytes) -> bool:
    if len(head) < 4:
        return False
    if ext == ".mp3":
        return head.startswith(b"ID3") or (head[0] == 0xFF and (head[1] & 0xE0) == 0xE0)
    if ext == ".wav":
        return len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE"
    if ext == ".flac":
        return head.startswith(b"fLaC")
    if ext in (".ogg", ".opus"):
        return head.startswith(b"OggS")
    if ext == ".m4a":
        return len(head) >= 8 and head[4:8] == b"ftyp"
    if ext == ".webm":
        return head.startswith(b"\x1a\x45\xdf\xa3")
    return False


def _probe_audio_duration(path: Path) -> float | None:
    """Use ffprobe when available to verify an audio stream exists and get duration (seconds)."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe, "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=codec_type:format=duration",
                "-of", "json",
                str(path),
            ],
            shell=False,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        raise HTTPException(400, "That file does not appear to be valid audio.")
    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise HTTPException(400, "That file does not appear to be valid audio.")
    if not info.get("streams"):
        raise HTTPException(400, "No audio stream found in that file.")
    raw_dur = (info.get("format") or {}).get("duration")
    if raw_dur is None:
        return None
    try:
        dur = float(raw_dur)
    except (TypeError, ValueError):
        return None
    if dur <= 0 or dur > MAX_UPLOAD_DURATION:
        raise HTTPException(400, "Audio length must be between 1 second and 30 minutes.")
    return dur


def _clean_label(value: str, fallback: str = "") -> str:
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", value or "").strip()
    return (cleaned or fallback)[:200]


def _artist_title_from_filename(filename: str) -> tuple[str, str]:
    base = Path(os.path.basename((filename or "").replace("\\", "/"))).stem
    base = _clean_label(re.sub(r"[_]+", " ", base), "Uploaded track")
    parts = re.split(r"\s*[-–—]\s+", base, maxsplit=1)
    if len(parts) == 2:
        return _clean_label(parts[0]), _clean_label(parts[1], base)
    return "", base


@app.get("/", response_class=HTMLResponse)
def library(request: Request, q: str = "", all: int = 0, user: CurrentUser = Depends(current_user),
            session: Session = Depends(get_session)):
    show_all = bool(all) and user.is_admin
    if show_all:
        stmt = select(Song).order_by(Song.created_at.desc())
    else:
        stmt = (select(Song).join(LibraryEntry).where(LibraryEntry.user_id == user.id)
                .order_by(LibraryEntry.created_at.desc()))
    if q:
        like = f"%{q}%"
        stmt = stmt.where(Song.title.ilike(like) | Song.artist.ilike(like))
    songs = session.scalars(stmt).all()
    return templates.TemplateResponse(request, "library.html",
                                      {"songs": songs, "q": q, "user": user, "show_all": show_all})


@app.post("/songs")
def add_song(request: Request, link: str = Form(...), user: CurrentUser = Depends(current_user),
             session: Session = Depends(get_session), settings: Settings = Depends(get_settings)):
    youtube_id = parse_youtube_id(link)
    if not youtube_id:
        raise HTTPException(400, "That doesn't look like a YouTube link.")
    song = session.scalar(select(Song).where(Song.youtube_id == youtube_id))
    new = song is None
    if new:
        pending = session.scalar(
            select(func.count()).select_from(Song)
            .where(Song.submitted_by_id == user.id, Song.status.in_(PENDING)))
        if pending >= settings.max_queued_per_user:
            raise HTTPException(429, f"You already have {pending} songs waiting. Try again when one finishes.")
        try:
            song = Song(youtube_id=youtube_id, submitted_by_id=user.id)
            session.add(song)
            session.commit()
        except IntegrityError:
            session.rollback()
            new = False
            song = session.scalar(select(Song).where(Song.youtube_id == youtube_id))
    try:
        session.add(LibraryEntry(user_id=user.id, song_id=song.id))
        session.commit()
    except IntegrityError:
        session.rollback()
    if new:
        _enqueue(song.id)
    return RedirectResponse(f"/songs/{song.id}", status_code=303)


@app.post("/songs/upload")
async def upload_song(
    file: UploadFile = File(...),
    title: str = Form(""),
    artist: str = Form(""),
    user: CurrentUser = Depends(current_user),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
):
    pending = session.scalar(
        select(func.count()).select_from(Song)
        .where(Song.submitted_by_id == user.id, Song.status.in_(PENDING)))
    if pending >= settings.max_queued_per_user:
        raise HTTPException(429, f"You already have {pending} songs waiting. Try again when one finishes.")

    safe_name = os.path.basename((file.filename or "").replace("\\", "/"))
    ext = Path(safe_name).suffix.lower()
    if ext not in UPLOAD_EXTS:
        raise HTTPException(400, "Unsupported audio format. Upload MP3, M4A, WAV, FLAC, OGG, OPUS, or WEBM.")

    upload_id = f"up_{secrets.token_hex(6)}"
    songs_root = settings.songs_dir.resolve()
    songs_root.mkdir(parents=True, exist_ok=True)
    song_dir = (songs_root / upload_id).resolve()
    if not str(song_dir).startswith(str(songs_root) + os.sep):
        raise HTTPException(400, "Invalid upload destination.")

    song_dir.mkdir(parents=True, exist_ok=False)
    audio_path = (song_dir / f"audio{ext}").resolve()
    if not str(audio_path).startswith(str(song_dir) + os.sep):
        shutil.rmtree(song_dir, ignore_errors=True)
        raise HTTPException(400, "Invalid upload filename.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    total = 0
    head = b""
    try:
        with audio_path.open("wb") as out:
            while chunk := await file.read(UPLOAD_CHUNK):
                if not head:
                    head = chunk[:16]
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB limit.")
                out.write(chunk)
        if total == 0:
            raise HTTPException(400, "Uploaded file is empty.")
        if not _matches_audio_magic(ext, head):
            raise HTTPException(400, "File content does not match the declared audio format.")
        duration = _probe_audio_duration(audio_path)
        os.chmod(audio_path, 0o644)
    except HTTPException:
        shutil.rmtree(song_dir, ignore_errors=True)
        raise
    except Exception:
        shutil.rmtree(song_dir, ignore_errors=True)
        raise HTTPException(400, "Could not save uploaded audio file.")
    finally:
        await file.close()

    inferred_artist, inferred_title = _artist_title_from_filename(safe_name)
    final_artist = _clean_label(artist, inferred_artist)
    final_title = _clean_label(title, inferred_title)

    meta = {
        "youtube_id": upload_id,
        "source": "upload",
        "title": final_title,
        "artist": final_artist or None,
        "uploader": None,
        "track": final_title,
        "duration": duration,
        "audio_file": audio_path.name,
    }
    (song_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    song = Song(
        youtube_id=upload_id,
        title=final_title,
        artist=final_artist or None,
        duration=duration,
        submitted_by_id=user.id,
    )
    session.add(song)
    session.commit()
    session.add(LibraryEntry(user_id=user.id, song_id=song.id))
    session.commit()
    _enqueue(song.id)
    return RedirectResponse(f"/songs/{song.id}", status_code=303)


def _song_for_user(session: Session, song_id: int, user: CurrentUser) -> Song:
    song = session.get(Song, song_id)
    in_lib = song and session.scalar(select(LibraryEntry).where(
        LibraryEntry.user_id == user.id, LibraryEntry.song_id == song_id))
    if not song or not (in_lib or user.is_admin):
        raise HTTPException(404)
    return song


def _song_files(song: Song):
    return get_settings().songs_dir / song.youtube_id


def _lyrics_info(song: Song) -> dict:
    path = _song_files(song) / "cache" / "lyrics.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {"source": "none", "lines": []}


def _chart_meta(song: Song) -> dict:
    path = _song_files(song) / "cache" / "chart_meta.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {"source": "deterministic"}


def _chart_for(session: Session, song: Song, user: CurrentUser) -> tuple[Chart | None, bool]:
    own = session.scalar(select(Chart).where(Chart.song_id == song.id, Chart.user_id == user.id))
    if own:
        return own, True
    return session.scalar(select(Chart).where(Chart.song_id == song.id, Chart.user_id.is_(None))), False


@app.get("/songs/{song_id}", response_class=HTMLResponse)
def song_page(request: Request, song_id: int, user: CurrentUser = Depends(current_user),
              session: Session = Depends(get_session)):
    song = _song_for_user(session, song_id, user)
    chart, own = _chart_for(session, song, user)
    if song.status != SongStatus.done or chart is None:
        return templates.TemplateResponse(request, "song.html", {"song": song, "user": user,
                                                                 **_status_info(session, song)})
    lyrics = _lyrics_info(song)
    cmeta = _chart_meta(song)
    return templates.TemplateResponse(request, "chart.html", {
        "song": song, "user": user, "chart": parse_chordpro(chart.chordpro), "own": own,
        "lyrics_source": lyrics.get("source"), "lyrics_synced": lyrics.get("synced"),
        "lyrics_match": lyrics.get("match"),
        "chart_source": cmeta.get("source", "deterministic"),
    })


_PDF_LOCK = threading.Lock()
PDF_MAX_CHARS = 30_000


def _no_fetch(url: str, *args, **kwargs):
    raise ValueError(f"PDF rendering never fetches resources ({url[:40]})")


@app.get("/songs/{song_id}/pdf")
def chart_pdf(request: Request, song_id: int, capo: int | None = None, key: int = 0,
              user: CurrentUser = Depends(current_user), session: Session = Depends(get_session)):
    from fastapi.responses import Response
    from weasyprint import HTML

    from app.music import diagram_svg, move_chord_name, shape_key

    song = _song_for_user(session, song_id, user)
    chart, _own = _chart_for(session, song, user)
    if chart is None:
        raise HTTPException(404, "This song has no chart yet.")
    if len(chart.chordpro) > PDF_MAX_CHARS:
        raise HTTPException(413, "This chart is too long to print.")
    parsed = parse_chordpro(chart.chordpro)
    meta = parsed["meta"]
    m = re.match(r"\s*(\d+)", meta.get("capo", "0"))
    chart_capo = min(9, int(m.group(1))) if m else 0
    capo = chart_capo if capo is None else capo
    if not (0 <= capo <= 9 and -6 <= key <= 6):
        raise HTTPException(400, "Capo must be 0–9 and transposition −6…+6.")
    semis = chart_capo + key - capo

    used: list[str] = []
    sections = []
    for section in parsed["sections"]:
        lines = []
        for line in section["lines"]:
            segs = []
            for chord, text in line:
                name = move_chord_name(chord, semis) if chord else None
                if name and (k := shape_key(name)) and k not in used:
                    used.append(k)
                segs.append((name, text))
            lines.append(segs)
        sections.append({"name": section["name"], "lines": lines, "changes": section["changes"]})
    html = templates.get_template("pdf.html").render(
        title=meta.get("title") or song.title, artist=meta.get("artist") or song.artist or "",
        key=move_chord_name(meta["key"], key) if meta.get("key") else "", capo=capo,
        tempo=meta.get("tempo", ""), time=meta.get("time", ""), sections=sections,
        diagrams=[(k, diagram_svg(k)) for k in used])
    if not _PDF_LOCK.acquire(timeout=30):
        raise HTTPException(503, "Busy printing another chart; try again in a moment.")
    try:
        pdf = HTML(string=html, url_fetcher=_no_fetch).write_pdf()
    finally:
        _PDF_LOCK.release()
    title = f"{meta.get('title') or song.title or 'chart'} - chords"
    ascii_name = re.sub(r"[^A-Za-z0-9 ._-]", "", title).strip() or "chart"
    disposition = f'attachment; filename="{ascii_name}.pdf"; filename*=UTF-8\'\'{quote(title + ".pdf")}'
    return Response(pdf, media_type="application/pdf", headers={"Content-Disposition": disposition})


@app.get("/songs/{song_id}/edit", response_class=HTMLResponse)
def edit_page(request: Request, song_id: int, user: CurrentUser = Depends(current_user),
              session: Session = Depends(get_session)):
    song = _song_for_user(session, song_id, user)
    chart, own = _chart_for(session, song, user)
    if chart is None:
        raise HTTPException(404, "This song has no chart yet.")
    return templates.TemplateResponse(request, "edit.html",
                                      {"song": song, "user": user, "text": chart.chordpro, "own": own})


@app.post("/songs/{song_id}/edit")
def save_edit(song_id: int, chordpro: str = Form(...), user: CurrentUser = Depends(current_user),
              session: Session = Depends(get_session)):
    song = _song_for_user(session, song_id, user)
    if len(chordpro) > 100_000:
        raise HTTPException(400, "That chart is too long.")
    own = session.scalar(select(Chart).where(Chart.song_id == song.id, Chart.user_id == user.id))
    if own:
        own.chordpro = chordpro
    else:
        session.add(Chart(song_id=song.id, user_id=user.id, chordpro=chordpro))
    session.commit()
    return RedirectResponse(f"/songs/{song_id}", status_code=303)


@app.post("/songs/{song_id}/chord")
def change_chord(song_id: int, index: int = Form(...), chord: str = Form(""), expected: str = Form(...),
                 user: CurrentUser = Depends(current_user), session: Session = Depends(get_session)):
    from fastapi.responses import Response

    from app.pipeline.chart import CHORD_SYMBOL, replace_chord

    song = _song_for_user(session, song_id, user)
    chart, own = _chart_for(session, song, user)
    if chart is None:
        raise HTTPException(404)
    chord = chord.strip()
    if chord and not CHORD_SYMBOL.fullmatch(chord):
        raise HTTPException(400, "That doesn't look like a chord.")
    try:
        text = replace_chord(chart.chordpro, index, chord or None, expected=expected.strip())
    except (IndexError, ValueError):
        raise HTTPException(409, "The chart changed; reload the page.")
    if own:
        chart.chordpro = text
    else:
        session.add(Chart(song_id=song.id, user_id=user.id, chordpro=text))
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(409, "The chart changed; reload the page.")
    return Response(status_code=204)


@app.post("/songs/{song_id}/reset")
def reset_edit(song_id: int, user: CurrentUser = Depends(current_user),
               session: Session = Depends(get_session)):
    _song_for_user(session, song_id, user)
    own = session.scalar(select(Chart).where(Chart.song_id == song_id, Chart.user_id == user.id))
    if own:
        session.delete(own)
        session.commit()
    return RedirectResponse(f"/songs/{song_id}", status_code=303)


@app.post("/songs/{song_id}/lyrics")
def paste_lyrics(song_id: int, lyrics: str = Form(...), user: CurrentUser = Depends(current_user),
                 session: Session = Depends(get_session)):
    from app.pipeline.lyrics import plain_lines, save_lyrics
    from app.tasks import build_draft

    song = _song_for_user(session, song_id, user)
    if song.status != SongStatus.done:
        raise HTTPException(400, "Wait until the song has finished processing.")
    if _lyrics_info(song).get("source") not in ("none", "pasted"):
        raise HTTPException(409, "This song already has lyrics from LRCLIB.")
    if len(lyrics) > 50_000 or not lyrics.strip():
        raise HTTPException(400, "Paste the song's lyrics (one line per sung line).")
    save_lyrics(_song_files(song) / "cache" / "lyrics.json",
                {"source": "pasted", "synced": False, "lines": plain_lines(lyrics), "offset": 0.0})
    build_draft(song.id)
    return RedirectResponse(f"/songs/{song_id}", status_code=303)


@app.get("/songs/{song_id}/status", response_class=HTMLResponse)
def song_status(request: Request, song_id: int, user: CurrentUser = Depends(current_user),
                session: Session = Depends(get_session)):
    song = _song_for_user(session, song_id, user)
    return templates.TemplateResponse(request, "_status.html", {"song": song, **_status_info(session, song)})


@app.post("/songs/{song_id}/reprocess")
def reprocess(song_id: int, user: CurrentUser = Depends(current_user),
              session: Session = Depends(get_session)):
    _song_for_user(session, song_id, user)
    stale = datetime.now(timezone.utc) - STALE_AFTER
    claimed = session.execute(
        update(Song)
        .where(Song.id == song_id,
               Song.status.not_in(PENDING)
               | ((Song.status == SongStatus.processing) & (Song.updated_at < stale)))
        .values(status=SongStatus.queued, error=None, stage=None,
                queued_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc))
    ).rowcount
    session.commit()
    if claimed:
        _enqueue(song_id)
    return RedirectResponse(f"/songs/{song_id}", status_code=303)


@app.post("/songs/{song_id}/remove")
def remove(song_id: int, user: CurrentUser = Depends(current_user),
           session: Session = Depends(get_session)):
    session.execute(delete(LibraryEntry).where(LibraryEntry.user_id == user.id, LibraryEntry.song_id == song_id))
    session.execute(delete(Chart).where(Chart.user_id == user.id, Chart.song_id == song_id))
    session.commit()
    return RedirectResponse("/", status_code=303)


def _fixture_ids() -> set[str]:
    ids = set()
    for src in (get_settings().data_dir / "fixtures").glob("*/source.json"):
        try:
            ids.add(parse_youtube_id(json.loads(src.read_text())["youtube_url"]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return ids


@app.post("/songs/{song_id}/delete")
def delete_song(song_id: int, user: CurrentUser = Depends(current_user),
                session: Session = Depends(get_session)):
    if not user.is_admin:
        raise HTTPException(403, "Only the admin can delete a song for everyone.")
    song = session.get(Song, song_id)
    if song is None:
        raise HTTPException(404)
    if song.status in PENDING and song.updated_at > datetime.now(timezone.utc) - STALE_AFTER:
        raise HTTPException(409, "This song is being processed; try again when it has finished.")
    youtube_id = song.youtube_id
    keep_audio = youtube_id in _fixture_ids()
    session.execute(delete(LibraryEntry).where(LibraryEntry.song_id == song_id))
    session.execute(delete(Chart).where(Chart.song_id == song_id))
    session.delete(song)
    session.commit()
    if not keep_audio:
        shutil.rmtree(get_settings().songs_dir / youtube_id, ignore_errors=True)
    return RedirectResponse("/", status_code=303)
