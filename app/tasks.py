import json
import logging
from datetime import datetime, timezone

from celery import Celery
from celery.signals import worker_ready
from sqlalchemy import select, update

from app.config import get_settings
from app.db import SessionLocal
from app.models import Chart, Song, SongStatus
from app.pipeline.audio import decode
from app.pipeline.chart import build_structured_draft
from app.pipeline.chords import analyze, load_segments
from app.pipeline.download import download, resolve_ytdlp_bin
from app.pipeline.lyrics import fetch_lyrics, guess_artist_track
from app.pipeline.refine import refine_chart
from app.pipeline.stems import separate

log = logging.getLogger(__name__)

settings = get_settings()
celery = Celery("unplug", broker=settings.redis_url, backend=None)
celery.conf.update(task_acks_late=True, worker_prefetch_multiplier=1, broker_connection_retry_on_startup=True)


def recover_interrupted() -> list[int]:
    """Songs left 'processing' by a worker that was stopped mid-job go back in the queue."""
    with SessionLocal() as s:
        stuck = s.scalars(select(Song).where(Song.status == SongStatus.processing)).all()
        for song in stuck:
            song.status, song.stage, song.queued_at = SongStatus.queued, None, datetime.now(timezone.utc)
        s.commit()
        ids = [song.id for song in stuck]
    for song_id in ids:
        process_song.delay(song_id)
    return ids


@worker_ready.connect
def _on_worker_ready(**_) -> None:
    recover_interrupted()


def _set(song_id: int, **fields) -> None:
    with SessionLocal() as s:
        song = s.get(Song, song_id)
        for k, v in fields.items():
            setattr(song, k, v)
        s.commit()


def _stage(song_id: int, stage: str | None, **fields) -> None:
    """Move to the next stage, recording how long the previous one took (shown as estimates)."""
    now = datetime.now(timezone.utc)
    with SessionLocal() as s:
        song = s.get(Song, song_id)
        if song.stage and song.stage_started_at and song.stage != "starting":
            started = song.stage_started_at
            if started.tzinfo is None:
                started = started.replace(tzinfo=timezone.utc)
            song.timings = {**(song.timings or {}), song.stage: round((now - started).total_seconds(), 1)}
        song.stage, song.stage_started_at = stage, now if stage else None
        for k, v in fields.items():
            setattr(song, k, v)
        s.commit()


def _wav_duration(wav_path) -> float | None:
    import soundfile as sf

    try:
        info = sf.info(str(wav_path))
        return round(float(info.duration), 2) if info.duration > 0 else None
    except Exception:
        return None


def build_draft(song_id: int, *, force_refine: bool = False) -> None:
    """(Re)build the shared draft chart from cached stages (and refine with Claude Opus if enabled)."""
    cfg = get_settings()
    with SessionLocal() as s:
        song = s.get(Song, song_id)
        song_dir = cfg.songs_dir / song.youtube_id
        meta = json.loads((song_dir / "meta.json").read_text())
        chords_path = song_dir / "cache" / "chords.json"
        if not chords_path.exists():
            return
        analysis = json.loads(chords_path.read_text())
        lyrics_path = song_dir / "cache" / "lyrics.json"
        lyrics = json.loads(lyrics_path.read_text()) if lyrics_path.exists() else {"lines": []}

        draft_text, context = build_structured_draft(
            title=song.title or meta["title"],
            artist=song.artist or "",
            analysis=analysis,
            segments=load_segments(analysis),
            lyrics=lyrics,
            duration=meta.get("duration") or song.duration or 0,
        )

        refined = refine_chart(
            context,
            settings=cfg,
            cache_path=song_dir / "cache" / "refined-v2.json",
            force=force_refine,
        )
        final_text = refined if refined else draft_text
        chart_meta = {"source": "claude-opus" if refined else "deterministic", "version": "v2"}
        meta_file = song_dir / "cache" / "chart_meta.json"
        meta_file.parent.mkdir(parents=True, exist_ok=True)
        meta_file.write_text(json.dumps(chart_meta, indent=1))

        draft = s.scalar(select(Chart).where(Chart.song_id == song_id, Chart.user_id.is_(None)))
        if draft:
            draft.chordpro = final_text
        else:
            s.add(Chart(song_id=song_id, user_id=None, chordpro=final_text))
        s.commit()


@celery.task(name="process_song")
def process_song(song_id: int) -> None:
    cfg = get_settings()
    with SessionLocal() as s:
        claimed = s.execute(
            update(Song).where(Song.id == song_id, Song.status == SongStatus.queued)
            .values(status=SongStatus.processing, stage="starting", timings={},
                    started_at=datetime.now(timezone.utc), stage_started_at=datetime.now(timezone.utc))
        ).rowcount
        s.commit()
        if not claimed:
            return
        youtube_id = s.get(Song, song_id).youtube_id
    song_dir = cfg.songs_dir / youtube_id
    ytdlp_bin = resolve_ytdlp_bin(cfg.data_dir, cfg.ytdlp_bin)
    try:
        _stage(song_id, "download")
        meta = download(youtube_id, song_dir, cfg.cookies_file, ytdlp_bin=ytdlp_bin, data_dir=cfg.data_dir)
        artist, track = guess_artist_track(meta)
        _set(song_id, title=track or meta["title"], duration=meta.get("duration"), artist=artist or meta.get("uploader"))

        _stage(song_id, "stems")
        try:
            stem_paths = separate(song_dir, enabled=cfg.enable_stem_separation)
        except Exception as exc:
            log.warning("Stem separation failed for %s; falling back to full mix: %s", youtube_id, exc)
            stem_paths = {}

        _stage(song_id, "chords")
        wav = decode(song_dir)
        if not meta.get("duration"):
            if wav_dur := _wav_duration(wav):
                meta["duration"] = wav_dur
                (song_dir / "meta.json").write_text(json.dumps(meta, indent=2))
                _set(song_id, duration=wav_dur)
        analysis = analyze(
            wav,
            song_dir / "cache" / "chords.json",
            harmonic_wav=stem_paths.get("harmonic"),
            bass_wav=stem_paths.get("bass"),
        )

        _stage(song_id, "lyrics")
        lyrics = fetch_lyrics(
            song_dir, wav, meta, analysis, cfg.cookies_file,
            ytdlp_bin=ytdlp_bin, data_dir=cfg.data_dir,
            vocals_wav=stem_paths.get("vocals"),
        )
        if (match := lyrics.get("match")) and " - " not in match["trackName"]:
            _set(song_id, title=match["trackName"], artist=match["artistName"])

        _stage(song_id, "chart")
        build_draft(song_id, force_refine=True)
        _stage(song_id, None, status=SongStatus.done)
    except Exception as exc:
        _set(song_id, status=SongStatus.failed, error=f"{type(exc).__name__}: {exc}"[:2000])
        raise


@celery.task(name="rebuild_chart")
def rebuild_chart(song_id: int) -> None:
    build_draft(song_id)
