"""Stage 1: fetch the audio from YouTube using an auto-updated yt-dlp binary (cached)."""

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

RETRIES = 2           # extra attempts after a failed download
RETRY_WAIT = 3.0      # seconds between attempts
DOWNLOAD_TIMEOUT = 180
SEARCH_TIMEOUT = 45
_YT_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_AUDIO_EXTS = (".webm", ".m4a", ".opus", ".ogg", ".mp3", ".mp4", ".wav", ".flac", ".aac")


class DownloadError(RuntimeError):
    """Sanitized YouTube download failure."""


def resolve_ytdlp_bin(data_dir: Path | None = None, configured: str = "") -> str:
    """Pick the yt-dlp executable: explicit setting > data_dir/bin/yt-dlp > PATH."""
    if configured:
        p = Path(configured)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        if found := shutil.which(configured):
            return found
    if data_dir is not None:
        candidate = data_dir / "bin" / "yt-dlp"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return "yt-dlp"


@contextmanager
def _writable_copy(cookies_file: Path | None):
    """yt-dlp writes the cookie jar back on close, but secrets are mounted read-only:
    hand it a private copy (one per download, so parallel workers never share a file)."""
    if not (cookies_file and cookies_file.exists()):
        yield None
        return
    with tempfile.TemporaryDirectory(prefix="unplug-cookies-") as tmp:
        copy = Path(tmp) / "cookies.txt"
        shutil.copyfile(cookies_file, copy)
        yield copy


def _friendly_error(stderr: str) -> str:
    low = (stderr or "").lower()
    if "sign in to confirm" in low or "cookies" in low or "requested format is not available" in low:
        return (
            "YouTube blocked or could not serve this format. "
            "Refresh youtube-cookies.txt (or upload the audio file directly)."
        )
    snippet = " ".join((stderr or "").strip().splitlines()[-3:])[:300]
    return snippet or "yt-dlp failed to download the audio."


def _find_downloaded_audio(song_dir: Path) -> Path | None:
    for ext in _AUDIO_EXTS:
        candidate = song_dir / f"audio{ext}"
        if candidate.is_file():
            return candidate
    for candidate in sorted(song_dir.glob("audio.*")):
        if candidate.is_file() and candidate.suffix.lower() in _AUDIO_EXTS:
            return candidate
    return None


def download(
    youtube_id: str,
    song_dir: Path,
    cookies_file: Path | None = None,
    *,
    ytdlp_bin: str | None = None,
    data_dir: Path | None = None,
) -> dict:
    """Download best audio to song_dir/audio.<ext> and write meta.json. Cached."""
    song_dir.mkdir(parents=True, exist_ok=True)
    meta_path = song_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        audio_name = meta.get("audio_file")
        if audio_name and (song_dir / Path(audio_name).name).exists():
            return meta

    if not _YT_ID.fullmatch(youtube_id or ""):
        raise ValueError(f"Invalid YouTube video id: {youtube_id!r}")

    binary = ytdlp_bin or resolve_ytdlp_bin(data_dir)
    url = f"https://www.youtube.com/watch?v={youtube_id}"
    info_path = song_dir / "audio.info.json"
    last_stderr = ""

    with _writable_copy(cookies_file) as cookies:
        cmd = [
            binary,
            "--js-runtimes", "deno",
            "--no-playlist",
            "--format", "bestaudio/best",
            "--output", str(song_dir / "audio.%(ext)s"),
            "--write-info-json",
            "--no-progress",
            "--no-warnings",
        ]
        if cookies:
            cmd += ["--cookies", str(cookies)]
        cmd.append(url)

        for attempt in range(RETRIES + 1):
            info_path.unlink(missing_ok=True)
            try:
                proc = subprocess.run(
                    cmd,
                    shell=False,
                    capture_output=True,
                    text=True,
                    timeout=DOWNLOAD_TIMEOUT,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise DownloadError(f"yt-dlp executable not found ({binary}).") from exc
            except subprocess.TimeoutExpired as exc:
                last_stderr = f"Download timed out after {DOWNLOAD_TIMEOUT}s."
                if attempt == RETRIES:
                    raise DownloadError(last_stderr) from exc
                time.sleep(RETRY_WAIT)
                continue

            if proc.returncode == 0:
                break
            last_stderr = proc.stderr or proc.stdout or ""
            if attempt == RETRIES:
                raise DownloadError(_friendly_error(last_stderr))
            time.sleep(RETRY_WAIT)

    info: dict = {}
    if info_path.is_file():
        try:
            info = json.loads(info_path.read_text())
        except (OSError, json.JSONDecodeError):
            info = {}
        finally:
            info_path.unlink(missing_ok=True)

    audio = _find_downloaded_audio(song_dir)
    if audio is None:
        raise DownloadError(_friendly_error(last_stderr or "Downloaded audio file not found."))

    meta = {
        "youtube_id": youtube_id,
        "source": "youtube",
        "title": info.get("title") or youtube_id,
        "uploader": info.get("uploader"),
        "artist": info.get("artist"),
        "track": info.get("track"),
        "duration": info.get("duration"),
        "audio_file": audio.name,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def search_youtube(
    query: str,
    max_results: int = 8,
    *,
    ytdlp_bin: str | None = None,
    data_dir: Path | None = None,
) -> list[dict]:
    """Run a flat YouTube metadata search via yt-dlp without downloading audio."""
    clean_query = " ".join((query or "").split())[:120]
    if not clean_query:
        return []
    count = max(1, min(int(max_results), 20))
    binary = ytdlp_bin or resolve_ytdlp_bin(data_dir)
    cmd = [
        binary,
        "--flat-playlist",
        "--dump-single-json",
        "--no-playlist",
        "--no-warnings",
        "--quiet",
        f"ytsearch{count}:{clean_query}",
    ]
    try:
        proc = subprocess.run(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            timeout=SEARCH_TIMEOUT,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []
    entries = data.get("entries") if isinstance(data, dict) else None
    return [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []
