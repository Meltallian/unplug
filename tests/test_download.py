import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from app.pipeline import download as dl


def test_resolve_ytdlp_bin_prefers_data_dir_bin(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    yt = bin_dir / "yt-dlp"
    yt.write_text("#!/bin/sh\n")
    os.chmod(yt, 0o755)
    assert dl.resolve_ytdlp_bin(tmp_path) == str(yt)


def test_download_skips_ytdlp_for_cached_upload(tmp_path, monkeypatch):
    song_dir = tmp_path / "up_abc123def456"
    song_dir.mkdir()
    (song_dir / "audio.mp3").write_bytes(b"ID3" + b"\x00" * 16)
    expected = {"youtube_id": "up_abc123def456", "source": "upload", "title": "Local", "duration": 10, "audio_file": "audio.mp3"}
    (song_dir / "meta.json").write_text(json.dumps(expected))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not invoke yt-dlp")))
    assert dl.download("up_abc123def456", song_dir) == expected


def test_download_rejects_invalid_youtube_id(tmp_path):
    with pytest.raises(ValueError):
        dl.download("not-valid;rm -rf /", tmp_path)


def test_download_passes_deno_and_writable_cookies_copy(tmp_path, monkeypatch):
    cookies = tmp_path / "youtube-cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n")
    song_dir = tmp_path / "xp_0JQtsnUo"
    captured = {}

    def fake_run(cmd, **kw):
        captured["cmd"] = cmd
        captured["shell"] = kw.get("shell")
        song_dir.mkdir(parents=True, exist_ok=True)
        (song_dir / "audio.webm").write_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 16)
        (song_dir / "audio.info.json").write_text(json.dumps({
            "title": "Artist - Song", "uploader": "Channel", "duration": 200,
        }))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    meta = dl.download("xp_0JQtsnUo", song_dir, cookies, ytdlp_bin="/data/bin/yt-dlp")
    assert captured["shell"] is False
    assert captured["cmd"][0] == "/data/bin/yt-dlp"
    assert "--js-runtimes" in captured["cmd"] and "deno" in captured["cmd"]
    idx = captured["cmd"].index("--cookies")
    assert captured["cmd"][idx + 1] != str(cookies)  # writable copy, not original RO file
    assert meta["audio_file"] == "audio.webm" and meta["duration"] == 200


def test_download_sanitizes_bot_or_format_error(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "RETRY_WAIT", 0.0)
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **kw: SimpleNamespace(returncode=1, stdout="", stderr="ERROR: Requested format is not available"),
    )
    with pytest.raises(dl.DownloadError) as exc:
        dl.download("xp_0JQtsnUo", tmp_path / "song", ytdlp_bin="/data/bin/yt-dlp")
    assert "youtube-cookies.txt" in str(exc.value) or "upload the audio" in str(exc.value)
