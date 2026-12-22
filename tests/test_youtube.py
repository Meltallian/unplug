import pytest

from app.youtube import parse_youtube_id


@pytest.mark.parametrize("link", [
    "https://www.youtube.com/watch?v=_K6KyS3vxkc",
    "https://youtube.com/watch?feature=share&v=_K6KyS3vxkc",
    "https://youtu.be/_K6KyS3vxkc?si=abc",
    "https://www.youtube.com/shorts/_K6KyS3vxkc",
    "https://m.youtube.com/watch?v=_K6KyS3vxkc&t=30s",
    "_K6KyS3vxkc",
])
def test_parses(link):
    assert parse_youtube_id(link) == "_K6KyS3vxkc"


@pytest.mark.parametrize("bad", ["", "hello", "https://vimeo.com/123456", "https://youtube.com/watch?v=short"])
def test_rejects(bad):
    assert parse_youtube_id(bad) is None


def test_download_is_tried_again_after_a_refusal(tmp_path, monkeypatch):
    import json
    import subprocess
    from types import SimpleNamespace

    from app.pipeline import download as dl

    calls = []

    def flaky_run(cmd, **kw):
        calls.append(cmd)
        if len(calls) < 3:
            return SimpleNamespace(returncode=1, stdout="", stderr="HTTP Error 403: Forbidden")
        (tmp_path / "audio.webm").write_bytes(b"x")
        (tmp_path / "audio.info.json").write_text(json.dumps({"title": "T", "duration": 3}))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", flaky_run)
    monkeypatch.setattr(dl, "RETRY_WAIT", 0.0)
    assert dl.download("abcdefghijk", tmp_path)["title"] == "T" and len(calls) == 3
    calls.clear()
    (tmp_path / "meta.json").unlink()
    monkeypatch.setattr(dl, "RETRIES", 1)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="", stderr="HTTP Error 403: Forbidden"))
    with pytest.raises(dl.DownloadError):
        dl.download("abcdefghijk", tmp_path)


def test_cookies_are_used_from_a_writable_copy(tmp_path, monkeypatch):
    import json
    import subprocess
    from pathlib import Path
    from types import SimpleNamespace

    from app.pipeline import download as dl

    secret = tmp_path / "secrets" / "youtube-cookies.txt"
    secret.parent.mkdir()
    secret.write_text("# Netscape HTTP Cookie File\n")
    secret.chmod(0o400)                      # mounted read-only in the containers
    seen = {}

    def fake_run(cmd, **kw):
        idx = cmd.index("--cookies")
        cookie_path = Path(cmd[idx + 1])
        seen["cookiefile"] = str(cookie_path)
        cookie_path.write_text("updated")    # yt-dlp writes the cookie jar on close
        song = tmp_path / "song"
        (song / "audio.webm").write_bytes(b"x")
        (song / "audio.info.json").write_text(json.dumps({"title": "T"}))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    dl.download("abcdefghijk", tmp_path / "song", secret)
    assert seen["cookiefile"] != str(secret)
    assert secret.read_text() == "# Netscape HTTP Cookie File\n"
    assert not Path(seen["cookiefile"]).exists()     # the copy is cleaned up
