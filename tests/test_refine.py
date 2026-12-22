import io
import json
import urllib.error
import urllib.request
from threading import Thread
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import httpx

from app import llm_bridge
from app.config import Settings
from app.pipeline import refine


SAMPLE_DRAFT = (
    "{title: Test Song}\n"
    "{artist: Test Artist}\n"
    "{key: Em}\n"
    "{capo: 0}\n"
    "{tempo: 141}\n"
    "{time: 4/4}\n"
    "\n"
    "{c: Intro}\n"
    "| [Em] | [C] |\n"
    "\n"
    "{c: Chorus}\n"
    "[Em]Even if it hurts\n"
    "[C]I would bleed for you\n"
)

SAMPLE_CONTEXT = {
    "title": "Test Song",
    "artist": "Test Artist",
    "duration": 180.0,
    "key": "Em",
    "capo": 0,
    "raw_tempo": 70.5,
    "tempo": 141,
    "time_signature": "4/4",
    "lyrics_synced": True,
    "bars": [{"bar": 1, "t": 0.0, "chords": ["Em"]}],
    "draft": SAMPLE_DRAFT,
}


def test_validate_refined_accepts_valid_and_clamps_bad_tempo():
    payload = {
        "key": "Em",
        "capo": 0,
        "tempo": 99,  # not raw (70.5), raw*2 (141), or raw/2 -> clamped back to 141
        "time_signature": "4/4",
        "sections": [
            {"name": "Intro", "kind": "instrumental", "lines": ["| [Em] | [C] |"]},
            {"name": "Chorus", "kind": "sung", "lines": ["[Em]Even if it hurts", "[C]I would bleed for you"]},
        ],
    }
    validated = refine.validate_refined(payload, SAMPLE_DRAFT, raw_tempo=70.5, fallback_tempo=141)
    assert validated is not None
    assert validated["tempo"] == 141
    rendered = refine.render_refined_chordpro(validated, title="Test Song", artist="Test Artist")
    assert "{tempo: 141}" in rendered and "[Em]Even if it hurts" in rendered


def test_validate_refined_rejects_hallucinated_lyrics_and_invalid_chords():
    hallucinated = {
        "key": "Em", "capo": 0, "tempo": 141, "time_signature": "4/4",
        "sections": [{"name": "Chorus", "kind": "sung", "lines": ["[Em]Completely different made up lyrics"]}],
    }
    assert refine.validate_refined(hallucinated, SAMPLE_DRAFT, raw_tempo=70.5, fallback_tempo=141) is None

    bad_chord = {
        "key": "Em", "capo": 0, "tempo": 141, "time_signature": "4/4",
        "sections": [{"name": "Chorus", "kind": "sung", "lines": ["[<script>]Even if it hurts", "[C]I would bleed for you"]}],
    }
    assert refine.validate_refined(bad_chord, SAMPLE_DRAFT, raw_tempo=70.5, fallback_tempo=141) is None

    bar_in_sung = {
        "key": "Em", "capo": 0, "tempo": 141, "time_signature": "4/4",
        "sections": [{"name": "Chorus", "kind": "sung", "lines": ["| [Em]Even if it hurts |", "[C]I would bleed for you"]}],
    }
    assert refine.validate_refined(bar_in_sung, SAMPLE_DRAFT, raw_tempo=70.5, fallback_tempo=141) is None


def test_refine_chart_uses_bridge_and_caches(tmp_path, monkeypatch):
    calls = []
    good = {
        "ok": True,
        "data": {
            "key": "Em", "capo": 0, "tempo": 141, "time_signature": "4/4",
            "sections": [
                {"name": "Intro", "kind": "instrumental", "lines": ["| [Em] | [C] |"]},
                {"name": "Chorus", "kind": "sung", "lines": ["[Em]Even if it hurts", "[C]I would bleed for you"]},
            ],
        },
    }

    def fake_post(url, headers, json, timeout):
        calls.append((url, headers["Authorization"]))
        return httpx.Response(200, json=good, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    cfg = Settings(llm_bridge_url="http://127.0.0.1:8011/refine", llm_bridge_token="secret-tok", claude_model="opus")
    cache = tmp_path / "refined-v2.json"

    first = refine.refine_chart(SAMPLE_CONTEXT, settings=cfg, cache_path=cache)
    second = refine.refine_chart(SAMPLE_CONTEXT, settings=cfg, cache_path=cache)
    assert first == second and first is not None
    assert len(calls) == 1 and calls[0][1] == "Bearer secret-tok"


def test_refine_chart_falls_back_on_bridge_error(monkeypatch):
    def boom(*a, **kw):
        raise httpx.ConnectError("bridge down")

    monkeypatch.setattr(httpx, "post", boom)
    cfg = Settings(llm_bridge_url="http://127.0.0.1:8011/refine", llm_bridge_token="secret-tok")
    assert refine.refine_chart(SAMPLE_CONTEXT, settings=cfg) is None


def test_llm_bridge_auth_and_mocked_invocation(monkeypatch):
    monkeypatch.setattr(
        llm_bridge,
        "invoke_claude_cli",
        lambda **kw: {"status": "ok", "model": kw["model"]},
    )
    handler = llm_bridge.make_handler(
        token="topsecret",
        claude_bin="/bin/true",
        default_model="opus",
        timeout_seconds=10.0,
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Healthz works
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz") as resp:
            assert resp.status == 200 and json.loads(resp.read())["ok"] is True

        body = json.dumps({
            "system_prompt": "sys",
            "user_prompt": "usr",
            "json_schema": {"type": "object"},
        }).encode("utf-8")

        # Missing auth -> 401
        req_no_auth = urllib.request.Request(f"http://127.0.0.1:{port}/refine", data=body, method="POST")
        try:
            urllib.request.urlopen(req_no_auth)
            assert False, "expected 401"
        except urllib.error.HTTPError as err:
            assert err.code == 401

        # Valid Bearer auth -> 200
        req_ok = urllib.request.Request(
            f"http://127.0.0.1:{port}/refine",
            data=body,
            headers={"Authorization": "Bearer topsecret", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_ok) as resp:
            assert resp.status == 200
            data = json.loads(resp.read())
            assert data == {"ok": True, "data": {"status": "ok", "model": "opus"}}
    finally:
        server.shutdown()
        server.server_close()


def test_llm_bridge_refuses_wildcard_bind():
    import pytest
    with pytest.raises(ValueError):
        llm_bridge._parse_bind("0.0.0.0:8011")
    with pytest.raises(ValueError):
        llm_bridge._parse_bind("8.8.8.8:8011")
