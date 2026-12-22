"""Stage 8 (optional): refine the deterministic v2 chart via subscription-backed Claude Opus.

Uses either the host localhost bridge (LLM_BRIDGE_URL + LLM_BRIDGE_TOKEN) or a direct locked-down
Claude CLI subprocess (CLAUDE_CLI_BIN). Zero Anthropic API billing. Any error, timeout, auth issue,
or hallucinated lyric fails closed and returns None so the deterministic v2 chart is always served.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import httpx

from app.config import Settings
from app.llm_bridge import invoke_claude_cli
from app.pipeline.chart import CHORD_SYMBOL, parse_chordpro

log = logging.getLogger(__name__)

REFINE_VERSION = "opus-v2"
MIN_LYRIC_SIMILARITY = 0.90
_KEY_RE = re.compile(r"^[A-G][#b]?m?$")
_TIME_RE = re.compile(r"^\d{1,2}/\d{1,2}$")
_INLINE_CHORD = re.compile(r"\[([^\]]+)\]")

SYSTEM_PROMPT = (
    "You are an expert acoustic guitar chord transcriber polishing an automatic ChordPro draft.\n"
    "Rules (strict):\n"
    "1. Use the provided bar-by-bar BTC audio chord timeline as ground truth, but fix obvious "
    "audio-decoder errors (wrong major/minor quality out of key, stray 1-beat glitches).\n"
    "2. Make repeated sections (especially every Chorus, Pre-Chorus, and Bridge) 100% consistent "
    "in chords, harmonic rhythm, and chord-to-syllable anchor positions.\n"
    "3. Fix tempo ONLY if the raw beat tracker was half-time or double-time (use raw, raw*2, or raw/2).\n"
    "4. Keep instrumental sections (Intro, Interlude, Outro) as bar grids like '| [Am] | [B] |'.\n"
    "5. Keep sung sections (Verse 1, Chorus, Pre-Chorus, Bridge, ...) as clean inline ChordPro "
    "'[Chord]word' with NO '|' bar slashes and NO '.' beat dots.\n"
    "6. Anchor each [Chord] right before the sung word/syllable where the chord changes.\n"
    "7. NEVER invent, drop, paraphrase, or rewrite any lyric words. Preserve every sung word verbatim."
)

REFINE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "key": {"type": "string"},
        "capo": {"type": "integer", "minimum": 0, "maximum": 9},
        "tempo": {"type": "integer", "minimum": 40, "maximum": 220},
        "time_signature": {"type": "string"},
        "sections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "kind": {"type": "string", "enum": ["instrumental", "sung"]},
                    "lines": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name", "kind", "lines"],
            },
        },
    },
    "required": ["key", "capo", "tempo", "time_signature", "sections"],
}


def _plain_lyric_words(text: str) -> str:
    """Extract normalized plain lyric words from sung lines of ChordPro text."""
    parsed = parse_chordpro(text)
    words: list[str] = []
    for sec in parsed["sections"]:
        for parts in sec["lines"]:
            raw = "".join(t for _, t in parts)
            if "|" in raw:
                continue  # instrumental bar row
            cleaned = re.sub(r"[^a-z0-9'\s]", " ", raw.lower())
            words.extend(cleaned.split())
    return " ".join(words)


def _valid_chord_token(token: str) -> bool:
    t = token.strip()
    return t == "N.C." or bool(CHORD_SYMBOL.fullmatch(t))


def _clamp_tempo(candidate: Any, raw_tempo: float, fallback_tempo: int) -> int:
    try:
        bpm = int(round(float(candidate)))
    except (TypeError, ValueError):
        return fallback_tempo
    if raw_tempo <= 0:
        return bpm if 40 <= bpm <= 220 else fallback_tempo
    for factor in (0.5, 1.0, 2.0):
        target = raw_tempo * factor
        if abs(bpm - target) <= 4.0 and 40 <= bpm <= 220:
            return bpm
    return fallback_tempo


def validate_refined(refined: Any, draft_text: str, *, raw_tempo: float, fallback_tempo: int) -> dict[str, Any] | None:
    """Validate Claude Opus output deterministically before rendering ChordPro."""
    if not isinstance(refined, dict):
        return None
    key = str(refined.get("key") or "").strip()
    if not _KEY_RE.fullmatch(key):
        return None
    capo = refined.get("capo")
    if not isinstance(capo, int) or isinstance(capo, bool) or not (0 <= capo <= 9):
        return None
    time_sig = str(refined.get("time_signature") or "").strip()
    if not _TIME_RE.fullmatch(time_sig):
        return None
    tempo = _clamp_tempo(refined.get("tempo"), raw_tempo, fallback_tempo)

    sections = refined.get("sections")
    if not isinstance(sections, list) or not sections:
        return None

    clean_sections: list[dict[str, Any]] = []
    sung_lines_for_check: list[str] = []

    for sec in sections:
        if not isinstance(sec, dict):
            return None
        name = re.sub(r"[{}[\]\r\n]", "", str(sec.get("name") or "")).strip()[:60]
        kind = sec.get("kind")
        lines = sec.get("lines")
        if not name or kind not in ("instrumental", "sung") or not isinstance(lines, list):
            return None
        clean_lines: list[str] = []
        for raw_ln in lines:
            if not isinstance(raw_ln, str):
                return None
            ln = raw_ln.replace("\r", "").replace("\n", " ").strip()
            if not ln:
                continue
            # Reject lines that leak ChordPro directives or invalid chord tokens.
            if ln.startswith("{") and ln.endswith("}"):
                return None
            for m in _INLINE_CHORD.finditer(ln):
                if not _valid_chord_token(m.group(1)):
                    return None
            if kind == "sung" and "|" in ln:
                return None
            clean_lines.append(ln)
            if kind == "sung":
                sung_lines_for_check.append(ln)
        if clean_lines:
            clean_sections.append({"name": name, "kind": kind, "lines": clean_lines})

    if not clean_sections:
        return None

    draft_words = _plain_lyric_words(draft_text)
    if draft_words:
        refined_plain = " ".join(_INLINE_CHORD.sub("", ln) for ln in sung_lines_for_check)
        refined_words = " ".join(re.sub(r"[^a-z0-9'\s]", " ", refined_plain.lower()).split())
        ratio = SequenceMatcher(None, draft_words, refined_words, autojunk=False).ratio()
        if ratio < MIN_LYRIC_SIMILARITY:
            log.warning("Refined chart rejected: lyric similarity %.2f < %.2f", ratio, MIN_LYRIC_SIMILARITY)
            return None

    return {
        "key": key,
        "capo": capo,
        "tempo": tempo,
        "time_signature": time_sig,
        "sections": clean_sections,
    }


def render_refined_chordpro(validated: dict[str, Any], *, title: str, artist: str) -> str:
    """Format validated JSON back into canonical ChordPro text."""
    lines = [
        f"{{title: {title}}}",
        *([f"{{artist: {artist}}}"] if artist else []),
        f"{{key: {validated['key']}}}",
        f"{{capo: {validated['capo']}}}",
        f"{{tempo: {validated['tempo']}}}",
        f"{{time: {validated['time_signature']}}}",
    ]
    for sec in validated["sections"]:
        lines += ["", f"{{c: {sec['name']}}}"]
        lines.extend(sec["lines"])
    return "\n".join(lines) + "\n"


def _build_user_prompt(context: dict[str, Any]) -> str:
    compact = {
        "title": context.get("title"),
        "artist": context.get("artist"),
        "duration_s": context.get("duration"),
        "detected_key": context.get("key"),
        "suggested_capo": context.get("capo"),
        "raw_tempo_bpm": context.get("raw_tempo"),
        "normalized_tempo_bpm": context.get("tempo"),
        "time_signature": context.get("time_signature"),
        "lyrics_synced": context.get("lyrics_synced"),
        "bars": context.get("bars", []),
    }
    return (
        "Song metadata & BTC audio chord timeline (JSON):\n"
        f"{json.dumps(compact, ensure_ascii=False)}\n\n"
        "Deterministic v2 ChordPro draft to refine:\n"
        f"{context.get('draft', '')}"
    )


def _call_bridge(settings: Settings, user_prompt: str) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {settings.llm_bridge_token}"}
    body = {
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": user_prompt,
        "json_schema": REFINE_SCHEMA,
        "model": settings.claude_model,
    }
    resp = httpx.post(
        settings.llm_bridge_url,
        headers=headers,
        json=body,
        timeout=settings.llm_timeout_seconds,
    )
    resp.raise_for_status()
    envelope = resp.json()
    if not isinstance(envelope, dict) or not envelope.get("ok") or not isinstance(envelope.get("data"), dict):
        raise RuntimeError(str(envelope.get("error") if isinstance(envelope, dict) else "Invalid bridge response"))
    return envelope["data"]


def _cache_key(context: dict[str, Any], model: str) -> str:
    payload = json.dumps({"v": REFINE_VERSION, "m": model, "c": context}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def refine_chart(
    context: dict[str, Any],
    *,
    settings: Settings,
    cache_path: Path | None = None,
    force: bool = False,
) -> str | None:
    """Return refined ChordPro text from Claude Opus, or None if unavailable/rejected."""
    if not settings.llm_bridge_url and not settings.claude_cli_bin:
        return None

    key_hash = _cache_key(context, settings.claude_model)
    if cache_path and cache_path.exists() and not force:
        try:
            cached = json.loads(cache_path.read_text())
            if cached.get("key") == key_hash and isinstance(cached.get("chordpro"), str):
                return cached["chordpro"]
        except (OSError, json.JSONDecodeError):
            pass

    user_prompt = _build_user_prompt(context)
    try:
        if settings.llm_bridge_url:
            raw = _call_bridge(settings, user_prompt)
        else:
            raw = invoke_claude_cli(
                claude_bin=settings.claude_cli_bin,
                model=settings.claude_model,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                json_schema=REFINE_SCHEMA,
                timeout_seconds=settings.llm_timeout_seconds,
            )
    except Exception as exc:
        log.warning("Claude refinement skipped: %s", exc)
        return None

    validated = validate_refined(
        raw,
        context.get("draft", ""),
        raw_tempo=float(context.get("raw_tempo") or context.get("tempo") or 0.0),
        fallback_tempo=int(context.get("tempo") or 120),
    )
    if validated is None:
        log.warning("Claude refinement failed validation; keeping deterministic v2 chart.")
        return None

    chordpro = render_refined_chordpro(
        validated,
        title=str(context.get("title") or "Untitled"),
        artist=str(context.get("artist") or ""),
    )
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(f"{cache_path.name}.tmp")
        tmp.write_text(json.dumps({"key": key_hash, "version": REFINE_VERSION, "chordpro": chordpro}, indent=1))
        tmp.replace(cache_path)
    return chordpro
