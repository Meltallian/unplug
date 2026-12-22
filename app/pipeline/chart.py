"""Build the draft chart (ChordPro) from detected chords and lyrics, and read it back.

v2 layout:
- Instrumental sections (Intro, Interlude, Outro) stay as clean 4-bar grids: `| [Am] | [B] |`.
- Sung sections (Verse, Pre-Chorus, Chorus, Bridge) use clean guitarist ChordPro: `[Am]word`,
  with no `|` bar slashes or `.` dots cluttering the lyrics view.
- Repeated sections (especially Choruses) are harmonized across all occurrences via
  `app.pipeline.structure` so chords and word alignment stay consistent.
- Legacy charts with `|` bar lines in `parse_chordpro()` / `line_kind()` / `bar_row()` still
  render and edit cleanly.
"""

import re

from app.music import Key, chord_name, transpose
from app.pipeline.rhythm import time_signature
from app.pipeline.structure import (
    fold_section_loops,
    group_blocks,
    harmonize_repeated_sections,
    label_sections,
    place_chords_on_line,
    render_line_with_chords,
)

MIN_BEATS = 2            # chords shorter than this are merged into the previous one on the chart
CHORDS_PER_ROW = 4
BARS_PER_ROW = 4
REPEAT_BAR = "%"         # repeat the previous bar (only written after a single-chord bar)
NO_CHORD = "N.C."        # a silent bar inside a stretch of bars
DOT = "."                # one beat on which the previous chord keeps ringing

_TIME = re.compile(r"^\s*(\d{1,2})\s*/\s*(\d{1,2})\s*$")


def meter_of(time: str | None) -> tuple[int, int, int]:
    """(count, unit, beats in a bar) of a time signature: "4/4" -> (4, 4, 4), "6/8" -> (6, 8, 2).
    The beat of 6/8, 9/8 and 12/8 is the dotted quarter. Anything unreadable is 4/4."""
    m = _TIME.match(time or "")
    count, unit = (int(m.group(1)), int(m.group(2))) if m else (4, 4)
    if not (1 <= count <= 12 and unit in (2, 4, 8, 16)):
        count, unit = 4, 4
    compound = unit == 8 and count >= 6 and count % 3 == 0
    return count, unit, count // 3 if compound else count


def _default_beats(n: int, beats: int) -> list[int]:
    if n == 2:
        return [0, min(beats - 1, (beats + 1) // 2)]
    return [i * beats // n for i in range(n)]


def _clean_segments(segments: list[tuple]) -> list[tuple]:
    """Drop no-chord and very short chords (merging them into the previous chord)."""
    out: list[list] = []
    for chord, start, end, beats in segments:
        if chord == "N":
            continue
        if out and (chord == out[-1][0] or beats < MIN_BEATS):
            out[-1][2] = end
            continue
        out.append([chord, start, end, beats])
    return [tuple(s) for s in out]


def _chord_rows(names: list[str]) -> list[str]:
    rows = [names[i:i + CHORDS_PER_ROW] for i in range(0, len(names), CHORDS_PER_ROW)]
    return ["  ".join(f"[{n}]" for n in row) for row in rows]


def _bar_edges(downbeats: list[float], start: float, end: float, changes: tuple[float, ...] = ()) -> list[float]:
    """Bar lines covering [start, end) for instrumental bar grids."""
    if len(downbeats) < 2:
        return []

    def median(lengths: list[float]) -> float:
        return float(sorted(lengths)[(len(lengths) - 1) // 2])

    length = median([b - a for a, b in zip(downbeats, downbeats[1:])])
    if length <= 0:
        return []
    stretches = [float("-inf"), *changes, float("inf")]
    typical = [median([b - a for a, b in zip(downbeats, downbeats[1:]) if lo <= a + 0.05 < hi] or [length])
               for lo, hi in zip(stretches, stretches[1:])]

    def local(t: float) -> float:
        return typical[sum(c <= t + 0.05 for c in changes)]

    inside = [d for d in downbeats if start - 0.25 * length <= d < end - 0.25 * length]
    if not inside:
        anchor = downbeats[0] if start < downbeats[0] else downbeats[-1]
        k = (start - anchor) / length
        inside = [anchor + round(k) * length] if anchor + round(k) * length < end else [anchor + (round(k) - 1) * length]
    edges = list(inside)
    while edges[0] - start > 0.25 * local(edges[0] - 0.1):
        edges.insert(0, edges[0] - local(edges[0] - 0.1))
    later = [d for d in downbeats if d > edges[-1]]
    while edges[-1] < end - 0.25 * local(edges[-1]):
        step = local(edges[-1])
        edges.append(later.pop(0) if later and later[0] - edges[-1] <= 1.5 * step else edges[-1] + step)
        later = [d for d in later if d > edges[-1] + 0.5 * step]
    filled = [edges[0]]
    for a, b in zip(edges, edges[1:]):
        k = max(1, round((b - a) / local(a)))
        filled += [a + (b - a) * i / k for i in range(1, k + 1)]
    return filled


class _Meters:
    def __init__(self, analysis: dict):
        first = {"start": 0.0, "meter": analysis.get("meter"), "tempo": analysis.get("tempo")}
        self.changes = []
        for i, m in enumerate(analysis.get("meters") or [first]):
            time = time_signature(m["meter"]) if m.get("meter") else None
            tempo = str(round(m["tempo"])) if m.get("tempo") else None
            self.changes.append((float(m.get("start") or 0.0) if i else 0.0, time, meter_of(time)[2], tempo))
        self.written = (time_signature(analysis["meter"]) if analysis.get("meter") else None,
                        str(round(analysis["tempo"])) if analysis.get("tempo") else None)

    @property
    def starts(self) -> tuple[float, ...]:
        return tuple(c[0] for c in self.changes[1:])

    def _at(self, t: float) -> tuple:
        return next((c for c in reversed(self.changes) if c[0] <= t + 0.05), self.changes[0])

    def beats(self, t: float) -> int:
        return self._at(t)[2]

    def changes_at(self, t: float) -> bool:
        return any(abs(start - t) <= 0.05 for start in self.starts)

    def lines(self, t: float) -> list[str]:
        _, time, _, tempo = self._at(t)
        out = []
        if time and time != self.written[0]:
            out.append(f"{{time: {time}}}")
        if tempo and (tempo != self.written[1] or out):
            out.append(f"{{tempo: {tempo}}}")
        self.written = (time or self.written[0], tempo or self.written[1])
        return out


def _bar_chords(edges: list[float], segs: list[tuple], shape, meters: _Meters,
                start: float | None = None, end: float | None = None) -> list[list[tuple]]:
    out = []
    for b0, b1 in zip(edges, edges[1:]):
        beats = meters.beats(b0)
        lo = b0 if start is None else max(b0, start)
        hi = b1 if end is None else min(b1, end)
        found = [(0, shape(c), lo) for c, s, e, _ in segs if s <= lo + 0.1 < e]
        for c, s, *_ in segs:
            if lo + 0.1 < s < hi - 0.1:
                beat = min(beats - 1, max(1, round((s - b0) / (b1 - b0) * beats))) if found else 0
                found.append((beat, shape(c), s))
        out.append([f for i, f in enumerate(found) if i == 0 or f[1] != found[i - 1][1]])
    return out


def _marks(chords: list[tuple], beats: int) -> list[str]:
    at = [beat for beat, *_ in chords]
    names = [f"[{name}]" for _, name, *_ in chords]
    if at == _default_beats(len(at), beats) or at[0] != 0 or any(b <= a for a, b in zip(at, at[1:])):
        return names
    row = [DOT] * beats
    for beat, name in zip(at, names):
        row[beat] = name
    return row


def _cells(edges: list[float], bars: list[list[tuple]], meters: _Meters) -> list[tuple[float, str | None]]:
    cells, prev = [], None
    for t, chords in zip(edges, bars):
        names = [name for _, name, _ in chords]
        if meters.changes_at(t):
            prev = None
        if not names:
            cells.append((t, None))
        elif len(names) == 1 and names == prev:
            cells.append((t, REPEAT_BAR))
        else:
            cells.append((t, " ".join(_marks(chords, meters.beats(t)))))
        prev = names
    return cells


def _rows(cells: list[tuple[float, str | None]], meters: _Meters) -> list[str]:
    cells = list(cells)
    while cells and cells[0][1] is None:
        cells.pop(0)
    while cells and cells[-1][1] is None:
        cells.pop()
    rows: list[str] = []
    row: list[str] = []
    for t, cell in cells:
        change = meters.lines(t)
        if row and (change or len(row) == BARS_PER_ROW):
            rows.append("| " + " | ".join(row) + " |")
            row = []
        rows += change
        row.append(NO_CHORD if cell is None else cell)
    if row:
        rows.append("| " + " | ".join(row) + " |")
    return rows


def _bar_rows(downbeats: list[float], start: float, end: float, segs: list[tuple], shape,
              meters: _Meters) -> list[str] | None:
    edges = _bar_edges(downbeats, start, end, meters.starts)
    if not edges:
        return None
    return _rows(_cells(edges, _bar_chords(edges, segs, shape, meters, start, end), meters), meters)


def _key_tuple(analysis: dict) -> Key | None:
    key = analysis.get("key") or {}
    tonic, mode = key.get("tonic"), key.get("mode")
    if isinstance(tonic, int) and mode in ("major", "minor"):
        return (tonic, mode)
    return None


def _build_bar_summary(downbeats: list[float], duration: float, segs: list[tuple], shape, meters: _Meters) -> list[dict]:
    """Compact bar-by-bar chord timeline for Claude Opus refinement."""
    edges = _bar_edges(downbeats, 0.0, duration, meters.starts)
    if len(edges) > 1:
        bars = _bar_chords(edges, segs, shape, meters)
        out = []
        for idx, (b0, chords) in enumerate(zip(edges, bars), start=1):
            if chords:
                out.append({
                    "bar": idx,
                    "t": round(b0, 1),
                    "chords": [name for _, name, _ in chords],
                })
        return out[:220]
    return [
        {"bar": idx, "t": round(s, 1), "chords": [shape(c)]}
        for idx, (c, s, _, _) in enumerate(segs[:160], start=1)
    ]


def build_structured_draft(
    *,
    title: str,
    artist: str,
    analysis: dict,
    segments: list[tuple],
    lyrics: dict,
    duration: float,
) -> tuple[str, dict]:
    """Build clean v2 guitarist ChordPro AND structured context for Claude Opus refinement."""
    capo = int(analysis.get("capo") or 0)
    segs = _clean_segments(segments)
    key_tuple = _key_tuple(analysis)

    def shape(chord) -> str:
        return chord_name(transpose(chord, -capo))

    header = [
        f"{{title: {title}}}",
        f"{{artist: {artist}}}" if artist else None,
        f"{{key: {analysis['key']['name']}}}",
        f"{{capo: {capo}}}",
        f"{{tempo: {round(analysis['tempo'])}}}",
    ]
    out = [h for h in header if h]

    downbeats = analysis.get("downbeats") or []
    meters = _Meters(analysis)
    time_sig = time_signature(analysis["meter"]) if analysis.get("meter") else "4/4"
    if analysis.get("meter"):
        out.append(f"{{time: {time_sig}}}")

    offset = float(lyrics.get("offset", 0.0))
    timed = [(ln["t"] + offset, ln["text"]) for ln in lyrics.get("lines", []) if ln.get("t") is not None]
    if duration:
        timed = [(t, text) for t, text in timed if t < duration]
    heard = {
        (ln["t"] + offset, ln["text"]): [w + offset for w in ln["w"]]
        for ln in lyrics.get("lines", []) if ln.get("t") is not None and ln.get("w")
    }
    synced = bool(timed)

    if not timed and lyrics.get("lines"):
        texts = [ln["text"] for ln in lyrics["lines"]]
        start = segs[0][1] if segs else 0.0
        end = segs[-1][2] if segs else duration
        step = (end - start) / max(1, len(texts))
        timed = [(start + i * step, t) for i, t in enumerate(texts)]

    context = {
        "title": title,
        "artist": artist,
        "duration": round(float(duration or 0.0), 1),
        "key": analysis["key"]["name"],
        "capo": capo,
        "raw_tempo": round(float(analysis.get("raw_tempo", analysis["tempo"])), 1),
        "tempo": round(float(analysis["tempo"])),
        "time_signature": time_sig,
        "lyrics_synced": synced,
        "bars": _build_bar_summary(downbeats, float(duration or 0.0), segs, shape, meters),
    }

    if not timed:
        rows = _bar_rows(downbeats, 0.0, duration, segs, shape, meters)
        out += ["", "{c: Chords}"] + (rows if rows is not None else _chord_rows([shape(c) for c, *_ in segs]))
        text = "\n".join(out) + "\n"
        context["draft"] = text
        return text, context

    blocks = group_blocks(timed, duration, heard, split_on_gaps=synced)
    blocks = label_sections(blocks)

    def active_at(t: float):
        for chord, s, e, _ in segs:
            if s <= t < e:
                return chord
        return None

    # Build anchor-based section structures so repeated sections can be harmonized before rendering.
    structured: list[dict] = []
    last_shown: str | None = None

    for b in blocks:
        if b["kind"] == "inst":
            rows = _bar_rows(downbeats, b["start"], b["end"], segs, shape, meters)
            if rows is not None:
                if rows:
                    structured.append({"kind": "inst", "name": b["name"], "rows": rows})
                    # Track last chord ringing out of instrumental block.
                    ringing = active_at(max(b["start"], b["end"] - 0.1))
                    if ringing is not None:
                        last_shown = shape(ringing)
                continue
            names = []
            first = active_at(b["start"])
            if first is not None:
                names.append(shape(first))
            names += [shape(c) for c, s, *_ in segs if b["start"] < s < b["end"]]
            names = [n for i, n in enumerate(names) if i == 0 or n != names[i - 1]]
            if not names:
                continue
            structured.append({"kind": "inst", "name": b["name"], "rows": _chord_rows(names)})
            last_shown = names[-1]
            continue

        sec_lines: list[dict] = []
        is_section_start = True
        for t, end, text, wtimes in b["lines"]:
            current = active_at(t)
            current_name = shape(current) if current is not None else None
            need_carry = current_name is not None and (
                current_name != last_shown or (is_section_start and b["name"] in ("Chorus", "Pre-Chorus"))
            )
            anchors = place_chords_on_line(
                text,
                wtimes,
                t,
                end,
                segs,
                shape,
                carry_chord=current_name if need_carry else None,
            )
            if anchors:
                last_shown = anchors[-1][1]
            elif current_name is not None:
                last_shown = current_name
            sec_lines.append({"text": text, "anchors": anchors})
            is_section_start = False

        if sec_lines:
            structured.append({
                "kind": "lyrics",
                "name": b["name"],
                "family_id": b.get("family_id"),
                "lines": sec_lines,
            })

    harmonize_repeated_sections(structured, key_tuple=key_tuple, capo=capo)
    fold_section_loops(structured, key_tuple=key_tuple, capo=capo)

    for sec in structured:
        out += ["", f"{{c: {sec['name']}}}"]
        if sec["kind"] == "inst":
            out += sec["rows"]
        else:
            for ln in sec["lines"]:
                out.append(render_line_with_chords(ln["text"], ln["anchors"]))

    draft = "\n".join(out) + "\n"
    context["draft"] = draft
    return draft, context


def build_chordpro(
    *,
    title: str,
    artist: str,
    analysis: dict,
    segments: list[tuple],
    lyrics: dict,
    duration: float,
) -> str:
    text, _ = build_structured_draft(
        title=title,
        artist=artist,
        analysis=analysis,
        segments=segments,
        lyrics=lyrics,
        duration=duration,
    )
    return text


# --- editing one chord in place ---------------------------------------------------------------

CHORD_SYMBOL = re.compile(r"^[A-G][#b]?[A-Za-z0-9#b+()]{0,8}(/[A-G][#b]?)?$")


def replace_chord(text: str, index: int, new: str | None, expected: str | None = None) -> str:
    """Replace (or with new=None remove) the index-th inline chord, counting exactly like the chart
    page numbers them: directive lines are skipped and empty brackets "[ ]" are not chords.
    With `expected`, refuse (ValueError) if that chord isn't the one currently at `index`."""
    out, count = [], 0
    for line in text.splitlines(keepends=True):
        if _DIRECTIVE.match(line.strip()):
            out.append(line)
            continue

        def swap(m: re.Match) -> str:
            nonlocal count
            if not m.group(1).strip():
                return m.group(0)
            hit = count == index
            count += 1
            if not hit:
                return m.group(0)
            if expected is not None and m.group(1).strip() != expected:
                raise ValueError("chart changed")
            return "" if new is None else f"[{new}]"
        out.append(_INLINE.sub(swap, line))
    if index >= count:
        raise IndexError(index)
    return "".join(out)


# --- reading ChordPro back (for the chart view) --------------------------------------------------

_DIRECTIVE = re.compile(r"^\{\s*([a-zA-Z_]+)\s*(?::\s*(.*?))?\s*\}$")
_INLINE = re.compile(r"\[([^\]]+)\]")


def _mark(word: str) -> str | None:
    if word in (DOT, REPEAT_BAR):
        return word
    return NO_CHORD if word.upper() == NO_CHORD else None


def bar_row(parts: list[tuple]) -> tuple[list[tuple], list[list[tuple]]]:
    cells: list[list[list]] = [[]]
    for chord, text in parts:
        if chord:
            cells[-1].append(["chord", chord, ""])
        for i, piece in enumerate(text.split("|")):
            if i:
                cells.append([])
            for tok in re.findall(r"\S+|\s+", piece):
                if mark := _mark(tok):
                    cells[-1].append(["mark", mark, ""])
                elif cells[-1]:
                    cells[-1][-1][2] += tok
                elif not tok.isspace():
                    cells[-1].append(["", None, tok])
    if len(cells) > 1 and not cells[-1]:
        cells.pop()
    return [tuple(c) for c in cells[0]], [[tuple(c) for c in cell] for cell in cells[1:]]


def line_kind(parts: list[tuple]) -> str:
    text = "".join(t for _, t in parts)
    if "|" in text:
        pickup, bars = bar_row(parts)
        return "lyric-bars" if any(t.strip() for cell in [pickup, *bars] for *_, t in cell) else "bars"
    return "chords-only" if not text.strip() else ""


def bar_cells(parts: list[tuple]) -> list[list[tuple[str, str]]]:
    pickup, bars = bar_row(parts)
    return [[(kind, value) for kind, value, _ in cell] for cell in ([pickup] if pickup else []) + bars]


def tempo_label(time: str | None, tempo: str | None, meter: str | None = None) -> str:
    count, unit, beats = meter_of(time or meter)
    note = "♩." if beats != count else {4: "♩", 8: "♪"}.get(unit)
    speed = (f"{note} = {tempo}" if note else f"{tempo} bpm") if tempo else ""
    return " · ".join(x for x in (time, speed) if x)


def parse_chordpro(text: str) -> dict:
    meta: dict[str, str] = {}
    sections: list[dict] = []
    music = False
    now: dict[str, str | None] = {}
    for raw in text.splitlines():
        line = raw.rstrip()
        if m := _DIRECTIVE.match(line.strip()):
            name, value = m.group(1).lower(), (m.group(2) or "")
            if name in ("c", "comment", "section", "start_of_verse", "start_of_chorus", "sov", "soc"):
                default = {"start_of_chorus": "Chorus", "soc": "Chorus", "start_of_verse": "Verse", "sov": "Verse"}
                sections.append({"name": value or default.get(name, ""), "lines": [], "changes": {}})
            elif name in ("time", "tempo") and sections and (music or name in meta):
                now[name] = value
                at = sections[-1]["changes"].setdefault(len(sections[-1]["lines"]), {"time": None, "tempo": None})
                at[name] = value
                at["label"] = tempo_label(at["time"], at["tempo"], now.get("time"))
            else:
                meta[name] = value
                now[name] = value
            continue
        if not line.strip():
            continue
        if not sections:
            sections.append({"name": "", "lines": [], "changes": {}})
        parts: list[tuple[str | None, str]] = []
        pos, pending = 0, None
        for m in _INLINE.finditer(line):
            before = line[pos:m.start()]
            if before or pending is not None:
                parts.append((pending, before))
            pending, pos = m.group(1).strip(), m.end()
        tail = line[pos:]
        if tail or pending is not None:
            parts.append((pending, tail))
        sections[-1]["lines"].append(parts)
        music = True
    return {"meta": meta, "sections": sections}
