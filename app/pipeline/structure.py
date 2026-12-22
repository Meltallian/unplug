"""Repetition-aware section clustering, nearest-word chord snapping, and harmonic consensus.

Turns timed lyric lines + chord segments into clean guitarist sections where repeated sections
(especially Choruses, Pre-Choruses, and Bridges) share a unified chord progression and word
alignment instead of drifting apart from bar-by-bar decoder jitter.
"""

from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher
from statistics import median

from app.music import Key, diatonic, parse_chord, plain, transpose

INSTRUMENTAL_GAP = 6.0
SECTION_GAP = 4.5
MAX_LINE = 8.0
SAME_LINE = 0.8
MIN_REFRAIN = 2
MAX_FUZZY_LINES = 250
ANTICIPATION = 0.25


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def _alike(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    if min(len(a), len(b)) < SAME_LINE / (2 - SAME_LINE) * max(len(a), len(b)):
        return False
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    return matcher.quick_ratio() >= SAME_LINE and matcher.ratio() >= SAME_LINE


def group_blocks(
    timed_lines: list[tuple[float, str]],
    duration: float,
    heard_map: dict[tuple[float, str], list[float]] | None = None,
    *,
    instrumental_gap: float = INSTRUMENTAL_GAP,
    section_gap: float = SECTION_GAP,
    split_on_gaps: bool = True,
) -> list[dict]:
    """Split timed lines into alternating instrumental and lyric blocks."""
    heard_map = heard_map or {}
    blocks: list[dict] = []
    prev_end = 0.0
    prev_vocal_end: float | None = None

    for i, (t, text) in enumerate(timed_lines):
        if not text:
            if blocks and blocks[-1]["kind"] == "lyrics":
                blocks[-1]["closed"] = True
            prev_vocal_end = None
            continue
        nxt = next((t2 for t2, x in timed_lines[i + 1:] if x), duration)
        end = min(nxt, t + MAX_LINE)
        wtimes = heard_map.get((t, text))

        if t - prev_end >= instrumental_gap or (not blocks and t > 2.0):
            blocks.append({"kind": "inst", "start": prev_end, "end": t})
        elif (
            split_on_gaps
            and blocks
            and blocks[-1]["kind"] == "lyrics"
            and not blocks[-1].get("closed")
            and prev_vocal_end is not None
            and (t - prev_vocal_end) >= section_gap
            and len(blocks[-1]["lines"]) >= 2
        ):
            blocks[-1]["closed"] = True

        if not blocks or blocks[-1]["kind"] != "lyrics" or blocks[-1].get("closed"):
            blocks.append({"kind": "lyrics", "lines": []})
        blocks[-1]["lines"].append((t, end, text, wtimes))
        prev_end = end
        if wtimes:
            prev_vocal_end = wtimes[-1] + 0.8
        else:
            prev_vocal_end = t + min(4.0, 0.35 * max(1, len(text.split())))

    if duration - prev_end >= 2.0:
        blocks.append({"kind": "inst", "start": prev_end, "end": duration})
    return blocks


def split_by_repetition(blocks: list[dict]) -> list[dict]:
    """Cut lyric blocks where lyrics transition between unique lines and repeated sections.

    Repeated runs are split when an opener line returns, so back-to-back choruses or repeated
    verses stay separate blocks that can be clustered and harmonized consistently.
    """
    texts = [_norm(line[2]) for b in blocks if b["kind"] == "lyrics" for line in b["lines"]]
    times = Counter(texts)
    comes_back = [bool(a) and times[a] > 1 for a in texts]

    if len(texts) <= MAX_FUZZY_LINES:
        once = sorted({a for a in texts if a and times[a] == 1}, key=len)
        again = {a for a in texts if a and times[a] > 1}
        for i, a in enumerate(once):
            if any(_alike(a, b) for b in once[i + 1:] if len(b) * SAME_LINE <= len(a) * (2 - SAME_LINE)) \
                    or any(_alike(a, b) for b in again):
                again.add(a)
        fuzzy = {a for a in once if a in again or any(_alike(a, b) for b in again)}
        comes_back = [c or a in fuzzy for c, a in zip(comes_back, texts)]

    out: list[dict] = []
    seen = 0
    openers: list[str] = []

    for block in blocks:
        if block["kind"] != "lyrics":
            out.append(block)
            continue
        n = len(block["lines"])
        flags = list(comes_back[seen:seen + n])
        norm = texts[seen:seen + n]
        seen += n

        for i in range(1, n - 1):
            if flags[i - 1] == flags[i + 1] != flags[i]:
                flags[i] = flags[i - 1]

        runs: list[list[int]] = []
        for i in range(n):
            if runs and flags[runs[-1][-1]] == flags[i]:
                runs[-1].append(i)
            else:
                runs.append([i])

        merged: list[list[int]] = []
        for run in runs:
            if merged and (len(run) < MIN_REFRAIN or len(merged[-1]) < MIN_REFRAIN):
                merged[-1] += run
            else:
                merged.append(run)

        for run in merged:
            repeats = sum(flags[i] for i in run) * 2 > len(run)
            parts: list[list[int]] = [[]]
            if repeats and norm[run[0]]:
                openers.append(norm[run[0]])
            for i in run:
                if repeats and len(parts[-1]) >= MIN_REFRAIN and any(_alike(norm[i], o) for o in openers):
                    parts.append([])
                parts[-1].append(i)
            for part in parts:
                out.append({
                    "kind": "lyrics",
                    "lines": [block["lines"][i] for i in part],
                    "repeats": repeats,
                })
    return out


def _same_part(x: dict, y: dict) -> bool:
    short, long = sorted((x, y), key=lambda b: len(b["lines"]))
    if not short["lines"]:
        return False
    theirs = [_norm(line[2]) for line in long["lines"]]
    shared = sum(any(_alike(_norm(line[2]), t) for t in theirs) for line in short["lines"])
    return shared >= 0.55 * len(short["lines"])


def label_sections(blocks: list[dict]) -> list[dict]:
    """Cluster repeated lyric blocks into families and assign guitarist section labels."""
    blocks = split_by_repetition(blocks)
    lyric_blocks = [b for b in blocks if b["kind"] == "lyrics"]

    # Group ALL lyric blocks that match another lyric block into families (even if one
    # occurrence wasn't flagged by split_by_repetition due to a short tag/typo).
    families: list[list[dict]] = []
    for b in lyric_blocks:
        family = next((f for f in families if any(_same_part(b, other) for other in f)), None)
        if family is None:
            families.append([b])
        else:
            family.append(b)

    repeated_families = [f for f in families if len(f) >= 2]
    family_id_by_block: dict[int, int] = {}
    for fid, fam in enumerate(repeated_families):
        for b in fam:
            family_id_by_block[id(b)] = fid

    def _family_score(fam: list[dict]) -> tuple[float, int, float]:
        avg_len = sum(len(b["lines"]) for b in fam) / len(fam)
        size_bonus = 4.0 if avg_len >= 3 else 0.0
        # Slight bonus for appearing later (a repeated Verse 1 is less often the Chorus than a later hook).
        last_pos = max(lyric_blocks.index(b) for b in fam)
        return (len(fam) * avg_len + size_bonus, len(fam), float(last_pos))

    chorus_fam: list[dict] = max(repeated_families, key=_family_score) if repeated_families else []
    chorus_ids = {id(b) for b in chorus_fam}
    chorus_positions = [i for i, b in enumerate(blocks) if id(b) in chorus_ids]

    first_lyric_idx = next((i for i, b in enumerate(blocks) if b["kind"] == "lyrics"), 0)
    secondary_labels: dict[int, str] = {}
    for fid, fam in enumerate(repeated_families):
        if fam is chorus_fam:
            continue
        avg_len = sum(len(b["lines"]) for b in fam) / len(fam)
        positions = [i for i, b in enumerate(blocks) if b in fam]
        if avg_len <= 2.5 and chorus_positions:
            after_chorus = sum((p - 1) in chorus_positions for p in positions)
            before_chorus = sum((p + 1) in chorus_positions for p in positions)
            if after_chorus > 0 and after_chorus >= before_chorus and positions[0] > chorus_positions[0]:
                secondary_labels[fid] = "Post-Chorus"
                continue
            if before_chorus > 0 and positions[0] > first_lyric_idx:
                secondary_labels[fid] = "Pre-Chorus"
                continue
        if len(fam) == 2 and avg_len >= 3 and positions[0] > (len(blocks) // 3):
            secondary_labels[fid] = "Bridge"
        else:
            secondary_labels[fid] = ""

    verse = 0
    for idx, b in enumerate(blocks):
        if b["kind"] == "inst":
            if idx == 0:
                b["name"] = "Intro"
            elif idx == len(blocks) - 1:
                b["name"] = "Outro"
            else:
                b["name"] = "Interlude"
            b["family_id"] = None
            continue

        fid = family_id_by_block.get(id(b))
        b["family_id"] = fid
        if id(b) in chorus_ids:
            b["name"] = "Chorus"
        elif fid is not None and secondary_labels.get(fid):
            b["name"] = secondary_labels[fid]
        else:
            verse += 1
            b["name"] = f"Verse {verse}"

    return blocks


def _word_spans(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", text)]


def _estimated_word_times(spans: list[tuple[int, int, str]], line_start: float, line_end: float) -> list[float]:
    if not spans:
        return []
    span = max(line_end - line_start, 0.5)
    total_chars = max(1, len(" ".join(w for _, _, w in spans)))
    out = []
    pos = 0
    for _, _, w in spans:
        out.append(line_start + span * pos / total_chars)
        pos += len(w) + 1
    return out


def _dedupe_anchors(anchors: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Keep one chord per word position (last wins if same slot) and drop adjacent duplicates."""
    by_idx: dict[int, str] = {}
    for idx, name in anchors:
        by_idx[idx] = name
    out: list[tuple[int, str]] = []
    for idx in sorted(by_idx):
        name = by_idx[idx]
        if out and out[-1][1] == name:
            continue
        out.append((idx, name))
    return out


def place_chords_on_line(
    text: str,
    word_times: list[float] | None,
    line_start: float,
    line_end: float,
    segs: list[tuple],
    shape,
    *,
    carry_chord: str | None = None,
    anticipation: float = ANTICIPATION,
) -> list[tuple[int, str]]:
    """Anchor chord changes inside [line_start - anticipation, line_end) onto word indices."""
    spans = _word_spans(text)
    if not spans:
        return []
    n_words = len(spans)
    wtimes = word_times if (word_times and len(word_times) == n_words) else _estimated_word_times(
        spans, line_start, line_end
    )

    anchors: list[tuple[int, str]] = []
    lo = line_start - anticipation
    hi = line_end

    # Chords starting during (or anticipating) this line.
    for chord, s, e, _ in segs:
        if lo <= s < hi:
            name = shape(chord)
            # Snap to closest word onset if within anticipation tolerance.
            best_i = min(range(n_words), key=lambda i: abs(wtimes[i] - s))
            if abs(wtimes[best_i] - s) <= anticipation:
                idx = best_i
            else:
                after = [i for i, wt in enumerate(wtimes) if wt >= s - 0.05]
                if after:
                    idx = after[0]
                elif s <= wtimes[-1] + anticipation:
                    idx = n_words - 1
                else:
                    # Chord starts well after the last sung word; skip trailing dangle here.
                    continue
            anchors.append((idx, name))

    # Carry ringing chord at start of line when requested (section start or chord changed).
    if carry_chord is not None and (not anchors or anchors[0][0] > 0):
        # Avoid prepending duplicate if the first anchor is already at word 0 or same chord at word 1.
        if not anchors or anchors[0][1] != carry_chord or anchors[0][0] > 1:
            anchors.insert(0, (0, carry_chord))

    return _dedupe_anchors(anchors)


def _diatonic_names(key_tuple: Key | None, capo: int) -> set[str]:
    if not key_tuple:
        return set()
    return {chord_name_plain(transpose(c, -capo)) for c in diatonic(key_tuple)}


def chord_name_plain(chord) -> str:
    from app.music import chord_name

    return chord_name(plain(chord))


def _is_diatonic_name(name: str, key_tuple: Key | None, capo: int) -> bool:
    if not key_tuple:
        return False
    parsed = parse_chord(name)
    if not isinstance(parsed, tuple):
        return False
    return plain(transpose(parsed, capo)) in diatonic(key_tuple)


def harmonize_repeated_sections(
    sections: list[dict],
    key_tuple: Key | None = None,
    capo: int = 0,
) -> list[dict]:
    """Unify chord progressions and word anchor positions across repeated section families.

    Each lyric section is expected to have:
      {"kind": "lyrics", "name": str, "family_id": int | None,
       "lines": [{"text": str, "anchors": list[tuple[int, str]]}, ...]}
    """
    families: dict[int, list[dict]] = {}
    for sec in sections:
        fid = sec.get("family_id")
        if sec.get("kind") == "lyrics" and fid is not None:
            families.setdefault(fid, []).append(sec)

    # Pre-count global chord frequency across the whole song for tie-breaking.
    global_counts: Counter[str] = Counter()
    for sec in sections:
        if sec.get("kind") == "lyrics":
            for ln in sec.get("lines", []):
                for _, cname in ln.get("anchors", []):
                    global_counts[cname] += 1

    for fam in families.values():
        if len(fam) < 2:
            continue

        # Build aligned line slots using the first occurrence as the template.
        template = fam[0]["lines"]
        for slot_idx in range(len(template)):
            tmpl_norm = _norm(template[slot_idx]["text"])
            aligned: list[dict] = [template[slot_idx]]
            for other_sec in fam[1:]:
                if len(other_sec["lines"]) == len(template):
                    aligned.append(other_sec["lines"][slot_idx])
                else:
                    match = next(
                        (ln for ln in other_sec["lines"] if _alike(_norm(ln["text"]), tmpl_norm)),
                        None,
                    )
                    if match is not None:
                        aligned.append(match)

            if len(aligned) < 2:
                continue

            anchor_lists = [ln["anchors"] for ln in aligned if ln.get("anchors")]
            if not anchor_lists:
                continue

            # Determine consensus chord count (mode; tie-break prefers higher if balanced with >=2).
            count_freq = Counter(len(al) for al in anchor_lists)
            best_count = max(count_freq.items(), key=lambda kv: (kv[1], kv[0]))[0]
            if best_count == 0:
                continue

            # Prefer instances that have the consensus count when voting per slot.
            exact = [al for al in anchor_lists if len(al) == best_count]
            voters = exact if len(exact) >= 2 else anchor_lists

            consensus_slots: list[tuple[int, str]] = []
            for k in range(best_count):
                slot_chords = [al[k][1] for al in voters if k < len(al)]
                slot_indices = [al[k][0] for al in voters if k < len(al)]
                if not slot_chords:
                    continue

                chord_freq = Counter(slot_chords)
                best_chord = max(
                    chord_freq,
                    key=lambda cname: (
                        chord_freq[cname],
                        1 if _is_diatonic_name(cname, key_tuple, capo) else 0,
                        global_counts[cname],
                    ),
                )
                med_idx = int(round(median(slot_indices)))
                consensus_slots.append((med_idx, best_chord))

            # Apply consensus back to every aligned line, clamping indices and preserving order.
            for ln in aligned:
                n_words = max(1, len(_word_spans(ln["text"])))
                placed: list[tuple[int, str]] = []
                last_idx = -1
                for raw_idx, cname in consensus_slots:
                    idx = max(0, min(raw_idx, n_words - 1))
                    if idx <= last_idx:
                        if last_idx + 1 < n_words:
                            idx = last_idx + 1
                        else:
                            # Keep last chord slot clamped cleanly.
                            idx = n_words - 1
                    placed.append((idx, cname))
                    last_idx = idx
                ln["anchors"] = _dedupe_anchors(placed)

    return sections


def _primary_root(anchors: list[tuple[int, str]]) -> int | None:
    if not anchors:
        return None
    parsed = parse_chord(anchors[0][1])
    return parsed[0] if isinstance(parsed, tuple) else None


def fold_section_loops(
    sections: list[dict],
    key_tuple: Key | None = None,
    capo: int = 0,
) -> list[dict]:
    """Stabilize repeating 4-line chord loops inside long Verses/Choruses.

    Also caps short lyric lines (<= 3 words) to at most 2 chords so metal/rock vocal arpeggios
    don't produce cluttered 3-chord pileups on tiny phrases.
    """
    global_counts: Counter[str] = Counter()
    for sec in sections:
        if sec.get("kind") == "lyrics":
            for ln in sec.get("lines", []):
                for _, cname in ln.get("anchors", []):
                    global_counts[cname] += 1

    for sec in sections:
        if sec.get("kind") != "lyrics":
            continue
        lines = sec.get("lines", [])

        # Trim noisy 3+ chord pileups on very short lines (<= 3 words).
        for ln in lines:
            n_words = len(_word_spans(ln["text"]))
            if n_words <= 3 and len(ln.get("anchors", [])) > 2:
                ln["anchors"] = [ln["anchors"][0], ln["anchors"][-1]]

        if len(lines) < 8 or len(lines) % 4 != 0:
            continue

        n_cycles = len(lines) // 4
        # Compare primary roots across 4-line cycles.
        matches = 0
        total_slots = 0
        for slot in range(4):
            roots = [_primary_root(lines[c * 4 + slot].get("anchors", [])) for c in range(n_cycles)]
            valid = [r for r in roots if r is not None]
            if len(valid) >= 2:
                total_slots += 1
                top_count = Counter(valid).most_common(1)[0][1]
                if top_count >= 2 and top_count / len(valid) >= 0.5:
                    matches += 1

        if total_slots < 3 or matches / total_slots < 0.5:
            continue

        # Fold each slot across the cycles by majority chord vote + diatonic tie-break.
        for slot in range(4):
            slot_lines = [lines[c * 4 + slot] for c in range(n_cycles)]
            chord_seqs = [ln.get("anchors", []) for ln in slot_lines if ln.get("anchors")]
            if len(chord_seqs) < 2:
                continue
            count_freq = Counter(len(seq) for seq in chord_seqs)
            best_count = max(count_freq.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            if best_count == 0 or best_count > 3:
                continue
            voters = [seq for seq in chord_seqs if len(seq) == best_count]
            if len(voters) < 2:
                continue
            chosen: list[str] = []
            for k in range(best_count):
                cands = [seq[k][1] for seq in voters if k < len(seq)]
                freq = Counter(cands)
                best_chord = max(
                    freq,
                    key=lambda cname: (
                        freq[cname],
                        1 if _is_diatonic_name(cname, key_tuple, capo) else 0,
                        global_counts[cname],
                    ),
                )
                chosen.append(best_chord)
            for ln in slot_lines:
                old = ln.get("anchors", [])
                n_words = max(1, len(_word_spans(ln["text"])))
                if len(old) == best_count:
                    ln["anchors"] = _dedupe_anchors([(idx, c) for (idx, _), c in zip(old, chosen)])
                else:
                    # Spread evenly across the line when chord count changes.
                    idxs = [int(round(k * max(0, n_words - 1) / max(1, best_count))) for k in range(best_count)]
                    ln["anchors"] = _dedupe_anchors(list(zip(idxs, chosen)))

    return sections


def render_line_with_chords(text: str, anchors: list[tuple[int, str]]) -> str:
    """Render a sung line as clean ChordPro: `[Chord]word` with no bar slashes or dots."""
    clean_text = text.replace("|", "/")
    spans = _word_spans(clean_text)
    if not spans or not anchors:
        return clean_text

    by_word: dict[int, str] = {}
    for idx, cname in anchors:
        clamped = max(0, min(idx, len(spans) - 1))
        by_word[clamped] = cname

    out: list[str] = []
    cursor = 0
    for i, (start, end, _) in enumerate(spans):
        out.append(clean_text[cursor:start])
        if i in by_word:
            out.append(f"[{by_word[i]}]")
        out.append(clean_text[start:end])
        cursor = end
    out.append(clean_text[cursor:])
    return "".join(out)
