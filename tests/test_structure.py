from app.pipeline.chords import smooth_blips
from app.pipeline.chart import build_chordpro
from app.pipeline.rhythm import normalize_guitar_tempo
from app.pipeline.structure import (
    group_blocks,
    harmonize_repeated_sections,
    label_sections,
    place_chords_on_line,
    render_line_with_chords,
)

C, AM, E, EM, G, F, D = (0, "maj"), (9, "min"), (4, "maj"), (4, "min"), (7, "maj"), (5, "maj"), (2, "maj")


def test_normalize_guitar_tempo_fixes_half_and_double_time():
    # Half-time rock song (like Love Psychosis: 70.5 BPM with 2 chords/bar -> 141 BPM)
    assert normalize_guitar_tempo(70.54, 4, chords_per_bar=2.0) == 141.08
    # Genuine slow ballad stays slow when harmonic rhythm is 1 chord/bar
    assert normalize_guitar_tempo(72.0, 4, chords_per_bar=1.0) == 72.0
    # Clear half-time / double-time
    assert normalize_guitar_tempo(60.0, 4) == 120.0
    assert normalize_guitar_tempo(192.0, 4) == 96.0
    # 3/4 and 6/8
    assert normalize_guitar_tempo(52.0, 3) == 104.0
    assert normalize_guitar_tempo(140.0, 6) == 70.0
    assert normalize_guitar_tempo(50.0, 6) == 50.0


def test_smooth_blips_collapses_short_aba_jitter():
    segs = [
        {"chord": C, "start": 0.0, "end": 2.0, "beats": 4},
        {"chord": G, "start": 2.0, "end": 2.5, "beats": 1},
        {"chord": C, "start": 2.5, "end": 5.0, "beats": 5},
        {"chord": F, "start": 5.0, "end": 5.5, "beats": 1},  # moving to G, NOT A->B->A
        {"chord": G, "start": 5.5, "end": 8.0, "beats": 5},
    ]
    out = smooth_blips(segs)
    assert [(s["chord"], s["start"], s["end"]) for s in out] == [
        (C, 0.0, 5.0),
        (F, 5.0, 5.5),
        (G, 5.5, 8.0),
    ]


def test_label_sections_picks_real_chorus_over_short_post_chorus():
    verse1 = ["Light me up your cigarette", "Let you drag me till my dying breath", "Wait outside for you to let me in", "Rather end up dead than alone again"]
    chorus = [
        "I need you",
        "Even at your worst",
        "Even if it hurts",
        "I'd bleed for you",
        "Say it and it's yours",
        "Even if it hurts",
    ]
    tag = ["Even if it hurts even if it hurts", "Even if it hurts even if it hurts"]
    verse2 = ["Keep my love be my drug", "Tried to live but died for the rush", "Skipped the buzz did too much", "This line we walk is so dangerous"]
    timed = []
    t = 10.0
    for block in (verse1, chorus, tag, verse2, chorus, tag, chorus):
        for ln in block:
            timed.append((t, ln))
            t += 2.0
        timed.append((t, ""))
        t += 1.0
    labeled = label_sections(group_blocks(timed, duration=t + 2.0))
    names = [b["name"] for b in labeled if b["kind"] == "lyrics"]
    assert names == ["Verse 1", "Chorus", "Post-Chorus", "Verse 2", "Chorus", "Post-Chorus", "Chorus"]


def test_harmonize_repeated_sections_unifies_chords_and_word_positions():
    sections = [
        {
            "kind": "lyrics", "name": "Chorus", "family_id": 0,
            "lines": [
                {"text": "Even if it hurts tonight", "anchors": [(0, "C"), (3, "Am")]},
                {"text": "Say it and it's yours", "anchors": [(0, "E"), (4, "B")]},
            ],
        },
        {
            "kind": "lyrics", "name": "Chorus", "family_id": 0,
            "lines": [
                {"text": "Even if it hurts tonight", "anchors": [(0, "C"), (3, "Am")]},
                {"text": "Say it and it's yours", "anchors": [(0, "Em"), (3, "B")]},
            ],
        },
        {
            "kind": "lyrics", "name": "Chorus", "family_id": 0,
            "lines": [
                {"text": "Even if it hurts tonight", "anchors": [(0, "C"), (4, "Am")]},
                {"text": "Say it and it's yours", "anchors": [(0, "Em"), (4, "B")]},
            ],
        },
    ]
    harmonize_repeated_sections(sections, key_tuple=(4, "minor"), capo=0)
    assert [sec["lines"][0]["anchors"] for sec in sections] == [[(0, "C"), (3, "Am")]] * 3
    assert [sec["lines"][1]["anchors"] for sec in sections] == [[(0, "Em"), (4, "B")]] * 3


def test_place_chords_on_line_snaps_with_anticipation_and_renders_cleanly():
    text = "I walk a lonely road"
    wtimes = [10.0, 10.5, 11.0, 11.5, 12.5]
    # G changes at 12.32s — within 0.25s anticipation of "road" (12.5s)
    segs = [(EM, 9.0, 12.32, 6), (G, 12.32, 16.0, 8)]
    anchors = place_chords_on_line(text, wtimes, 10.0, 14.0, segs, lambda c: "Em" if c == EM else "G", carry_chord="Em")
    assert anchors == [(0, "Em"), (4, "G")]
    assert render_line_with_chords(text, anchors) == "[Em]I walk a lonely [G]road"


def test_build_chordpro_v2_keeps_intro_bars_and_clean_harmonized_choruses():
    analysis = {
        "capo": 0,
        "key": {"tonic": 0, "mode": "major", "name": "C"},
        "tempo": 120.0,
        "meter": 4,
        "downbeats": [float(t) for t in range(0, 60, 2)],
    }
    segs = [
        (AM, 0.0, 4.0, 8), (F, 4.0, 8.0, 8),
        # Chorus 1: C -> G
        (C, 8.0, 12.0, 8), (G, 12.0, 16.0, 8),
        # Chorus 2: C -> G
        (C, 20.0, 24.0, 8), (G, 24.0, 28.0, 8),
        # Chorus 3 (noisy decoder picked Em instead of G)
        (C, 32.0, 36.0, 8), (EM, 36.0, 40.0, 8),
    ]
    lyrics = {"offset": 0.0, "lines": [
        {"t": 8.0, "text": "Hold me close tonight"},
        {"t": 12.0, "text": "Do not let me go"},
        {"t": 16.0, "text": ""},
        {"t": 20.0, "text": "Hold me close tonight"},
        {"t": 24.0, "text": "Do not let me go"},
        {"t": 28.0, "text": ""},
        {"t": 32.0, "text": "Hold me close tonight"},
        {"t": 36.0, "text": "Do not let me go"},
    ]}
    text = build_chordpro(title="Song", artist="Band", analysis=analysis, segments=segs, lyrics=lyrics, duration=42.0)
    assert "{c: Intro}\n| [Am] | % | [F] | % |" in text
    chorus_chunks = text.split("{c: Chorus}")[1:]
    assert len(chorus_chunks) == 3
    for chunk in chorus_chunks:
        lines = [ln for ln in chunk.splitlines() if ln.strip() and not ln.startswith("{")]
        assert all("|" not in ln for ln in lines)
        assert "[C]Hold me close tonight" in lines
        assert "[G]Do not let me go" in lines


def test_normal_four_second_vocal_lines_do_not_fragment_verse_or_chorus():
    verse = [
        "Light me up your cigarette",
        "Let you drag me till my dying breath",
        "I will be back wipe the sweat",
        "Wait outside for you to let me in",
    ]
    chorus = [
        "Hold me close tonight",
        "Do not let me go",
        "Say it and it is yours",
        "Even if it hurts",
    ]
    timed = []
    t = 10.0
    for block in (verse, chorus):
        for ln in block:
            timed.append((t, ln))
            t += 4.0  # normal mid-tempo vocal cadence (previously fragmented at 3.5s)
    blocks = group_blocks(timed, duration=t + 2.0)
    lyric_blocks = [b for b in blocks if b["kind"] == "lyrics"]
    assert len(lyric_blocks) == 1
    assert len(lyric_blocks[0]["lines"]) == 8


def test_fold_section_loops_stabilizes_repeating_four_line_verse():
    from app.pipeline.structure import fold_section_loops

    sections = [
        {
            "kind": "lyrics",
            "name": "Verse 1",
            "family_id": None,
            "lines": [
                {"text": "line one here now", "anchors": [(0, "Em")]},
                {"text": "line two here now", "anchors": [(0, "C")]},
                {"text": "line three here now", "anchors": [(0, "G")]},
                {"text": "line four here now", "anchors": [(0, "D")]},
                # Second 4-line cycle: bar 2 has a noisy Am glitch instead of C, line 3 matches
                {"text": "line five here now", "anchors": [(0, "Em")]},
                {"text": "line six here now", "anchors": [(0, "Am")]},
                {"text": "line seven here now", "anchors": [(0, "G")]},
                {"text": "line eight here now", "anchors": [(0, "D")]},
                # Third 4-line cycle confirms C on slot 1
                {"text": "line nine here now", "anchors": [(0, "Em")]},
                {"text": "line ten here now", "anchors": [(0, "C")]},
                {"text": "line eleven here now", "anchors": [(0, "G")]},
                {"text": "line twelve here now", "anchors": [(0, "D")]},
            ],
        },
        {
            "kind": "lyrics",
            "name": "Tag",
            "family_id": None,
            "lines": [
                {"text": "oh yeah now", "anchors": [(0, "Em"), (1, "D"), (2, "C")]},
            ],
        },
    ]
    fold_section_loops(sections, key_tuple=(4, "minor"), capo=0)
    # Slot 1 across all 3 cycles unified to C
    assert [sections[0]["lines"][c * 4 + 1]["anchors"] for c in range(3)] == [[(0, "C")]] * 3
    # Short <= 3 word line capped to 2 chords
    assert len(sections[1]["lines"][0]["anchors"]) == 2


