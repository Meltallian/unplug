import numpy as np

from app.pipeline.chart import build_chordpro, parse_chordpro
from app.pipeline.lyrics import choose_match, estimate_offset, guess_artist_track, parse_lrc

ANALYSIS = {"capo": 0, "key": {"name": "C"}, "tempo": 90.0}
C, AM, F, G = (0, "maj"), (9, "min"), (5, "maj"), (7, "maj")


def test_guess_artist_track():
    assert guess_artist_track({"title": "Paleface Swiss - River Of Sorrows (unplugged) feat.  Ron Deris"}) == \
        ("Paleface Swiss", "River Of Sorrows (unplugged)")
    assert guess_artist_track({"title": "Green Day - Boulevard Of Broken Dreams [Official Music Video] [4K Upgrade]"}) == \
        ("Green Day", "Boulevard Of Broken Dreams")
    assert guess_artist_track({"title": 'Architects - "Doomsday"'}) == ("Architects", "Doomsday")
    assert guess_artist_track({"title": "Woodkid – To The Wilder (from DEATH STRANDING 2: ON THE BEACH) | Lyric Video"})[0] == "Woodkid"


def test_choose_match_prefers_same_variant_and_synced():
    results = [
        {"artistName": "Paleface Swiss", "trackName": "River Of Sorrows", "duration": 243, "syncedLyrics": "x"},
        {"artistName": "Paleface Swiss", "trackName": "River Of Sorrows (Unplugged)", "duration": 267, "syncedLyrics": "x"},
        {"artistName": "Someone Else", "trackName": "River Of Sorrows (Unplugged)", "duration": 284, "syncedLyrics": "x"},
    ]
    m = choose_match(results, "Paleface Swiss", "River Of Sorrows (unplugged)", 284)
    assert m["duration"] == 267


def test_parse_lrc():
    assert parse_lrc("[00:12.50] Hello\n[01:02.00]\n") == [{"t": 12.5, "text": "Hello"}, {"t": 62.0, "text": ""}]


def test_estimate_offset_finds_shift():
    hop = 0.1
    act = -np.ones(600)
    for start in (20, 30, 40):
        act[int(start / hop):int((start + 3) / hop)] = 1.0
    lines = [{"t": t, "text": "la"} for t in (10, 20, 30)]
    assert abs(estimate_offset(lines, act, hop, 60, 50) - 10) < 0.5


def test_chart_places_chords_and_names_chorus():
    segs = [(AM, 0, 4, 4), (C, 4, 8, 4), (F, 8, 10, 4), (G, 10, 12, 4), (AM, 12, 16, 4), (C, 16, 20, 4),
            (F, 20, 24, 4), (G, 24, 28, 4)]
    lyrics = {"offset": 0.0, "lines": [
        {"t": 4.0, "text": "Verse line one"}, {"t": 8.0, "text": "Hook line here"}, {"t": 10.0, "text": "hook again"},
        {"t": 12.0, "text": ""},
        {"t": 16.0, "text": "Hook line here"}, {"t": 18.0, "text": "hook again"},
    ]}
    text = build_chordpro(title="T", artist="A", analysis=ANALYSIS, segments=segs, lyrics=lyrics, duration=28)
    assert "{c: Intro}" in text and "[Am]" in text
    assert "[C]Verse line one" in text
    parsed = parse_chordpro(text)
    assert parsed["sections"][0]["name"] == "Intro"
    assert parsed["meta"]["key"] == "C"


def test_chart_uses_capo_shapes():
    analysis = {**ANALYSIS, "capo": 2}
    segs = [((4, "min"), 0, 8, 8)]
    text = build_chordpro(title="T", artist="", analysis=analysis, segments=segs, lyrics={"lines": []}, duration=8)
    assert "[Dm]" in text and "{capo: 2}" in text


def test_short_chords_are_merged():
    segs = [(C, 0, 4, 4), (G, 4, 4.5, 1), (C, 4.5, 8, 4)]
    text = build_chordpro(title="T", artist="", analysis=ANALYSIS, segments=segs, lyrics={"lines": []}, duration=8)
    assert "[G]" not in text


def test_parse_chordpro_inline():
    p = parse_chordpro("{c: Verse}\n[Am]Is it so [C]perfect now\nno chords here\n[F]  [G]\n")
    line = p["sections"][0]["lines"][0]
    assert line == [("Am", "Is it so "), ("C", "perfect now")]
    assert p["sections"][0]["lines"][1] == [(None, "no chords here")]
    assert p["sections"][0]["lines"][2] == [("F", "  "), ("G", "")]


def test_guess_more_title_shapes():
    assert guess_artist_track({"title": "The Devil Wears Prada- Chemical (Official Music Video)"}) == \
        ("The Devil Wears Prada", "Chemical")
    assert guess_artist_track({"title": "Woodkid – To The Wilder (from DEATH STRANDING 2: ON THE BEACH) | Lyric Video"}) == \
        ("Woodkid", "To The Wilder (from DEATH STRANDING 2: ON THE BEACH)")


def test_no_offset_when_same_length():
    act = np.zeros(600)
    assert estimate_offset([{"t": 10, "text": "la"}], act, 0.1, 60, 59) == 0.0


def test_carried_chord_not_repeated():
    segs = [(AM, 0, 20, 16)]
    lyrics = {"lines": [{"t": 1.0, "text": "one"}, {"t": 4.0, "text": "two"}]}
    text = build_chordpro(title="T", artist="", analysis=ANALYSIS, segments=segs, lyrics=lyrics, duration=20)
    assert "[Am]one" in text and "\ntwo" in text


def test_plain_lines_drop_section_headers():
    from app.pipeline.lyrics import plain_lines
    assert [x["text"] for x in plain_lines("[Verse 1]\nhello\n(x2)\n[Chorus]\nworld [yeah]")] == ["hello", "world (yeah)"]


def test_lyrics_failure_does_not_fail(tmp_path, monkeypatch):
    from app.pipeline import lyrics
    monkeypatch.setattr(lyrics, "search_lrclib", lambda *a: (_ for _ in ()).throw(ValueError("html page")))
    (tmp_path / "cache").mkdir()
    out = lyrics.fetch_lyrics(tmp_path, tmp_path / "a.wav", {"title": "A - B", "duration": 10})
    assert out["source"] == "none" and "error" in out


def test_replace_chord():
    import pytest
    from app.pipeline.chart import replace_chord
    text = "{title: T}\n{c: Verse}\n[Am]Is it so [C]perfect\n[F]  [G]\n"
    assert replace_chord(text, 1, "Em") == "{title: T}\n{c: Verse}\n[Am]Is it so [Em]perfect\n[F]  [G]\n"
    assert replace_chord(text, 3, None) == "{title: T}\n{c: Verse}\n[Am]Is it so [C]perfect\n[F]  \n"
    with pytest.raises(IndexError):
        replace_chord(text, 9, "C")


def test_replace_chord_skips_empty_brackets_and_checks_expected():
    import pytest
    from app.pipeline.chart import parse_chordpro, replace_chord
    text = "[ ]la [Am]la [C]la\n"
    chords = [c for line in parse_chordpro(text)["sections"][0]["lines"] for c, _ in line if c]
    assert chords == ["Am", "C"]
    assert replace_chord(text, 1, "G", expected="C") == "[ ]la [Am]la [G]la\n"
    with pytest.raises(ValueError):
        replace_chord(text, 1, "G", expected="Am")


BARS = {**ANALYSIS, "meter": 4, "downbeats": [float(t) for t in range(0, 40, 2)]}


def test_instrumental_uses_bars_and_sung_lines_are_clean_chordpro():
    from app.pipeline.chart import line_kind
    segs = [(AM, 0, 4, 8), (C, 4, 5, 2), (G, 5, 6, 2), (F, 6, 10, 8), (C, 10, 14, 8)]
    lyrics = {"offset": 0.0, "lines": [{"t": 10.0, "text": "First sung line"}]}
    text = build_chordpro(title="T", artist="", analysis=BARS, segments=segs, lyrics=lyrics, duration=14)
    assert "| [Am] | % | [C] [G] | [F] |\n| % |" in text
    assert "{time: 4/4}" in text
    parsed = parse_chordpro(text)
    intro = parsed["sections"][0]
    assert intro["name"] == "Intro" and [line_kind(l) for l in intro["lines"]] == ["bars", "bars"]
    # Sung lines in v2 have NO bar slashes or beat dots
    assert line_kind(parsed["sections"][1]["lines"][0]) == ""
    assert "|" not in text.split("{c: Verse 1}", 1)[1]


def test_no_lyrics_chart_is_bars():
    segs = [(AM, 0, 4, 8), (F, 4, 8, 8)]
    text = build_chordpro(title="T", artist="", analysis=BARS, segments=segs, lyrics={"lines": []}, duration=8)
    assert "| [Am] | % | [F] | % |" in text


def test_line_kind():
    from app.pipeline.chart import line_kind
    assert line_kind([(None, "| "), ("Am", " | % |")]) == "bars"
    assert line_kind([("Am", " "), ("F", "")]) == "chords-only"
    assert line_kind([("Am", "Hello | world")]) == "lyric-bars"
    assert line_kind([("Am", "Hello world")]) == ""


def test_bar_cells():
    from app.pipeline.chart import bar_cells
    line = parse_chordpro("{c: Intro}\n| [Am] | % | [C] [G] | [F] |\n")["sections"][0]["lines"][0]
    assert bar_cells(line) == [[("chord", "Am")], [("mark", "%")], [("chord", "C"), ("chord", "G")], [("chord", "F")]]


def test_bars_continue_where_the_beat_grid_stops_short():
    analysis = {**ANALYSIS, "meter": 4, "downbeats": [4.0, 6.0, 8.0, 10.0]}
    segs = [(AM, 0, 4, 8), (C, 4, 10, 12), (G, 10, 14, 8), (F, 14, 20, 12)]
    text = build_chordpro(title="T", artist="", analysis=analysis, segments=segs, lyrics={"lines": []}, duration=20)
    rows = [l for l in text.splitlines() if l.startswith("|")]
    assert rows == ["| [Am] | % | [C] | % |", "| % | [G] | % | [F] |", "| % | % |"]


def test_repeat_sign_only_after_a_single_chord_bar():
    segs = [(C, 0, 2, 4), (C, 2, 3, 2), (G, 3, 6, 6), (F, 6, 8, 4)]
    text = build_chordpro(title="T", artist="", analysis=BARS, segments=segs, lyrics={"lines": []}, duration=8)
    assert "| [C] | [C] [G] | [G] | [F] |" in text


def test_silent_bar_inside_is_no_chord():
    segs = [(C, 0, 2, 4), ("N", 2, 4, 4), (G, 4, 6, 4)]
    text = build_chordpro(title="T", artist="", analysis=BARS, segments=segs, lyrics={"lines": []}, duration=6)
    assert "| [C] | N.C. | [G] |" in text


def test_meter_of():
    from app.pipeline.chart import meter_of
    assert meter_of("4/4") == (4, 4, 4) and meter_of("3/4") == (3, 4, 3) and meter_of(" 2/4 ") == (2, 4, 2)
    assert meter_of("6/8") == (6, 8, 2) and meter_of("12/8") == (12, 8, 4) and meter_of("9/8") == (9, 8, 3)
    assert meter_of(None) == (4, 4, 4) and meter_of("waltz") == (4, 4, 4) and meter_of("0/4") == (4, 4, 4)


def test_replace_chord_counts_the_marks_of_bar_rows():
    from app.pipeline.chart import replace_chord
    text = "{c: Verse}\n{time: 3/4}\nBy now | [Em7]should've | [G] . [D]gotta | % |\n| N.C. | [A7sus4] |\n"
    assert replace_chord(text, 2, "Dsus4", expected="D").splitlines()[2] == "By now | [Em7]should've | [G] . [Dsus4]gotta | % |"
    assert replace_chord(text, 3, None, expected="A7sus4").splitlines()[3] == "| N.C. |  |"


def test_lines_timed_after_the_end_of_the_recording_are_left_out():
    analysis = {"capo": 0, "key": {"name": "C"}, "tempo": 120.0, "meter": 4, "downbeats": [0.0, 2.0, 4.0, 6.0]}
    lines = [{"t": 0.5, "text": "sung here"}, {"t": 30.0, "text": "never in this recording"}]
    text = build_chordpro(title="T", artist="", analysis=analysis, segments=[((0, "maj"), 0.0, 8.0, 16)],
                          lyrics={"lines": lines}, duration=8.0)
    assert "sung" in text and "here" in text and "never" not in text


def test_no_bar_is_added_before_a_first_downbeat_that_is_almost_at_the_start():
    from app.pipeline.chart import _bar_edges
    assert _bar_edges([0.16, 2.16, 4.16, 6.16], 0.0, 8.0)[0] == 0.16
    assert _bar_edges([1.5, 3.5, 5.5], 0.0, 7.5)[0] == -0.5


def test_the_part_that_comes_back_most_is_the_chorus_a_repeated_verse_stays_a_verse():
    verse = ["Today is gonna be the day", "By now you should have somehow"]
    chorus = ["Because maybe", "You are gonna be the one that saves me"]
    other = ["Backbeat the word is on the street", "I am sure you have heard it all before"]
    texts = verse + other + chorus + verse + chorus + chorus
    lines = [{"t": 2.0 + 4.0 * i, "text": text} for i, text in enumerate(texts)]
    analysis = {"capo": 0, "key": {"name": "C"}, "tempo": 120.0}
    text = build_chordpro(title="T", artist="", analysis=analysis, segments=[((0, "maj"), 0.0, 50.0, 100)],
                          lyrics={"lines": lines}, duration=50.0)
    names = [ln[4:-1] for ln in text.splitlines() if ln.startswith("{c: ")]
    assert names == ["Verse 1", "Verse 2", "Chorus", "Verse 3", "Chorus", "Chorus"]


def test_bar_character_in_lyrics_is_sanitized():
    from app.pipeline.chart import line_kind
    text = build_chordpro(
        title="T", artist="", analysis={"capo": 0, "key": {"name": "C"}, "tempo": 90.0},
        segments=[((0, "maj"), 0.0, 8.0, 16)],
        lyrics={"lines": [{"t": None, "text": "one | two"}]},
        duration=8.0,
    )
    lines = [line for section in parse_chordpro(text)["sections"] for line in section["lines"]]
    assert all(line_kind(line) in ("", "chords-only") for line in lines)


def test_later_time_and_tempo_do_not_overwrite_the_header():
    p = parse_chordpro("{title: T}\n{tempo: 50}\n{time: 6/8}\n{c: A}\n| [C] |\n{c: B}\n{tempo: 75}\n{time: 4/4}\n| [G] |\n")
    assert p["meta"] == {"title": "T", "tempo": "50", "time": "6/8"}
    assert p["sections"][0]["changes"] == {}
    assert p["sections"][1]["changes"] == {0: {"time": "4/4", "tempo": "75", "label": "4/4 · ♩ = 75"}}
