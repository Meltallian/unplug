import numpy as np

from app.pipeline import btc, chords, rhythm


def test_bass_root_fusion_disambiguates_relative_major_minor():
    # Create 8 beats where BTC is nearly tied between C (0, maj) and Am (9, min)
    n = 8
    probs = np.full((n, btc.N_CHORDS), 1e-4, dtype=np.float32)
    c_idx = btc.chord_index(0, "maj")
    am_idx = btc.chord_index(9, "min")
    probs[:, c_idx] = 0.44
    probs[:, am_idx] = 0.46
    rms = np.ones(n, dtype=np.float32)
    times = np.arange(n + 1, dtype=np.float32)
    pos = np.arange(n) % 4

    # Strong C bass root should flip every beat to C major
    bass_c = np.full((n, 12), 0.01, dtype=np.float32)
    bass_c[:, 0] = 0.90
    segs_c, _ = chords.decode_beats(probs, rms, times, pos, 4, bass=bass_c)
    assert [s["chord"] for s in segs_c] == [(0, "maj")]

    # Strong A bass root should pick A minor
    bass_a = np.full((n, 12), 0.01, dtype=np.float32)
    bass_a[:, 9] = 0.90
    segs_a, _ = chords.decode_beats(probs, rms, times, pos, 4, bass=bass_a)
    assert [s["chord"] for s in segs_a] == [(9, "min")]


def test_resolve_power_chord_duals_kills_overtone_twin_but_keeps_minor_V():
    # Key = F#m: F#m (6, min) is diatonic, F# (6, maj) is NOT -> collapse F# -> F#m
    segs_fsharp = [
        {"chord": (6, "min"), "start": 0.0, "end": 8.0, "beats": 16},
        {"chord": (6, "maj"), "start": 8.0, "end": 10.0, "beats": 4},
        {"chord": (2, "maj"), "start": 10.0, "end": 14.0, "beats": 8},
    ]
    out = chords.resolve_power_chord_duals(segs_fsharp, key=(6, "minor"))
    assert [(s["chord"], s["start"], s["end"]) for s in out] == [
        ((6, "min"), 0.0, 10.0),
        ((2, "maj"), 10.0, 14.0),
    ]

    # Key = Am: BOTH E major (V) and Em (v) are in diatonic((9, "minor")) -> both preserved!
    segs_am = [
        {"chord": (9, "min"), "start": 0.0, "end": 4.0, "beats": 8},
        {"chord": (4, "min"), "start": 4.0, "end": 8.0, "beats": 8},
        {"chord": (4, "maj"), "start": 8.0, "end": 10.0, "beats": 4},
    ]
    out_am = chords.resolve_power_chord_duals(segs_am, key=(9, "minor"))
    assert [s["chord"] for s in out_am] == [(9, "min"), (4, "min"), (4, "maj")]


def test_normalize_meters_fixes_half_time_verse_and_keeps_6_8_chorus():
    raw_meters = [
        {"start": 0.0, "meter": 6, "tempo": 46.91},
        {"start": 8.0, "meter": 4, "tempo": 69.96},
    ]
    downbeats = np.array([0.0, 4.0, 8.0, 10.0, 12.0, 14.0])
    # Chorus bars [0..8] have 1 chord/bar; Verse bars [8..16] have 2 chords/bar -> double 70 -> 140
    segs = [
        {"chord": (5, "min"), "start": 0.0, "end": 4.0},
        {"chord": (3, "maj"), "start": 4.0, "end": 8.0},
        {"chord": (1, "maj"), "start": 8.0, "end": 9.0},
        {"chord": (8, "maj"), "start": 9.0, "end": 10.0},
        {"chord": (3, "maj"), "start": 10.0, "end": 11.0},
        {"chord": (10, "min"), "start": 11.0, "end": 12.0},
        {"chord": (1, "maj"), "start": 12.0, "end": 13.0},
        {"chord": (8, "maj"), "start": 13.0, "end": 14.0},
    ]
    out = rhythm.normalize_meters(raw_meters, segs, downbeats)
    assert out[0]["meter"] == 6 and out[0]["tempo"] == 46.91
    assert out[1]["meter"] == 4 and out[1]["tempo"] == 139.92
