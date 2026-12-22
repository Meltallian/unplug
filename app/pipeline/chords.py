"""Stages 3-4 (v3): stem-fused chord detection for metal/rock-to-acoustic transcription.

Beat tracking runs on the full mix (drums sharpen beat/downbeat activations). Chord probabilities
(BTC), CQT harmonic chroma, and dedicated bass-root pitch-class profiles run on the separated
harmonic and bass stems when available. Decoding anchors chords onto the bass root and key
diatonicism, collapses distorted power-chord overtone twins, and normalizes every meter section.
"""

import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import librosa
import numpy as np

from app.music import ALL_CHORDS, chord_name, choose_capo, diatonic, estimate_key, key_name, key_of_song, plain, triad_pcs
from app.pipeline import btc, rhythm

FEATURES_VERSION = "f6-stem"
RMS_HOP = 512


@dataclass(frozen=True)
class Params:
    change_bar: float = 0.22        # HMM: chance the chord changes on the "1" of a bar
    change_half: float = 0.025      # ... in the middle of a 4/4 or 6/8 bar
    change_off: float = 0.0005      # ... on any other beat
    out_of_key_prior: float = 0.12  # stronger diatonic anchor against distorted overtone hallucinations
    sharpness: float = 3.0          # exponent on the chord model's probabilities (per beat)
    silence_ratio: float = 0.08     # beats quieter than this × median RMS become N.C.
    quality_share: float = 0.5      # write G7, Am7, Dsus4 ... when the model gives that reading >= share
    bass_weight: float = 0.65       # isolated bass-stem root probability exponent
    chroma_weight: float = 0.25     # harmonic-stem CQT chroma triad agreement exponent


PARAMS = Params()
VERSION = "v3-stem-1"

_FAMILY = {"maj": ("maj", "maj6", "maj7", "7", "aug", "sus2", "sus4"),
           "min": ("min", "min6", "min7", "minmaj7", "dim", "dim7", "hdim7", "sus2", "sus4")}
_WRITTEN = ("7", "maj7", "min7", "sus4", "sus2", "dim", "dim7", "hdim7", "aug")
_MINOR_EXT = {"min", "min6", "min7", "minmaj7", "dim", "dim7", "hdim7"}
_MAJOR_EXT = {"maj", "maj6", "maj7", "7", "aug"}


def _family_matrix() -> np.ndarray:
    m = np.zeros((len(ALL_CHORDS), btc.N_CHORDS))
    for i, (root, quality) in enumerate(ALL_CHORDS):
        for q in _FAMILY[quality]:
            m[i, btc.chord_index(root, q)] = 1.0
    return m


def _triad_matrix() -> np.ndarray:
    """(24 × 12) unit-normalized triad templates emphasizing the root."""
    t = np.zeros((len(ALL_CHORDS), 12), dtype=np.float32)
    for i, chord in enumerate(ALL_CHORDS):
        root, third, fifth = triad_pcs(chord)
        t[i, root] = 1.0
        t[i, third] = 0.85
        t[i, fifth] = 0.85
    norms = np.linalg.norm(t, axis=1, keepdims=True)
    return t / np.maximum(norms, 1e-8)


def plain_probabilities(probs: np.ndarray) -> np.ndarray:
    return np.hstack([probs @ _family_matrix().T, probs[:, btc.N_INDEX:btc.N_INDEX + 1]])


def _bass_profile(y: np.ndarray, sr: int, tuning: float, hop_length: int = RMS_HOP) -> np.ndarray:
    """(frames × 12) normalized pitch-class profile over bass octaves C1–B3."""
    cqt = np.abs(
        librosa.cqt(
            y=y,
            sr=sr,
            hop_length=hop_length,
            fmin=librosa.note_to_hz("C1"),
            n_bins=36,
            bins_per_octave=12,
            tuning=tuning,
        )
    )
    folded = cqt.reshape(3, 12, -1).sum(axis=0).T.astype(np.float32)
    denom = folded.sum(axis=1, keepdims=True)
    return folded / np.maximum(denom, 1e-8)


def _chroma_profile(y: np.ndarray, sr: int, tuning: float, hop_length: int = RMS_HOP) -> np.ndarray:
    """(frames × 12) normalized harmonic CQT chroma profile."""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length, tuning=tuning).T.astype(np.float32)
    denom = chroma.sum(axis=1, keepdims=True)
    return chroma / np.maximum(denom, 1e-8)


def features(
    wav: Path,
    *,
    harmonic_wav: Path | None = None,
    bass_wav: Path | None = None,
) -> dict:
    """Chord probabilities, beats, loudness, bass-root & chroma profiles. Cached next to wav."""
    use_harm = harmonic_wav is not None and harmonic_wav.is_file()
    use_bass = bass_wav is not None and bass_wav.is_file()
    want_stems = bool(use_harm or use_bass)
    cache = wav.parent / f"features-{FEATURES_VERSION}.npz"
    required = {"probs", "rms", "beat_act", "down_act", "bass", "chroma", "tuning", "duration", "used_stems"}
    if cache.exists():
        try:
            with np.load(cache) as z:
                feats = {k: z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k] for k in z.files}
            if required <= feats.keys():
                if bool(feats["used_stems"]) or not want_stems:
                    return feats
        except Exception:
            pass

    y_mix, sr_mix = librosa.load(wav, sr=None, mono=True)
    beat_act, down_act = rhythm.cached_activations(wav, y_mix, sr_mix)

    if use_harm:
        y_h, sr_h = librosa.load(harmonic_wav, sr=None, mono=True)
    else:
        y_h, sr_h = y_mix, sr_mix

    if use_bass:
        y_b, sr_b = librosa.load(bass_wav, sr=None, mono=True)
    else:
        y_b, sr_b = y_h, sr_h

    tuning = float(librosa.estimate_tuning(y=y_h, sr=sr_h))
    feats = {
        "probs": btc.chord_probabilities(y_h, sr_h),
        "rms": librosa.feature.rms(y=y_mix, hop_length=RMS_HOP)[0],
        "rms_step": np.array(RMS_HOP / sr_mix),
        "beat_act": beat_act,
        "down_act": down_act,
        "bass": _bass_profile(y_b, sr_b, tuning, RMS_HOP),
        "bass_step": np.array(RMS_HOP / sr_b),
        "chroma": _chroma_profile(y_h, sr_h, tuning, RMS_HOP),
        "chroma_step": np.array(RMS_HOP / sr_h),
        "tuning": np.array(tuning),
        "duration": np.array(len(y_mix) / sr_mix),
        "used_stems": np.array(want_stems),
    }
    tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(
            tmp,
            **{
                k: v.astype(np.float16) if k in ("probs", "beat_act", "down_act", "bass", "chroma") else v
                for k, v in feats.items()
            },
        )
        tmp.replace(cache)
    finally:
        tmp.unlink(missing_ok=True)
    return feats


def span_means(frames: np.ndarray, step: float, bounds: np.ndarray) -> np.ndarray:
    total = np.concatenate([np.zeros((1,) + frames.shape[1:]), np.cumsum(frames, axis=0, dtype=float)])
    x = np.clip(np.asarray(bounds, dtype=float) / step, 0, len(frames))
    i = np.minimum(x.astype(int), len(frames) - 1)
    frac = (x - i).reshape((-1,) + (1,) * (frames.ndim - 1))
    at = total[i] + frac * frames[i]
    width = np.maximum(np.diff(x), 1e-9).reshape((-1,) + (1,) * (frames.ndim - 1))
    return (at[1:] - at[:-1]) / width


def _change_prob(pos: np.ndarray, size, p: Params) -> np.ndarray:
    size = np.broadcast_to(np.asarray(size), pos.shape)
    c = np.full(len(pos), p.change_off)
    c[pos <= 0] = p.change_bar
    c[(size % 2 == 0) & (pos == size // 2)] = p.change_half
    return c


def _viterbi(log_lik: np.ndarray, change: np.ndarray) -> np.ndarray:
    k, n = log_lik.shape
    stay, move = np.log1p(-change), np.log(change / (k - 1))
    score = log_lik[:, 0].copy()
    back = np.zeros((n, k), dtype=int)
    for t in range(1, n):
        best = int(np.argmax(score))
        jump = score[best] + move[t]
        cont = score + stay[t]
        take_jump = jump > cont
        back[t] = np.where(take_jump, best, np.arange(k))
        score = np.where(take_jump, jump, cont) + log_lik[:, t]
    path = np.zeros(n, dtype=int)
    path[-1] = int(np.argmax(score))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def _written_quality(chord: tuple, probs: np.ndarray, p: Params) -> str:
    root, quality = chord
    family = {q: float(probs[btc.chord_index(root, q)]) for q in _FAMILY[quality]}
    best = max(family, key=family.get)
    if best in _WRITTEN and family[best] >= p.quality_share * (sum(family.values()) + 1e-12):
        return best
    return quality


_SAME_SHAPE = (("min", "min7"), ("maj", "maj7"))
SAME_SHAPE_SHARE = 0.7


def one_spelling(segments: list[dict]) -> None:
    for pair in _SAME_SHAPE:
        seconds: dict[int, dict[str, float]] = {}
        for s in segments:
            if s["chord"] != "N" and s["chord"][1] in pair:
                by_quality = seconds.setdefault(s["chord"][0], dict.fromkeys(pair, 0.0))
                by_quality[s["chord"][1]] += s["end"] - s["start"]
        for s in segments:
            if s["chord"] != "N" and s["chord"][1] in pair:
                by_quality = seconds[s["chord"][0]]
                rich = by_quality[pair[1]] >= SAME_SHAPE_SHARE * sum(by_quality.values())
                s["chord"] = (s["chord"][0], pair[1] if rich else pair[0])


def merge_short(segments: list[dict], min_beats: np.ndarray) -> list[dict]:
    out: list[dict] = []
    for s in segments:
        s = dict(s)
        if out and s["chord"] != "N" and s["beats"] < min_beats[s["first"]] and out[-1]["chord"] != "N":
            s["chord"] = out[-1]["chord"]
        if out and out[-1]["chord"] == s["chord"]:
            out[-1]["end"], out[-1]["beats"] = s["end"], out[-1]["beats"] + s["beats"]
        else:
            out.append(s)
    return out


def smooth_blips(segments: list[dict], max_beats: int = 2, max_seconds: float = 1.2) -> list[dict]:
    if len(segments) < 3:
        return segments
    items = [dict(s) for s in segments]
    for i in range(1, len(items) - 1):
        prev_c, cur_c, next_c = items[i - 1]["chord"], items[i]["chord"], items[i + 1]["chord"]
        dur = items[i]["end"] - items[i]["start"]
        if cur_c != "N" and prev_c != "N" and prev_c == next_c and cur_c != prev_c:
            if items[i]["beats"] < max_beats and dur < max_seconds:
                items[i]["chord"] = prev_c
    out: list[dict] = []
    for s in items:
        if out and out[-1]["chord"] == s["chord"]:
            out[-1]["end"], out[-1]["beats"] = s["end"], out[-1]["beats"] + s["beats"]
        else:
            out.append(s)
    return out


def resolve_power_chord_duals(segments: list[dict], key: tuple[int, str], max_foreign_share: float = 0.65) -> list[dict]:
    """Collapse distorted power-chord major/minor overtone twins to the diatonic quality.

    In minor keys, `diatonic(key)` already contains both the minor v and the borrowed major V,
    so legitimate harmonic-minor V chords are preserved untouched.
    """
    scale = diatonic(key)
    dur_by_root: dict[int, dict[str, float]] = {}
    for s in segments:
        if s["chord"] == "N":
            continue
        r, _ = s["chord"]
        p_fam = plain(s["chord"])[1]
        bucket = dur_by_root.setdefault(r, {"maj": 0.0, "min": 0.0})
        bucket[p_fam] += max(0.0, s["end"] - s["start"])

    remap: dict[tuple[int, str], str] = {}
    for r, counts in dur_by_root.items():
        total = counts["maj"] + counts["min"]
        if total <= 0 or counts["maj"] <= 0 or counts["min"] <= 0:
            continue
        maj_ok = (r, "maj") in scale
        min_ok = (r, "min") in scale
        if maj_ok == min_ok:
            continue  # either both diatonic (e.g. V/v in minor) or neither
        foreign = "min" if maj_ok else "maj"
        target = "maj" if maj_ok else "min"
        if counts[foreign] / total < max_foreign_share:
            remap[(r, foreign)] = target

    if not remap:
        return segments

    items = [dict(s) for s in segments]
    for s in items:
        if s["chord"] == "N":
            continue
        r, q = s["chord"]
        fam = plain(s["chord"])[1]
        if (r, fam) in remap:
            target_fam = remap[(r, fam)]
            if q in _MINOR_EXT or q in _MAJOR_EXT:
                s["chord"] = (r, target_fam)
            else:
                s["chord"] = (r, q)

    out: list[dict] = []
    for s in items:
        if out and out[-1]["chord"] == s["chord"]:
            out[-1]["end"] = s["end"]
            out[-1]["beats"] += s["beats"]
        else:
            out.append(s)
    return out


def decode_beats(
    probs: np.ndarray,
    rms: np.ndarray,
    times: np.ndarray,
    pos: np.ndarray,
    size,
    p: Params = PARAMS,
    min_beats: np.ndarray | None = None,
    *,
    bass: np.ndarray | None = None,
    chroma: np.ndarray | None = None,
) -> tuple[list[dict], tuple]:
    """Chords from per-beat BTC probabilities, optional bass-root & harmonic chroma profiles."""
    family = probs @ _family_matrix().T                                        # beats × 24
    weights = rms / (rms.sum() or 1.0)
    profile = np.zeros(12)
    for i, chord in enumerate(ALL_CHORDS):
        for k, pc in enumerate(triad_pcs(chord)):
            profile[pc] += float(family[:, i] @ weights) * (1.5 if k == 0 else 1.0)
    key = estimate_key(profile)

    prior = np.array([1.0 if c in diatonic(key) else p.out_of_key_prior for c in ALL_CHORDS])
    lik = (family.T + 1e-6) ** p.sharpness * prior[:, None]                    # 24 × beats
    silent = rms < p.silence_ratio * np.median(rms)

    if bass is not None and p.bass_weight > 0 and bass.shape == (len(rms), 12):
        roots = np.array([r for r, _ in ALL_CHORDS])
        bass_factor = (np.clip(bass[:, roots], 0.0, 1.0).T + 0.08) ** p.bass_weight
        active_bass = (bass.sum(axis=1) > 1e-4) & (~silent)
        lik[:, active_bass] *= bass_factor[:, active_bass]

    if chroma is not None and p.chroma_weight > 0 and chroma.shape == (len(rms), 12):
        c_norms = np.linalg.norm(chroma, axis=1, keepdims=True)
        c_unit = chroma / np.maximum(c_norms, 1e-8)
        sim = np.clip(c_unit @ _triad_matrix().T, 0.0, 1.0).T                  # 24 × beats
        chroma_factor = (sim + 0.05) ** p.chroma_weight
        lik *= chroma_factor

    none = (probs[:, btc.N_INDEX] + 1e-6) ** p.sharpness
    lik = np.vstack([lik, np.where(silent, lik.max(axis=0) * 10, none)])
    path = _viterbi(np.log(lik / lik.sum(axis=0, keepdims=True)), _change_prob(pos, size, p))

    segments: list[dict] = []
    for i, state in enumerate(path):
        if segments and segments[-1]["state"] == state:
            segments[-1]["end"] = float(times[i + 1])
            segments[-1]["beats"] += 1
            segments[-1]["last"] = i
        else:
            segments.append({
                "state": int(state), "start": float(times[i]), "end": float(times[i + 1]),
                "beats": 1, "on_bar": bool(pos[i] <= 0), "first": i, "last": i,
            })
    for s in segments:
        state, first, last = s.pop("state"), s["first"], s.pop("last")
        if state == len(ALL_CHORDS):
            s["chord"] = "N"
        else:
            root, quality = ALL_CHORDS[state]
            span = probs[first:last + 1]
            s["chord"] = (root, _written_quality((root, quality), span.T @ weights[first:last + 1], p))
    one_spelling(segments)
    segments = merge_short(segments, np.ones(len(pos)) if min_beats is None else min_beats)
    segments = smooth_blips(segments)
    for s in segments:
        s.pop("first", None)
    return segments, key


def novelty(probs: np.ndarray, sharpness: float = PARAMS.sharpness) -> np.ndarray:
    family = (probs @ _family_matrix().T + 1e-9) ** sharpness
    family /= family.sum(axis=1, keepdims=True)
    same = np.sum(np.sqrt(family[1:] * family[:-1]), axis=1)
    return np.concatenate([[0.0], 1.0 - same])


def decode(feats: dict, p: Params = PARAMS) -> dict:
    duration = float(feats["duration"])
    beats, downbeats = rhythm.pick(feats["beat_act"], feats["down_act"])
    beats = rhythm.regular_beats(beats[(beats > 0.05) & (beats < duration - 0.05)], duration)
    times = np.concatenate([[0.0], beats, [duration]])
    probs = span_means(feats["probs"], btc.FRAME_S, times)
    rms = span_means(feats["rms"], float(feats["rms_step"]), times)
    bass = span_means(feats["bass"], float(feats.get("bass_step", feats["rms_step"])), times) if "bass" in feats else None
    chroma = span_means(feats["chroma"], float(feats.get("chroma_step", feats["rms_step"])), times) if "chroma" in feats else None

    quiet = (probs[:, btc.N_INDEX] > 0.5) | (rms < p.silence_ratio * np.median(rms))
    grid = rhythm.bar_grid(beats, downbeats, novelty(probs, p.sharpness)[1:], quiet[1:])
    pos = np.concatenate([[-1], grid.pos])
    size = np.concatenate([grid.size[:1], grid.size]) if len(beats) else np.array([4])
    unit = np.concatenate([grid.unit[:1], grid.unit]) if len(beats) else np.array([1])
    segments, key = decode_beats(probs, rms, times, pos, size, p, unit, bass=bass, chroma=chroma)

    weighted = [(s["chord"], s["end"] - s["start"]) for s in segments if s["chord"] != "N"]
    if weighted:
        key = key_of_song(weighted)
    segments = resolve_power_chord_duals(segments, key)
    weighted = [(s["chord"], s["end"] - s["start"]) for s in segments if s["chord"] != "N"]
    if weighted:
        key = key_of_song(weighted)

    raw_meters = grid.sections()
    raw_tempo = float(raw_meters[0]["tempo"])
    meters = rhythm.normalize_meters(raw_meters, segments, grid.downbeats)

    return {
        "version": VERSION,
        "params": asdict(p),
        "used_stems": bool(feats.get("used_stems", False)),
        "tuning_semitones": round(float(feats["tuning"]), 3),
        "raw_tempo": round(raw_tempo, 2),
        "tempo": meters[0]["tempo"],
        "meter": meters[0]["meter"],
        "meters": meters,
        "downbeats": [round(float(t), 3) for t in grid.downbeats],
        "key": {"tonic": key[0], "mode": key[1], "name": key_name(key)},
        "capo": choose_capo(weighted),
        "segments": [
            {**s, "name": chord_name(s["chord"]), "chord": None if s["chord"] == "N" else list(s["chord"])}
            for s in segments
        ],
    }


def analyze(
    wav: Path,
    out: Path,
    params: Params | None = None,
    *,
    harmonic_wav: Path | None = None,
    bass_wav: Path | None = None,
) -> dict:
    """Chords for a song (auto-discovers cached stems next to wav when not explicitly passed)."""
    if harmonic_wav is None:
        candidate = wav.parent / "stems" / "harmonic.wav"
        if candidate.is_file():
            harmonic_wav = candidate
    if bass_wav is None:
        candidate = wav.parent / "stems" / "bass.wav"
        if candidate.is_file():
            bass_wav = candidate

    if params is None and out.exists():
        try:
            cached = json.loads(out.read_text())
            if cached.get("version") == VERSION and cached.get("params") == asdict(PARAMS):
                want_stems = bool(harmonic_wav or bass_wav)
                if cached.get("used_stems", False) or not want_stems:
                    return cached
        except (json.JSONDecodeError, OSError):
            pass

    result = decode(features(wav, harmonic_wav=harmonic_wav, bass_wav=bass_wav), params or PARAMS)
    if params is None:
        out.parent.mkdir(exist_ok=True)
        tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(result, indent=1))
        tmp.replace(out)
    return result


def with_overrides(overrides: dict[str, float]) -> Params:
    return replace(PARAMS, **overrides)


def load_segments(result: dict) -> list[tuple]:
    return [("N" if s["chord"] is None else tuple(s["chord"]), s["start"], s["end"], s["beats"])
            for s in result["segments"]]
