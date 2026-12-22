"""Stage 2 (v3): 4-stem source separation using torchaudio's built-in Hybrid Demucs.

Splits the full mix into drums, bass, other, and vocals using overlapping chunks to keep peak
RAM low on CPU-only VMs. Writes cached mono stems into cache/stems/:
  harmonic.wav  (bass + other, 22050 Hz) -> clean chord recognition without vocals/drums
  bass.wav      (bass only,    22050 Hz) -> dedicated bass-root tracker for power chords & inversions
  vocals.wav    (vocals only,  16000 Hz) -> crisp Whisper word-to-lyric alignment
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

STEMS_VERSION = "hdemucs-1"
SAMPLE_RATE = 44100
HARMONIC_SR = 22050
VOCALS_SR = 16000
CHUNK_S = 10.0
OVERLAP_S = 1.0
SOURCES = ("drums", "bass", "other", "vocals")
CHECKPOINT = os.environ.get("HDEMUCS_CHECKPOINT", "")


@lru_cache(maxsize=1)
def _load_model():
    import torch
    import torchaudio.pipelines as P

    torch.set_num_threads(max(1, os.cpu_count() or 2))
    bundle = P.HDEMUCS_HIGH_MUSDB_PLUS
    if CHECKPOINT and Path(CHECKPOINT).is_file():
        model = bundle._model_factory_func()
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    else:
        model = bundle.get_model()
    model.eval()
    return model


def _decode_stereo(audio_file: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any audio container to float32 stereo (2, N) via ffmpeg."""
    proc = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-loglevel", "error",
            "-i", str(audio_file),
            "-ac", "2", "-ar", str(sr),
            "-f", "f32le", "pipe:1",
        ],
        shell=False,
        capture_output=True,
        check=True,
    )
    data = np.frombuffer(proc.stdout, dtype=np.float32)
    if data.size < 2:
        raise ValueError("Decoded stereo audio is empty")
    n_samples = data.size // 2
    return data[: n_samples * 2].reshape(n_samples, 2).T.copy()


def _crossfade_window(chunk_len: int, fade_len: int) -> np.ndarray:
    """Triangular fade-in / flat middle / fade-out weights for overlap-add."""
    w = np.ones(chunk_len, dtype=np.float32)
    if fade_len > 0:
        ramp = np.linspace(0.0, 1.0, fade_len + 2, dtype=np.float32)[1:-1]
        w[:fade_len] = ramp
        w[-fade_len:] = ramp[::-1]
    return w


def separate_chunks(
    stereo: np.ndarray,
    model,
    sr: int = SAMPLE_RATE,
    chunk_s: float = CHUNK_S,
    overlap_s: float = OVERLAP_S,
) -> dict[str, np.ndarray]:
    """Run a Demucs-compatible model over overlapping chunks and return stem arrays.

    `stereo`: float32 array shaped (2, N).
    Returns dict mapping each source name in `model.sources` to a (2, N) float32 array.
    """
    import torch

    if stereo.ndim != 2 or stereo.shape[0] != 2:
        raise ValueError(f"Expected stereo shape (2, N), got {stereo.shape}")
    total = stereo.shape[1]
    if total == 0:
        raise ValueError("Cannot separate empty audio")

    sources = tuple(getattr(model, "sources", SOURCES))
    ref = stereo.mean(axis=0)
    mu = float(ref.mean())
    sigma = float(ref.std())
    if sigma < 1e-8:
        zeros = np.zeros((2, total), dtype=np.float32)
        return {name: zeros.copy() for name in sources}

    norm = ((stereo - mu) / sigma).astype(np.float32, copy=False)
    chunk_len = max(1, int(round(chunk_s * sr)))
    overlap = max(0, min(int(round(overlap_s * sr)), chunk_len // 2))
    stride = max(1, chunk_len - overlap)

    if total <= chunk_len:
        with torch.no_grad():
            inp = torch.from_numpy(norm).unsqueeze(0)
            est = model(inp)[0].cpu().numpy().astype(np.float32)
        return {name: est[i] * sigma + mu for i, name in enumerate(sources)}

    acc = {name: np.zeros((2, total), dtype=np.float32) for name in sources}
    weight_sum = np.zeros(total, dtype=np.float32)
    base_win = _crossfade_window(chunk_len, overlap)

    starts = list(range(0, max(1, total - chunk_len), stride))
    last_start = total - chunk_len
    if not starts or starts[-1] != last_start:
        starts.append(last_start)

    for idx, start in enumerate(starts):
        end = start + chunk_len
        seg = norm[:, start:end]
        win = base_win.copy()
        if idx == 0 and overlap > 0:
            win[:overlap] = 1.0
        if idx == len(starts) - 1 and overlap > 0:
            win[-overlap:] = 1.0
        with torch.no_grad():
            inp = torch.from_numpy(seg).unsqueeze(0)
            est = model(inp)[0].cpu().numpy().astype(np.float32)
        for s_idx, name in enumerate(sources):
            acc[name][:, start:end] += est[s_idx] * win[None, :]
        weight_sum[start:end] += win

    denom = np.maximum(weight_sum, 1e-8)[None, :]
    return {name: (arr / denom) * sigma + mu for name, arr in acc.items()}


def _write_mono_wav(samples: np.ndarray, orig_sr: int, target_sr: int, dest: Path) -> None:
    import librosa
    import soundfile as sf

    mono = samples.mean(axis=0).astype(np.float32) if samples.ndim == 2 else samples.astype(np.float32)
    if orig_sr != target_sr:
        mono = librosa.resample(mono, orig_sr=orig_sr, target_sr=target_sr)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak > 1.0:
        mono = mono / peak * 0.98
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.stem}.{os.getpid()}.tmp.wav")
    try:
        sf.write(str(tmp), mono, target_sr, subtype="PCM_16")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def stem_paths(song_dir: Path) -> dict[str, Path]:
    stems_dir = song_dir / "cache" / "stems"
    return {
        "harmonic": stems_dir / "harmonic.wav",
        "bass": stems_dir / "bass.wav",
        "vocals": stems_dir / "vocals.wav",
    }


def load_cached_stems(song_dir: Path) -> dict[str, Path]:
    """Return cached stem paths if they match STEMS_VERSION and exist, else {}."""
    paths = stem_paths(song_dir)
    manifest = song_dir / "cache" / "stems" / "stems.json"
    if not manifest.exists():
        return {}
    try:
        info = json.loads(manifest.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    if info.get("version") != STEMS_VERSION:
        return {}
    if all(p.is_file() for p in paths.values()):
        return paths
    return {}


def separate(song_dir: Path, *, enabled: bool = True) -> dict[str, Path]:
    """Separate song audio into cached harmonic, bass, and vocal mono wavs.

    Returns {} when disabled or if source audio/meta is missing.
    """
    if not enabled:
        return {}
    if cached := load_cached_stems(song_dir):
        return cached

    meta_path = song_dir / "meta.json"
    if not meta_path.is_file():
        return {}
    meta = json.loads(meta_path.read_text())
    audio_name = meta.get("audio_file")
    if not audio_name:
        return {}
    audio_file = song_dir / Path(audio_name).name
    if not audio_file.is_file():
        return {}

    stereo = _decode_stereo(audio_file, SAMPLE_RATE)
    model = _load_model()
    stems = separate_chunks(stereo, model, sr=SAMPLE_RATE, chunk_s=CHUNK_S, overlap_s=OVERLAP_S)

    paths = stem_paths(song_dir)
    harmonic = stems["bass"] + stems["other"]
    _write_mono_wav(harmonic, SAMPLE_RATE, HARMONIC_SR, paths["harmonic"])
    _write_mono_wav(stems["bass"], SAMPLE_RATE, HARMONIC_SR, paths["bass"])
    _write_mono_wav(stems["vocals"], SAMPLE_RATE, VOCALS_SR, paths["vocals"])

    manifest = paths["harmonic"].parent / "stems.json"
    tmp = manifest.with_name(f"{manifest.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"version": STEMS_VERSION}, indent=1))
    tmp.replace(manifest)
    return paths
