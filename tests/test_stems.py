import json
from pathlib import Path

import numpy as np
import torch

from app.pipeline import stems


class _FakeDemucs:
    sources = ["drums", "bass", "other", "vocals"]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # Return (batch, 4, 2, samples) with deterministic fractions summing to input
        weights = torch.tensor([0.1, 0.2, 0.4, 0.3], dtype=x.dtype).view(1, 4, 1, 1)
        return x.unsqueeze(1) * weights


def test_separate_chunks_overlap_add_preserves_signal_and_shape():
    sr = 100
    t = np.arange(sr * 25, dtype=np.float32) / sr
    left = np.sin(2 * np.pi * 2.0 * t).astype(np.float32)
    right = np.cos(2 * np.pi * 3.0 * t).astype(np.float32)
    stereo = np.stack([left, right], axis=0)

    out = stems.separate_chunks(stereo, _FakeDemucs(), sr=sr, chunk_s=10.0, overlap_s=2.0)
    assert set(out.keys()) == {"drums", "bass", "other", "vocals"}
    for arr in out.values():
        assert arr.shape == stereo.shape
        assert np.all(np.isfinite(arr))
    reconstructed = sum(out.values())
    np.testing.assert_allclose(reconstructed, stereo, atol=1e-4)


def test_separate_chunks_handles_short_and_silent_audio():
    wave = np.linspace(-0.5, 0.5, 50, dtype=np.float32)
    short = np.stack([wave, wave * 0.5], axis=0)
    out = stems.separate_chunks(short, _FakeDemucs(), sr=100, chunk_s=10.0, overlap_s=1.0)
    np.testing.assert_allclose(sum(out.values()), short, atol=1e-4)

    silent = np.zeros((2, 200), dtype=np.float32)
    out_s = stems.separate_chunks(silent, _FakeDemucs(), sr=100, chunk_s=10.0, overlap_s=1.0)
    assert all(np.allclose(arr, 0.0) for arr in out_s.values())


def test_separate_uses_manifest_cache_and_respects_disabled(tmp_path: Path, monkeypatch):
    (tmp_path / "meta.json").write_text(json.dumps({"audio_file": "audio.webm"}))
    (tmp_path / "audio.webm").write_bytes(b"fake")
    assert stems.separate(tmp_path, enabled=False) == {}

    stems_dir = tmp_path / "cache" / "stems"
    stems_dir.mkdir(parents=True)
    for name in ("harmonic.wav", "bass.wav", "vocals.wav"):
        (stems_dir / name).write_bytes(b"RIFF")
    (stems_dir / "stems.json").write_text(json.dumps({"version": stems.STEMS_VERSION}))

    monkeypatch.setattr(stems, "_decode_stereo", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should use cache")))
    got = stems.separate(tmp_path, enabled=True)
    assert set(got.keys()) == {"harmonic", "bass", "vocals"}
