"""Audio preprocessing: load, mono, resample, fix length, and split windows.

Every function here is used by both feature extractors, so the invariants live in
one place:

* audio is always float32 mono at the requested sample rate;
* a clip is always exactly ``clip_seconds`` long, so downstream arrays stack;
* short or silent files produce a clear error instead of a silent NaN;
* the source path, offset and clip length are returned so that every feature
  vector can be traced back to the audio it came from.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

# RMS below this is treated as (near-)silence: log-mel features of digital silence
# are dominated by numerical noise and poison scalers.
SILENCE_RMS = 1e-4


class AudioError(RuntimeError):
    """Raised when a file cannot be turned into a usable clip."""


@dataclass(slots=True)
class AudioConfig:
    sample_rate: int
    clip_seconds: float = 30.0
    mono: bool = True

    @property
    def n_samples(self) -> int:
        return int(round(self.sample_rate * self.clip_seconds))

    def to_dict(self) -> dict:
        return asdict(self)


def load_audio(
    path: str | Path,
    sample_rate: int,
    *,
    mono: bool = True,
    offset: float = 0.0,
    duration: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Load ``path`` as float32 mono audio at ``sample_rate``.

    Returns ``(waveform, provenance)``.  Raises :class:`AudioError` for missing,
    empty, unreadable or silent files -- callers are expected to record the
    failure and continue (see ``reports`` for how failed files are counted).
    """
    import librosa

    path = Path(path)
    if not path.exists():
        raise AudioError(f"audio file not found: {path}")
    if path.stat().st_size == 0:
        raise AudioError(f"audio file is empty: {path}")

    try:
        y, sr = librosa.load(path, sr=sample_rate, mono=mono, offset=offset, duration=duration)
    except Exception as exc:  # noqa: BLE001 - audioread/soundfile raise many types
        raise AudioError(f"cannot decode {path}: {exc}") from exc

    if y.size == 0:
        raise AudioError(f"decoded zero samples from {path}")
    y = np.ascontiguousarray(y, dtype=np.float32)
    rms = float(np.sqrt(np.mean(np.square(y))))
    if rms < SILENCE_RMS:
        raise AudioError(f"near-silent audio (rms={rms:.2e}): {path}")

    provenance = {
        "source_path": str(path),
        "source_offset": float(offset),
        "requested_duration": duration,
        "sample_rate": int(sr),
        "n_samples": int(y.size),
        "duration_seconds": float(y.size / sr),
        "rms": rms,
    }
    return y, provenance


def fix_length(y: np.ndarray, n_samples: int, *, mode: str = "loop") -> np.ndarray:
    """Force ``y`` to exactly ``n_samples`` samples.

    ``mode="loop"`` tiles short audio (FMA clips are 30 s but a few are shorter);
    ``mode="pad"`` zero-pads.  Long audio is truncated from the start.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if y.size == n_samples:
        return y.astype(np.float32, copy=False)
    if y.size > n_samples:
        return y[:n_samples].astype(np.float32, copy=False)
    if mode == "pad":
        return np.pad(y, (0, n_samples - y.size)).astype(np.float32, copy=False)
    if mode != "loop":
        raise ValueError(f"unknown mode {mode!r}")
    reps = int(np.ceil(n_samples / y.size))
    return np.tile(y, reps)[:n_samples].astype(np.float32, copy=False)


def extract_clip(
    path: str | Path,
    cfg: AudioConfig,
    *,
    offset: float = 0.0,
    length_mode: str = "loop",
) -> tuple[np.ndarray, dict]:
    """Load ``path`` and return exactly one clip of ``cfg.clip_seconds``."""
    y, provenance = load_audio(path, cfg.sample_rate, mono=cfg.mono, offset=offset)
    clip = fix_length(y, cfg.n_samples, mode=length_mode)
    provenance["clip_samples"] = int(clip.size)
    provenance["clip_seconds"] = float(clip.size / cfg.sample_rate)
    provenance["padded_or_truncated"] = bool(y.size != clip.size)
    provenance["length_mode"] = length_mode
    return clip, provenance


def windows(
    y: np.ndarray,
    sample_rate: int,
    window_seconds: float,
    *,
    hop_seconds: float | None = None,
) -> list[tuple[int, np.ndarray]]:
    """Split a clip into (start_sample, window) pairs.

    Windows that would run past the end are truncated; a final short window is
    allowed so that no audio is dropped.  Used for MERT, whose pretraining
    context is 5 s: we embed 10 s windows and mean-pool the results.
    """
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    win = int(round(window_seconds * sample_rate))
    hop = int(round((hop_seconds or window_seconds) * sample_rate))
    if hop <= 0:
        raise ValueError("hop must be positive")
    if y.size < win:
        y = fix_length(y, win, mode="loop")
    out: list[tuple[int, np.ndarray]] = []
    start = 0
    while start < y.size:
        chunk = y[start : start + win]
        if chunk.size < win:
            chunk = fix_length(chunk, win, mode="loop")
        out.append((start, chunk.astype(np.float32, copy=False)))
        if start + win >= y.size:
            break
        start += hop
    return out


def peak_normalize(y: np.ndarray, target: float = 0.95) -> np.ndarray:
    """Scale to a target peak; leaves digital silence untouched."""
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak <= 0:
        return y
    return (y * (target / peak)).astype(np.float32, copy=False)


def describe(config: AudioConfig) -> dict:
    """Serialisable description of the preprocessing configuration."""
    return {
        "audio": config.to_dict(),
        "silence_rms_threshold": SILENCE_RMS,
        "note": "stereo is downmixed to mono; all clips are fixed length",
    }
