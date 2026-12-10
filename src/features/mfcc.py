"""MFCC feature extraction for the baseline model.

Pipeline: 30 s clip -> MFCC (20 coefficients) -> temporal mean + standard
deviation pooling -> 40-dim vector.  Optional extra spectral descriptors can be
appended, which is the "B2" ablation in the experiment matrix.

The baseline deliberately uses the classic 22.05 kHz / 512-hop setting that
librosa and most MIR tutorials use, *not* MERT's 24 kHz: each extractor states
its own sample rate so nobody silently reuses the wrong one.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..data.preprocessing import AudioConfig, extract_clip

# Order matters: feature vectors are persisted with this layout.
EXTRA_FEATURES: tuple[str, ...] = ("spectral_centroid", "zero_crossing_rate", "spectral_rolloff")


@dataclass(slots=True)
class MfccConfig:
    sample_rate: int = 22050
    n_mfcc: int = 20
    n_fft: int = 2048
    hop_length: int = 512
    clip_seconds: float = 30.0
    include_extras: bool = False
    extras: tuple[str, ...] = EXTRA_FEATURES

    @property
    def dim(self) -> int:
        base = 2 * self.n_mfcc
        return base + (2 * len(self.extras) if self.include_extras else 0)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["dim"] = self.dim
        data["pooling"] = "mean+std over time"
        return data

    def audio_config(self) -> AudioConfig:
        return AudioConfig(sample_rate=self.sample_rate, clip_seconds=self.clip_seconds)


def extract_mfcc(y: np.ndarray, cfg: MfccConfig) -> np.ndarray:
    """Return an ``(n_mfcc, n_frames)`` MFCC matrix."""
    import librosa

    mfcc = librosa.feature.mfcc(
        y=y, sr=cfg.sample_rate, n_mfcc=cfg.n_mfcc, n_fft=cfg.n_fft, hop_length=cfg.hop_length
    )
    return np.asarray(mfcc, dtype=np.float32)


def pool_mfcc(mfcc: np.ndarray) -> np.ndarray:
    """Temporal mean and standard deviation of each coefficient."""
    if mfcc.ndim != 2:
        raise ValueError(f"expected (n_mfcc, frames), got {mfcc.shape}")
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]).astype(np.float32)


def _extras(y: np.ndarray, cfg: MfccConfig) -> np.ndarray:
    import librosa

    values: list[float] = []
    if "spectral_centroid" in cfg.extras:
        values.extend(
            [
                float(np.mean(librosa.feature.spectral_centroid(y=y, sr=cfg.sample_rate, n_fft=cfg.n_fft))),
                float(np.std(librosa.feature.spectral_centroid(y=y, sr=cfg.sample_rate, n_fft=cfg.n_fft))),
            ]
        )
    if "zero_crossing_rate" in cfg.extras:
        zcr = librosa.feature.zero_crossing_rate(y, hop_length=cfg.hop_length)
        values.extend([float(np.mean(zcr)), float(np.std(zcr))])
    if "spectral_rolloff" in cfg.extras:
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=cfg.sample_rate, n_fft=cfg.n_fft)
        values.extend([float(np.mean(rolloff)), float(np.std(rolloff))])
    return np.asarray(values, dtype=np.float32)


def features_from_clip(y: np.ndarray, cfg: MfccConfig) -> np.ndarray:
    """Feature vector for an in-memory clip."""
    parts = [pool_mfcc(extract_mfcc(y, cfg))]
    if cfg.include_extras:
        parts.append(_extras(y, cfg))
    return np.concatenate(parts).astype(np.float32)


def features_from_file(path: str | Path, cfg: MfccConfig, *, offset: float = 0.0) -> tuple[np.ndarray, dict]:
    """Feature vector plus provenance for one audio file."""
    clip, provenance = extract_clip(path, cfg.audio_config(), offset=offset)
    vector = features_from_clip(clip, cfg)
    if vector.size != cfg.dim:
        raise ValueError(f"feature dimension {vector.size} != configured {cfg.dim}")
    return vector, provenance


def feature_names(cfg: MfccConfig) -> list[str]:
    names = [f"mfcc{i}_mean" for i in range(cfg.n_mfcc)] + [f"mfcc{i}_std" for i in range(cfg.n_mfcc)]
    if cfg.include_extras:
        for extra in cfg.extras:
            names.extend([f"{extra}_mean", f"{extra}_std"])
    return names
