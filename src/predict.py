"""Predict rock subgenres for one audio file.

    python -m src.predict --audio path/to/song.mp3
    python -m src.predict --audio clip.wav --offset 45 --model baseline

Prints one probability per genre (sigmoid, not softmax), then the labels that pass
the thresholds stored with the model.  No label is forced when everything is below
threshold: an empty prediction is a legitimate answer for a non-rock clip.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import labels as L
from .train import load_config


def predict_baseline(audio: Path, offset: float, cfg: dict, results_dir: Path) -> np.ndarray:
    from .features.mfcc import MfccConfig, features_from_file
    from .models.baseline import MfccBaseline

    model = MfccBaseline.load(results_dir / "models" / "baseline.pkl")
    mfcc_cfg = MfccConfig(
        sample_rate=cfg["audio"]["mfcc_sample_rate"],
        n_mfcc=cfg["baseline"]["n_mfcc"],
        clip_seconds=cfg["audio"]["clip_seconds"],
    )
    vector, _ = features_from_file(audio, mfcc_cfg, offset=offset)
    return model.predict_proba(vector[None, :])[0]


def predict_mert(audio: Path, offset: float, cfg: dict, results_dir: Path) -> np.ndarray:
    from .data.preprocessing import AudioConfig, extract_clip
    from .features.mert import MertConfig, embed_clip, load_encoder
    from .models.mlp import MlpClassifier

    model = MlpClassifier.load(results_dir / "models" / "mert_mlp.pt")
    mert_cfg = MertConfig(
        sample_rate=cfg["audio"]["mert_sample_rate"],
        clip_seconds=cfg["audio"]["clip_seconds"],
        window_seconds=cfg["audio"]["window_seconds"],
    )
    encoder, feature_extractor = load_encoder(mert_cfg)
    clip, _ = extract_clip(
        audio, AudioConfig(sample_rate=mert_cfg.sample_rate, clip_seconds=mert_cfg.clip_seconds), offset=offset
    )
    embedding = embed_clip(clip, encoder, feature_extractor, mert_cfg)
    return model.predict_proba(embedding[None, :])[0]


def thresholds_for(model: str, results_dir: Path) -> tuple[float | list[float], dict]:
    path = results_dir / f"{model}_val.json"
    if not path.exists():
        return 0.5, {"mode": "fixed_fallback", "note": "train the model first for tuned thresholds"}
    blob = json.loads(path.read_text())
    return blob["thresholds"], blob.get("threshold_info", {})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Predict rock subgenres for one audio file.")
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--model", choices=["baseline", "mert_mlp"], default="mert_mlp")
    ap.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--offset", type=float, default=0.0, help="clip start in seconds")
    args = ap.parse_args(argv)

    if not args.audio.exists():
        raise SystemExit(f"audio file not found: {args.audio}")

    cfg = load_config(args.config)
    L.check_label_config(cfg["labels"]["names"])
    thresholds, info = thresholds_for(args.model, args.results_dir)

    predict = predict_baseline if args.model == "baseline" else predict_mert
    scores = predict(args.audio, args.offset, cfg, args.results_dir)

    thr_vector = (
        np.full(len(L.LABELS), float(thresholds)) if np.isscalar(thresholds) else np.asarray(thresholds, dtype=float)
    )
    order = np.argsort(-scores)
    print(f"\n{args.audio.name}  (model={args.model}, thresholds={info.get('mode', 'fixed')})")
    print("-" * 52)
    for index in order:
        label = L.LABELS[index]
        marker = "*" if scores[index] >= thr_vector[index] else " "
        print(f"{marker} {L.DISPLAY_NAMES[label]:<20} {scores[index]:.3f}  (thr {thr_vector[index]:.2f})")
    predicted = [L.DISPLAY_NAMES[L.LABELS[i]] for i in range(len(L.LABELS)) if scores[i] >= thr_vector[i]]
    print("-" * 52)
    print("predicted labels:", ", ".join(predicted) if predicted else "(none above threshold)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
