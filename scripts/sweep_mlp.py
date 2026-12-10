"""Small validation-only sweep for the MERT+MLP classifier.

Each run trains on the identical cached embeddings and is scored on the same
validation split, so the comparison is apples-to-apples.  Selection is by
validation macro AP (threshold-free ranking quality), then we report macro F1 at
the threshold chosen on validation.

    python scripts/sweep_mlp.py            # ~6 configs, a few minutes on CPU
    python scripts/sweep_mlp.py --quick    # 3 configs

This is deliberately a *small* grid: the course guidance is to avoid expensive
hyper-parameter search, and 1.7k training rows cannot support one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data import labels as L  # noqa: E402
from src.data.splits import load as load_split  # noqa: E402
from src.metrics import compute_metrics, select_global_threshold  # noqa: E402
from src.models.mlp import MlpConfig, train_mlp  # noqa: E402
from src.train import align_labels, load_pool_rows  # noqa: E402

CONFIGS = [
    {"name": "h128_d0.2_lr1e-3_ap", "hidden_dim": 128, "dropout": 0.2, "lr": 1e-3, "selection_metric": "macro_ap"},
    {"name": "h128_d0.2_lr1e-3_f1", "hidden_dim": 128, "dropout": 0.2, "lr": 1e-3, "selection_metric": "macro_f1"},
    {"name": "h256_d0.3_lr5e-4_ap", "hidden_dim": 256, "dropout": 0.3, "lr": 5e-4, "selection_metric": "macro_ap"},
    {"name": "h128_d0.4_wd1e-4_ap", "hidden_dim": 128, "dropout": 0.4, "lr": 1e-3, "weight_decay": 1e-4, "selection_metric": "macro_ap"},
    {"name": "h64_d0.2_lr1e-3_ap", "hidden_dim": 64, "dropout": 0.2, "lr": 1e-3, "selection_metric": "macro_ap"},
    {"name": "h128_d0.2_lr1e-3_pos3_ap", "hidden_dim": 128, "dropout": 0.2, "lr": 1e-3, "pos_weight": 3.0, "selection_metric": "macro_ap"},
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--embedding-file", type=Path, default=REPO_ROOT / "results/cache/mert_embeddings.npz")
    ap.add_argument("--ids", type=Path, default=REPO_ROOT / "data/processed/mert_covered_ids.txt")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results/sweep_mlp.json")
    args = ap.parse_args()

    rows = load_pool_rows(REPO_ROOT / "data/processed/pool.csv")
    if args.ids.exists():
        allowed = {int(line) for line in args.ids.read_text().split() if line.strip().isdigit()}
        rows = [row for row in rows if row["track_id"] in allowed]
    split = load_split(REPO_ROOT / "data/processed/splits.json")
    train_ids = set(split.train_ids) & {row["track_id"] for row in rows}
    val_ids = set(split.val_ids) & {row["track_id"] for row in rows}

    blob = np.load(args.embedding_file, allow_pickle=True)
    emb = {int(t): blob["X"][i] for i, t in enumerate(blob["track_ids"])}
    train_rows = [row for row in rows if row["track_id"] in train_ids and row["track_id"] in emb]
    val_rows = [row for row in rows if row["track_id"] in val_ids and row["track_id"] in emb]
    X_train = np.vstack([emb[row["track_id"]] for row in train_rows])
    X_val = np.vstack([emb[row["track_id"]] for row in val_rows])
    Y_train = align_labels(train_rows, [row["track_id"] for row in train_rows])
    Y_val = align_labels(val_rows, [row["track_id"] for row in val_rows])
    print(f"train {X_train.shape} val {X_val.shape}")

    results = []
    for config in CONFIGS[:3] if args.quick else CONFIGS:
        name = config.pop("name") if isinstance(config, dict) and "name" in config else "config"
        cfg = MlpConfig(**{k: v for k, v in config.items() if k != "name"})
        model, history, best_epoch = train_mlp(
            X_train, Y_train, X_val, Y_val, cfg=cfg, n_labels=len(L.LABELS), seed=441
        )
        scores = model.predict_proba(X_val)
        thr, thr_f1 = select_global_threshold(Y_val, scores, grid=(0.01, 0.95, 0.01))
        metrics = compute_metrics(Y_val, scores, thr, list(L.LABELS)).to_dict()
        row = {
            "name": name,
            "config": cfg.to_dict(),
            "best_epoch": best_epoch,
            "threshold": thr,
            "macro_f1": metrics["macro_f1"],
            "macro_ap": metrics["macro_ap"],
            "micro_ap": metrics["micro_ap"],
            "labels_per_track_pred": metrics["labels_per_track_pred"],
            "selection_metric": cfg.selection_metric,
        }
        results.append(row)
        print(
            f"{name:<26} macroAP {metrics['macro_ap']:.4f}  macroF1@thr {metrics['macro_f1']:.4f} "
            f"(thr {thr:.2f}, epoch {best_epoch}, {metrics['labels_per_track_pred']:.2f} labels/track)"
        )

    best = max(results, key=lambda r: r["macro_ap"])
    args.out.write_text(json.dumps({"runs": results, "best_by_macro_ap": best["name"]}, indent=2) + "\n")
    print(f"\nbest by validation macro AP: {best['name']} (AP {best['macro_ap']:.4f})")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
