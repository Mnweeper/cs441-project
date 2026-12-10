"""Figures for the report: per-label F1, training curves, PR curves, threshold sweep.

    python -m src.figures --model baseline --split val
    python -m src.figures --compare --split val

Figures are written to `reports/figures/` as PNG (for the report draft) and are
always regenerated from the JSON result files, never hand-edited.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import labels as L

DISPLAY = [L.DISPLAY_NAMES[label] for label in L.LABELS]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_per_label_f1(results: dict[str, dict], out_path: Path, title: str) -> None:
    """Grouped bar chart: one group per label, one bar per model."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    n_models = len(results)
    width = 0.8 / max(n_models, 1)
    x = np.arange(len(L.LABELS))
    for offset, (name, payload) in enumerate(results.items()):
        per_label = payload["per_label"]
        values = [per_label[label]["f1"] for label in L.LABELS]
        ax.bar(x + offset * width - 0.4 + width / 2, values, width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(DISPLAY, rotation=30, ha="right")
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_training_curves(train_json: Path, out_path: Path) -> None:
    plt = _plt()
    blob = json.loads(train_json.read_text())
    history = blob.get("history") or []
    if not history:
        raise SystemExit(f"{train_json} has no training history")
    epochs = [row["epoch"] for row in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    ax1.plot(epochs, [row["train_loss"] for row in history], label="train")
    ax1.plot(epochs, [row["val_loss"] for row in history], label="validation")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("BCE loss")
    ax1.set_title("Loss")
    ax1.legend(frameon=False)
    ax2.plot(epochs, [row["val_macro_f1"] for row in history], color="tab:green")
    best = blob.get("best_epoch")
    if best:
        ax2.axvline(best, color="grey", linestyle="--", linewidth=1)
        ax2.annotate(f"best epoch {best}", xy=(best, max(r["val_macro_f1"] for r in history)),
                     xytext=(4, -12), textcoords="offset points", fontsize=8, color="grey")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("validation macro F1")
    ax2.set_title("Validation macro F1")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_threshold_sweep(scores: np.ndarray, truth: np.ndarray, out_path: Path, title: str) -> None:
    """Macro F1 and predicted-label count as a function of a global threshold."""
    from sklearn.metrics import f1_score

    plt = _plt()
    grid = np.arange(0.05, 0.96, 0.01)
    f1s = [f1_score(truth, (scores >= t).astype(np.int8), average="macro", zero_division=0) for t in grid]
    counts = [(scores >= t).sum(axis=1).mean() for t in grid]
    fig, ax1 = plt.subplots(figsize=(6.4, 3.8))
    ax1.plot(grid, f1s, label="macro F1")
    ax1.set_xlabel("global threshold")
    ax1.set_ylabel("macro F1")
    ax1.set_ylim(0, max(0.6, max(f1s) * 1.2))
    ax2 = ax1.twinx()
    ax2.plot(grid, counts, color="grey", linestyle="--", label="labels/track")
    ax2.set_ylabel("predicted labels per track")
    ax1.set_title(title)
    ax1.spines[["top"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_pr_curves(scores: np.ndarray, truth: np.ndarray, out_path: Path, title: str) -> None:
    from sklearn.metrics import average_precision_score, precision_recall_curve

    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    for i, label in enumerate(L.LABELS):
        if truth[:, i].sum() == 0:
            continue
        precision, recall, _ = precision_recall_curve(truth[:, i], scores[:, i])
        ap = average_precision_score(truth[:, i], scores[:, i])
        ax.plot(recall, precision, linewidth=1.2, label=f"{L.DISPLAY_NAMES[label]} (AP {ap:.2f})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=6, frameon=False, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _load_eval(results_dir: Path, model: str, split: str) -> dict:
    path = results_dir / f"{model}_{split}_eval.json"
    if not path.exists():
        raise SystemExit(f"missing {path}; run src.evaluate first")
    return json.loads(path.read_text())


def _truth_from_scores(model: str, split: str, results_dir: Path, pool: Path, manifest: Path) -> np.ndarray:
    import csv

    from .data.testset import load_manifest

    blob = _load_eval(results_dir, model, split)
    if split == "val":
        with pool.open(newline="") as fh:
            pool_rows = {int(row["track_id"]): row for row in csv.DictReader(fh)}
        ids = [int(t) for t in blob["track_ids"]]
        return np.asarray(
            [L.encode([L.FMA_GENRE_IDS[name] for name in pool_rows[t]["labels"].split("|")]) for t in ids],
            dtype=np.int8,
        )
    items = {item.track_id: item for item in load_manifest(manifest) if item.is_confirmed}
    ids = [str(t) for t in blob["track_ids"]]
    return np.asarray([L.encode([L.FMA_GENRE_IDS[name] for name in items[t].labels]) for t in ids], dtype=np.int8)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate report figures from result JSON files.")
    ap.add_argument("--model", choices=["baseline", "mert_mlp"], default="baseline")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--compare", action="store_true", help="also draw the baseline-vs-MLP bar chart")
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    ap.add_argument("--pool", type=Path, default=Path("data/processed/pool.csv"))
    ap.add_argument("--manifest", type=Path, default=Path("data/test/manifest.csv"))
    args = ap.parse_args(argv)

    out_dir = args.figures_dir
    result = _load_eval(args.results_dir, args.model, args.split)
    truth = _truth_from_scores(args.model, args.split, args.results_dir, args.pool, args.manifest)
    scores = np.asarray(result["scores"], dtype=float)
    if truth.shape != scores.shape:
        raise SystemExit(f"truth {truth.shape} vs scores {scores.shape}")

    plot_per_label_f1(
        {args.model: result}, out_dir / f"per_label_f1_{args.model}_{args.split}.png",
        f"Per-label F1 — {args.model} ({args.split})",
    )
    if args.split == "val":
        plot_threshold_sweep(
            scores, truth, out_dir / f"threshold_sweep_{args.model}_{args.split}.png",
            f"Threshold sweep — {args.model}",
        )
    plot_pr_curves(
        scores, truth, out_dir / f"pr_curves_{args.model}_{args.split}.png",
        f"Precision-recall — {args.model} ({args.split})",
    )

    train_json = args.results_dir / f"{args.model}_val.json"
    if args.split == "val" and train_json.exists() and "history" in json.loads(train_json.read_text()):
        plot_training_curves(train_json, out_dir / "training_curves.png")

    if args.compare:
        payload = {}
        for model in ("baseline", "mert_mlp"):
            path = args.results_dir / f"{model}_{args.split}_eval.json"
            if path.exists():
                payload[model] = json.loads(path.read_text())
        if len(payload) == 2:
            plot_per_label_f1(payload, out_dir / f"per_label_f1_compare_{args.split}.png",
                              f"Per-label F1 — baseline vs MERT+MLP ({args.split})")
        else:
            print("compare skipped: need both models evaluated on this split")

    print(f"figures written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
