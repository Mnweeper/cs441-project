"""Collect every validation/test run into one comparison table.

    python scripts/collect_results.py
    -> results/summary_val.md, results/summary_val.csv

Reads `results/*_val.json` / `results/*_test.json` written by `src.train` and
`src.evaluate`.  Nothing is computed here that is not already in those files, so
the table can never disagree with the underlying runs.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def variant_name(path: Path, split: str) -> str:
    stem = path.stem.replace("_eval", "")
    if f"_{split}" in stem:
        return stem.replace(f"_{split}", "")
    return stem


def thresholds_label(value) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.2f}"
    if isinstance(value, list):
        return f"per-class({len(value)})"
    return str(value)


def main() -> int:
    results_dir = REPO_ROOT / "results"
    rows = []
    for split in ("val", "test"):
        for path in sorted(results_dir.glob(f"*_{split}*.json")):
            if path.name in {"comparison_val.json", "comparison_test.json"}:
                continue
            try:
                blob = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            # `src.train` nests metrics under val_selected / val_fixed_0.5;
            # `src.evaluate` writes them at the top level.
            if "val_selected" in blob:
                metrics = blob["val_selected"]
                thresholds = blob.get("thresholds")
            elif "macro_f1" in blob:
                metrics = blob
                thresholds = blob.get("threshold")
            else:
                continue
            rows.append(
                {
                    "split": split,
                    "variant": variant_name(path, split),
                    "model": blob.get("model", ""),
                    "n_train": blob.get("n_train", ""),
                    "n_eval": metrics.get("n_samples", ""),
                    "thresholds": thresholds_label(thresholds),
                    "macro_f1": f"{metrics['macro_f1']:.4f}",
                    "micro_f1": f"{metrics['micro_f1']:.4f}",
                    "macro_ap": f"{metrics['macro_ap']:.4f}",
                    "micro_ap": f"{metrics['micro_ap']:.4f}",
                    "labels_per_track_true": f"{metrics.get('labels_per_track_true', 0):.2f}",
                    "labels_per_track_pred": f"{metrics.get('labels_per_track_pred', 0):.2f}",
                    "empty_predictions": metrics.get("n_empty_predictions", ""),
                    "source": path.name,
                }
            )

    if not rows:
        print("no result files found", file=sys.stderr)
        return 1

    columns = list(rows[0])
    csv_path = results_dir / "summary_all.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    for split in ("val", "test"):
        subset = [row for row in rows if row["split"] == split]
        if not subset:
            continue
        lines = [
            f"# {split} results",
            "",
            "| variant | n_train | n_eval | thresholds | macro F1 | micro F1 | macro AP | micro AP | labels/track (true→pred) | empty |",
            "|---|---:|---:|---|---:|---:|---:|---:|---|---:|",
        ]
        for row in subset:
            lines.append(
                f"| {row['variant']} | {row['n_train']} | {row['n_eval']} | {row['thresholds']} | "
                f"{row['macro_f1']} | {row['micro_f1']} | {row['macro_ap']} | {row['micro_ap']} | "
                f"{row['labels_per_track_true']} → {row['labels_per_track_pred']} | {row['empty_predictions']} |"
            )
        out = results_dir / f"summary_{split}.md"
        out.write_text("\n".join(lines) + "\n")
        print(f"wrote {out}")

    print(f"wrote {csv_path} ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
