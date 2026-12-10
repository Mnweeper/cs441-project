"""Error analysis for multi-label predictions: `reports/error_analysis.md`.

A single accuracy number hides everything interesting about fine-grained genres.
This module answers the questions a reader will actually ask:

* which genre is systematically over- or under-predicted;
* when the model is wrong, what does it predict instead (confusion pairs);
* which specific tracks are false positives / false negatives;
* how the predicted label count compares with the truth (threshold behaviour).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .data import labels as L
from .metrics import binarize


def _load_predictions(results_dir: Path, model: str, split: str) -> dict:
    path = results_dir / f"{model}_{split}_eval.json"
    if not path.exists():
        raise SystemExit(f"missing {path}; run `python -m src.evaluate --model {model} --split {split}` first")
    blob = json.loads(path.read_text())
    track_ids = [str(t) for t in blob["track_ids"]]
    scores = np.asarray(blob["scores"], dtype=float)
    return {"blob": blob, "track_ids": track_ids, "scores": scores}


def _names(raw_lookup: dict[int | str, tuple[str, str]], track_ids: list[str]) -> dict[str, str]:
    out = {}
    for tid in track_ids:
        key = int(tid) if tid.isdigit() else tid
        artist, title = raw_lookup.get(key, ("", ""))
        out[tid] = f"{artist} - {title}".strip(" -") or tid
    return out


def analyse(model: str, split: str, results_dir: Path, truth: np.ndarray, raw_lookup: dict) -> dict:
    pred = _load_predictions(results_dir, model, split)
    y_true = np.asarray(truth, dtype=np.int8)
    y_pred = binarize(pred["scores"], pred["blob"]["threshold"])
    if y_true.shape != y_pred.shape:
        raise SystemExit(f"truth shape {y_true.shape} != predictions {y_pred.shape}")

    names = _names(raw_lookup, pred["track_ids"])
    per_label = {}
    for i, label in enumerate(L.LABELS):
        tp = np.where((y_true[:, i] == 1) & (y_pred[:, i] == 1))[0]
        fp = np.where((y_true[:, i] == 0) & (y_pred[:, i] == 1))[0]
        fn = np.where((y_true[:, i] == 1) & (y_pred[:, i] == 0))[0]
        # Most confident mistakes are the most informative ones.
        fp_sorted = sorted(fp, key=lambda idx: -pred["scores"][idx, i])[:5]
        fn_sorted = sorted(fn, key=lambda idx: pred["scores"][idx, i])[:5]
        per_label[label] = {
            "n_true": int(y_true[:, i].sum()),
            "n_pred": int(y_pred[:, i].sum()),
            "tp": int(len(tp)),
            "fp": int(len(fp)),
            "fn": int(len(fn)),
            "false_positives": [
                {"track": names[pred["track_ids"][idx]], "score": float(pred["scores"][idx, i])} for idx in fp_sorted
            ],
            "false_negatives": [
                {"track": names[pred["track_ids"][idx]], "score": float(pred["scores"][idx, i])} for idx in fn_sorted
            ],
        }

    # confusion pairs: true label -> labels predicted on the same track
    confusion: Counter = Counter()
    for row_true, row_pred in zip(y_true, y_pred):
        for i in np.where(row_true == 1)[0]:
            for j in np.where(row_pred == 1)[0]:
                if i != j:
                    confusion[(L.LABELS[int(i)], L.LABELS[int(j)])] += 1

    density = {
        "true_labels_per_track": float(y_true.sum(axis=1).mean()),
        "pred_labels_per_track": float(y_pred.sum(axis=1).mean()),
        "tracks_no_prediction": int((y_pred.sum(axis=1) == 0).sum()),
        "tracks_no_true_label": int((y_true.sum(axis=1) == 0).sum()),
        "exact_match": float((y_true == y_pred).all(axis=1).mean()),
    }
    return {"per_label": per_label, "confusion": confusion, "density": density, "threshold": pred["blob"]["threshold"]}


def render(model: str, split: str, analysis: dict, threshold) -> str:
    lines: list[str] = []
    add = lines.append
    add(f"# Error analysis — {model} on `{split}`")
    add("")
    add(f"Thresholds: `{threshold}`")
    add("")
    d = analysis["density"]
    add("## Prediction density")
    add("")
    add("| quantity | value |")
    add("|---|---|")
    add(f"| true labels per track | {d['true_labels_per_track']:.2f} |")
    add(f"| predicted labels per track | {d['pred_labels_per_track']:.2f} |")
    add(f"| tracks with no predicted label | {d['tracks_no_prediction']} |")
    add(f"| tracks with no true label | {d['tracks_no_true_label']} |")
    add(f"| tracks with an exact label-set match | {d['exact_match']:.1%} |")
    add("")
    add("## Per-label over/under-prediction")
    add("")
    add("| label | true | predicted | TP | FP | FN |")
    add("|---|---:|---:|---:|---:|---:|")
    for label in L.LABELS:
        row = analysis["per_label"][label]
        add(
            f"| {L.DISPLAY_NAMES[label]} | {row['n_true']} | {row['n_pred']} | {row['tp']} | {row['fp']} | {row['fn']} |"
        )
    add("")
    add("## Most confident false positives / negatives")
    add("")
    for label in L.LABELS:
        row = analysis["per_label"][label]
        if not row["false_positives"] and not row["false_negatives"]:
            continue
        add(f"### {L.DISPLAY_NAMES[label]}")
        add("")
        if row["false_positives"]:
            add("False positives (score high, label absent):")
            add("")
            for item in row["false_positives"][:3]:
                add(f"- {item['track']} — {item['score']:.3f}")
            add("")
        if row["false_negatives"]:
            add("False negatives (label present, score low):")
            add("")
            for item in row["false_negatives"][:3]:
                add(f"- {item['track']} — {item['score']:.3f}")
            add("")
    add("## Confusion pairs")
    add("")
    add("True label → a different label predicted on the same track (top 10):")
    add("")
    add("| true | predicted instead | tracks |")
    add("|---|---|---:|")
    for (true_label, pred_label), count in analysis["confusion"].most_common(10):
        add(f"| {L.DISPLAY_NAMES[true_label]} | {L.DISPLAY_NAMES[pred_label]} | {count} |")
    add("")
    add("These pairs are the qualitative answer to \"which subgenre boundaries are hard\":")
    add("a dominant confuser means the two genres share audio characteristics in this dataset,")
    add("not that the model is broken.")
    add("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate reports/error_analysis.md from a validation run.")
    ap.add_argument("--model", choices=["baseline", "mert_mlp"], default="baseline")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("reports/error_analysis.md"))
    ap.add_argument("--pool", type=Path, default=Path("data/processed/pool.csv"))
    ap.add_argument("--splits", type=Path, default=Path("data/processed/splits.json"))
    ap.add_argument("--metadata", type=Path, default=Path("data/metadata/fma_metadata.zip"))
    ap.add_argument("--manifest", type=Path, default=Path("data/test/manifest.csv"))
    args = ap.parse_args(argv)

    import csv

    from .data.audit import load_raw_track_titles
    from .data.testset import load_manifest

    if args.split == "val":
        raw_lookup = load_raw_track_titles(args.metadata) if args.metadata.exists() else {}
        prediction_path = args.results_dir / f"{args.model}_val_eval.json"
        if not prediction_path.exists():
            raise SystemExit(
                f"missing {prediction_path}; run `python -m src.evaluate --model {args.model} --split val` first"
            )
        blob = json.loads(prediction_path.read_text())
        track_ids = [int(t) for t in blob["track_ids"]]
        with args.pool.open(newline="") as fh:
            pool = {int(row["track_id"]): row for row in csv.DictReader(fh)}
        truth = np.asarray(
            [L.encode([L.FMA_GENRE_IDS[name] for name in pool[tid]["labels"].split("|")]) for tid in track_ids],
            dtype=np.int8,
        )
    else:
        items = [item for item in load_manifest(args.manifest) if item.is_confirmed]
        by_id = {item.track_id: item for item in items}
        raw_lookup = {item.track_id: (item.artist, item.title) for item in items}
        blob = json.loads((args.results_dir / f"{args.model}_test_eval.json").read_text())
        track_ids = [str(t) for t in blob["track_ids"]]
        truth = np.asarray(
            [L.encode([L.FMA_GENRE_IDS[name] for name in by_id[tid].labels]) for tid in track_ids], dtype=np.int8
        )

    analysis = analyse(args.model, args.split, args.results_dir, truth, raw_lookup)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(args.model, args.split, analysis, analysis["threshold"]))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
