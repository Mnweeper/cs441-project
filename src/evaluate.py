"""Evaluate a trained model on validation or on the curated test set.

    python -m src.evaluate --model baseline --split val
    python -m src.evaluate --model mert_mlp --split test

Discipline this module enforces:

* thresholds always come from the file written during training/validation, never
  from the data being evaluated;
* the test split reads the independent manifest and the clips it references;
* uncertain/partial annotations are excluded from headline metrics and counted;
* the comparison table is only produced when both models were evaluated on the
  same split with the same items.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import labels as L
from .data.testset import TestItem, load_manifest
from .metrics import compute_metrics, paired_bootstrap, paired_bootstrap_macro_f1
from .train import align_labels, load_config, load_pool_rows


def stored_thresholds(model: str, results_dir: Path, tag: str = "") -> tuple[float | list[float], dict]:
    """Read the thresholds chosen on validation; fall back to 0.5 with a warning."""
    path = results_dir / f"{model}{tag}_val.json"
    if not path.exists():
        print(f"warning: {path} not found, using a fixed 0.5 threshold")
        return 0.5, {"mode": "fixed_fallback"}
    blob = json.loads(path.read_text())
    return blob["thresholds"], blob.get("threshold_info", {})


def _mfcc_matrix(
    paths_with_offsets: list[tuple[Path, float]],
    cfg,
    cache_path: Path | None = None,
    expected_ids: list[int] | None = None,
):
    from .data.preprocessing import AudioError
    from .features.mfcc import MfccConfig, features_from_file

    mfcc_cfg = MfccConfig(
        sample_rate=cfg["audio"]["mfcc_sample_rate"],
        n_mfcc=cfg["baseline"]["n_mfcc"],
        clip_seconds=cfg["audio"]["clip_seconds"],
    )
    if cache_path is not None and cache_path.exists():
        blob = np.load(cache_path, allow_pickle=True)
        cached_ids = [int(t) for t in blob["track_ids"]]
        if expected_ids is None or cached_ids == expected_ids:
            return blob["X"], cached_ids, []

    X, failures = [], []
    for path, offset in paths_with_offsets:
        try:
            vector, _ = features_from_file(path, mfcc_cfg, offset=offset)
        except AudioError as exc:
            failures.append({"path": str(path), "error": str(exc)})
            continue
        X.append(vector)
    return (np.vstack(X) if X else np.zeros((0, mfcc_cfg.dim))), [], failures


def _embed_items(items: list[TestItem], cfg: dict, cache_path: Path) -> tuple[np.ndarray, list[str], list[dict]]:
    """Extract MERT embeddings for arbitrary test audio (cached separately)."""
    from .features.mert import MertConfig, embed_clip, load_encoder
    from .data.preprocessing import AudioConfig, AudioError, extract_clip

    if cache_path.exists():
        blob = np.load(cache_path, allow_pickle=True)
        cached = {str(t): blob["X"][i] for i, t in enumerate(blob["track_ids"])}
        if all(item.track_id in cached for item in items):
            return np.vstack([cached[item.track_id] for item in items]), [i.track_id for i in items], []

    mert_cfg = MertConfig(
        sample_rate=cfg["audio"]["mert_sample_rate"],
        clip_seconds=cfg["audio"]["clip_seconds"],
        window_seconds=cfg["audio"]["window_seconds"],
    )
    model, feature_extractor = load_encoder(mert_cfg)
    audio_cfg = AudioConfig(sample_rate=mert_cfg.sample_rate, clip_seconds=mert_cfg.clip_seconds)
    from tqdm import tqdm

    X, kept, failures = [], [], []
    cache: dict[str, np.ndarray] = {}
    for item in tqdm(items, desc="MERT(test)", unit="clip", leave=False):
        try:
            clip, _ = extract_clip(item.audio_path, audio_cfg)
            embedding = embed_clip(clip, model, feature_extractor, mert_cfg)
        except (AudioError, RuntimeError) as exc:
            failures.append({"track_id": item.track_id, "error": str(exc)})
            continue
        X.append(embedding)
        kept.append(item.track_id)
        cache[item.track_id] = embedding
    if cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        ids = sorted(cache)
        np.savez_compressed(cache_path, X=np.vstack([cache[t] for t in ids]), track_ids=np.asarray(ids))
    return (np.vstack(X) if X else np.zeros((0, 768))), kept, failures


def predict_baseline(
    paths_with_offsets, cfg: dict, results_dir: Path, cache_path=None, expected_ids=None, tag: str = ""
):
    from .models.baseline import MfccBaseline

    model = MfccBaseline.load(results_dir / "models" / f"baseline{tag}.pkl")
    X, _, failures = _mfcc_matrix(paths_with_offsets, cfg, cache_path=cache_path, expected_ids=expected_ids)
    if X.shape[0] == 0:
        raise SystemExit("no usable audio for this split")
    return model.predict_proba(X), failures, X.shape[0]


def predict_mert(paths_items: list[TestItem], cfg: dict, results_dir: Path, test_cache: Path, tag: str = ""):
    from .models.mlp import MlpClassifier

    model = MlpClassifier.load(results_dir / "models" / f"mert_mlp{tag}.pt")
    X, kept_ids, failures = _embed_items(paths_items, cfg, test_cache)
    if X.shape[0] == 0:
        raise SystemExit("no usable audio for this split")
    return model.predict_proba(X), failures, kept_ids


def write_markdown(result: dict, path: Path, title: str) -> None:
    from .metrics import EvalResult

    ev = EvalResult(
        labels=result["labels"],
        threshold=result["threshold"],
        macro_f1=result["macro_f1"],
        micro_f1=result["micro_f1"],
        macro_ap=result["macro_ap"],
        micro_ap=result["micro_ap"],
        per_label=result["per_label"],
        n_samples=result["n_samples"],
        n_empty_predictions=result["n_empty_predictions"],
        labels_per_track_true=result["labels_per_track_true"],
        labels_per_track_pred=result["labels_per_track_pred"],
    )
    text = f"# {title}\n\n"
    text += "```\n" + ev.markdown_table() + "\n```\n\n"
    text += (
        f"- empty predictions: {result['n_empty_predictions']} / {result['n_samples']}\n"
        f"- labels per track: truth {result['labels_per_track_true']:.2f}, "
        f"predicted {result['labels_per_track_pred']:.2f}\n"
        f"- thresholds: {result['threshold']}\n"
    )
    if result.get("excluded_items"):
        text += f"- excluded (unconfirmed annotations): {len(result['excluded_items'])}\n"
    path.write_text(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a model on validation or the curated test set.")
    ap.add_argument("--model", choices=["baseline", "mert_mlp"], required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    ap.add_argument("--pool", type=Path, default=Path("data/processed/pool.csv"))
    ap.add_argument("--splits", type=Path, default=Path("data/processed/splits.json"))
    ap.add_argument("--manifest", type=Path, default=Path("data/test/manifest.csv"))
    ap.add_argument("--embedding-file", default="mert_embeddings.npz")
    ap.add_argument("--limit-ids", type=Path, default=None, help="restrict to the same track ids used in training")
    ap.add_argument("--tag", default="", help="suffix of the trained artifact/result files, e.g. '_balanced'")
    ap.add_argument("--test-audio-root", type=Path, default=Path("data/test"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--report-dir", type=Path, default=Path("reports"))
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    L.check_label_config(cfg["labels"]["names"])
    thresholds, thr_info = stored_thresholds(args.model, args.results_dir, args.tag)

    test_fingerprint = None
    test_artists = None
    if args.split == "val":
        from .data.splits import load as load_split

        split = load_split(args.splits)
        rows = load_pool_rows(args.pool)
        by_id = {row["track_id"]: row for row in rows}
        audio_dir = Path(cfg["paths"]["audio_dir"])
        val_rows = [by_id[t] for t in split.val_ids if t in by_id]
        if args.limit_ids:
            allowed = {int(line) for line in Path(args.limit_ids).read_text().split() if line.strip().isdigit()}
            val_rows = [row for row in val_rows if row["track_id"] in allowed]
        paths = [(audio_dir / row["audio_relpath"], 0.0) for row in val_rows]
        y_true = align_labels(rows, [row["track_id"] for row in val_rows])
        track_ids = [row["track_id"] for row in val_rows]
        excluded: list[str] = []
        if args.model == "baseline":
            scores, failures, _ = predict_baseline(
                paths,
                cfg,
                args.results_dir,
                cache_path=args.results_dir / "cache" / "mfcc_val.npz",
                expected_ids=[row["track_id"] for row in val_rows],
                tag=args.tag,
            )
        else:
            # Reuse the cached training embeddings: re-running the encoder on the
            # validation split would cost an hour for values we already have.
            from .models.mlp import MlpClassifier

            cache = args.results_dir / "cache" / args.embedding_file
            if not cache.exists():
                raise SystemExit(f"missing embeddings cache {cache}; run `python -m src.features.mert` first")
            blob = np.load(cache, allow_pickle=True)
            emb = {int(t): blob["X"][i] for i, t in enumerate(blob["track_ids"])}
            present = [row for row in val_rows if row["track_id"] in emb]
            missing = len(val_rows) - len(present)
            if missing:
                print(f"warning: {missing}/{len(val_rows)} validation tracks have no cached embedding")
            if not present:
                raise SystemExit("no validation track has a cached embedding")
            model = MlpClassifier.load(args.results_dir / "models" / f"mert_mlp{args.tag}.pt")
            X_val = np.vstack([emb[row["track_id"]] for row in present])
            scores = model.predict_proba(X_val)
            track_ids = [row["track_id"] for row in present]
            failures = [{"missing_embedding": missing}] if missing else []
            y_true = align_labels(rows, track_ids)
    else:
        items = load_manifest(args.manifest, audio_root=args.test_audio_root)
        usable = [item for item in items if item.is_confirmed]
        excluded = [item.track_id for item in items if not item.is_confirmed]
        if not usable:
            raise SystemExit(
                "no confirmed test items with audio; fill data/test/manifest.csv first "
                "(see `python -m src.data.testset --template ...`)"
            )
        invalid = [item.track_id for item in usable if not item.labels or not item.audio_exists]
        if invalid:
            raise SystemExit(f"confirmed test items missing audio or labels: {', '.join(invalid)}")
        fingerprint = hashlib.sha256(args.manifest.read_bytes())
        for item in usable:
            with item.audio_path.open("rb") as audio:
                fingerprint.update(hashlib.file_digest(audio, "sha256").digest())
        test_fingerprint = fingerprint.hexdigest()
        y_true = np.asarray([L.encode([L.FMA_GENRE_IDS[name] for name in item.labels]) for item in usable], dtype=np.int8)
        track_ids = [item.track_id for item in usable]
        test_artists = [item.artist.casefold() for item in usable]
        if args.model == "baseline":
            scores, failures, _ = predict_baseline(
                [(item.audio_path, 0.0) for item in usable],
                cfg,
                args.results_dir,
                tag=args.tag,
            )
        else:
            audio_config = json.dumps(cfg["audio"], sort_keys=True).encode()
            cache_key = hashlib.sha256(fingerprint.digest() + audio_config).hexdigest()
            scores, failures, embedded_ids = predict_mert(
                usable, cfg, args.results_dir,
                args.results_dir / "cache" / f"mert_test_{cache_key}.npz",
                tag=args.tag,
            )
            if embedded_ids != track_ids and not failures:
                raise SystemExit("MERT returned test tracks in a different order")
        if failures or len(scores) != len(usable):
            raise SystemExit(f"test evaluation requires scores for every confirmed track; failures: {failures}")

    result = compute_metrics(y_true, scores, thresholds, list(L.LABELS)).to_dict()
    result.update(
        {
            "model": args.model,
            "split": args.split,
            "threshold_info": thr_info,
            "failures": failures,
            "excluded_items": excluded,
            "track_ids": [str(t) for t in track_ids],
            "scores": np.round(scores, 6).tolist(),
        }
    )
    if test_fingerprint is not None:
        result["test_fingerprint"] = test_fingerprint

    out = args.results_dir / f"{args.model}{args.tag}_{args.split}_eval.json"
    args.results_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    write_markdown(
        result, args.report_dir / f"{args.model}_{args.split}_eval.md", f"{args.model} on {args.split}"
    )
    print(f"{args.model} / {args.split}: macro F1 {result['macro_f1']:.4f} | micro F1 {result['micro_f1']:.4f} "
          f"| n={result['n_samples']} | empty preds {result['n_empty_predictions']}")
    print(f"wrote {out}")

    # comparison table once both models exist for the same split and the same tracks
    other = "mert_mlp" if args.model == "baseline" else "baseline"
    other_path = args.results_dir / f"{other}_{args.split}_eval.json"
    if other_path.exists():
        mine = {"track_ids": [str(t) for t in track_ids], "scores": np.asarray(scores), "threshold": thresholds}
        theirs = _prediction_block(other_path)
        if (theirs is not None and theirs["track_ids"] == mine["track_ids"]
                and theirs["test_fingerprint"] == test_fingerprint):
            a, b = (theirs, mine) if other == "baseline" else (mine, theirs)
            boot = paired_bootstrap_macro_f1(
                y_true, a["scores"], b["scores"], a["threshold"], b["threshold"], groups=test_artists
            )
            boot["track_level_bootstrap"] = paired_bootstrap(
                y_true, a["scores"], b["scores"], a["threshold"], b["threshold"]
            )
            (args.report_dir / f"comparison_{args.split}.json").write_text(json.dumps(boot, indent=2) + "\n")
            print(
                f"paired bootstrap (baseline -> mert_mlp): delta {boot['difference']:+.4f} "
                f"[{boot['ci95_low']:+.4f}, {boot['ci95_high']:+.4f}], p={boot['p_value']:.3f}"
            )
        else:
            print(f"comparison skipped: {other} was not evaluated on the same tracks")
    return 0


def _prediction_block(path: Path) -> dict | None:
    """Track ids + scores + thresholds from either train or evaluate output."""
    if not path.exists():
        return None
    blob = json.loads(path.read_text())
    if "scores" in blob and "track_ids" in blob:
        return {
            "track_ids": [str(t) for t in blob["track_ids"]],
            "scores": np.asarray(blob["scores"], dtype=float),
            "threshold": blob["threshold"],
            "test_fingerprint": blob.get("test_fingerprint"),
        }
    preds = blob.get("predictions")
    if preds:
        return {
            "test_fingerprint": None,
            "track_ids": [str(t) for t in preds["track_ids"]],
            "scores": np.asarray(preds["scores"], dtype=float),
            "threshold": blob["thresholds"],
        }
    return None


if __name__ == "__main__":
    raise SystemExit(main())
