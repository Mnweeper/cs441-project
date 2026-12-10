"""Train either the MFCC baseline or the frozen-MERT MLP and evaluate on validation.

    python -m src.train --model baseline
    python -m src.train --model mert_mlp
    python -m src.train --model baseline --smoke     # 40 tracks, no caching

Split discipline: the validation split is used for early stopping, model
selection, and threshold tuning.  The curated test set is *never* touched here.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data import labels as L
from .data.splits import load as load_split
from .metrics import compute_metrics, select_global_threshold, select_per_class_thresholds


def load_config(path: Path) -> dict:
    import yaml

    with path.open() as fh:
        return yaml.safe_load(fh)


def load_pool_rows(pool_csv: Path) -> list[dict]:
    with pool_csv.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row["track_id"] = int(row["track_id"])
        row["artist_id"] = int(row["artist_id"])
        row["labels"] = row["labels"].split("|") if row["labels"] else []
    return rows


def label_matrix(rows: list[dict]) -> np.ndarray:
    return np.asarray([L.encode([L.FMA_GENRE_IDS[label] for label in row["labels"]]) for row in rows], dtype=np.int8)


def select_rows(rows: list[dict], track_ids: set[int]) -> list[dict]:
    selected = [row for row in rows if row["track_id"] in track_ids]
    if not selected:
        raise SystemExit("no tracks selected; check the split manifest and the pool")
    return selected


def _feature_cache_path(cache_dir: Path, name: str) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / name


def _mfcc_worker(payload: tuple[str, float, dict]) -> tuple[int, np.ndarray | None, str | None]:
    """Process-pool worker: extract one file's MFCC features.

    Defined at module level so it is picklable; librosa/numba initialise per worker
    process, which is much faster than reusing one process for ~5k files.
    """
    path, offset, payload_cfg = payload
    from .data.preprocessing import AudioError
    from .features.mfcc import MfccConfig, features_from_file

    cfg_dict = dict(payload_cfg)
    track_id = int(cfg_dict.pop("_track_id", -1))
    try:
        vector, _ = features_from_file(path, MfccConfig(**cfg_dict), offset=offset)
        return track_id, vector, None
    except (AudioError, ValueError) as exc:
        return track_id, None, str(exc)


def mfcc_features(
    rows: list[dict],
    *,
    audio_dir: Path,
    cfg,
    cache_path: Path,
    force: bool = False,
    workers: int = 1,
) -> tuple[np.ndarray, list[int], list[dict]]:
    """Extract (or load) MFCC features for ``rows``; returns X, track_ids, failures."""
    from tqdm import tqdm

    from .data.preprocessing import AudioError
    from .features.mfcc import features_from_file

    if cache_path.exists() and not force:
        blob = np.load(cache_path, allow_pickle=True)
        cached_ids = [int(t) for t in blob["track_ids"]]
        requested = [int(t) for t in blob["requested_ids"]] if "requested_ids" in blob else None
        # A cache is valid if it was built for exactly these tracks; a few tracks
        # legitimately fail to decode, so compare against the request, not the result.
        if requested == [row["track_id"] for row in rows] or cached_ids == [row["track_id"] for row in rows]:
            return blob["X"], cached_ids, list(blob["failures"]) if "failures" in blob else []

    X, track_ids, failures = [], [], []

    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        import dataclasses

        base = dataclasses.asdict(cfg)
        payloads = []
        for row in rows:
            entry = dict(base)
            entry["_track_id"] = row["track_id"]
            payloads.append((str(audio_dir / row["audio_relpath"]), 0.0, entry))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for track_id, vector, error in tqdm(
                pool.map(_mfcc_worker, payloads), total=len(payloads), desc="MFCC", unit="track", leave=False
            ):
                if vector is None:
                    failures.append({"track_id": track_id, "error": error})
                    continue
                X.append(vector)
                track_ids.append(track_id)
    else:
        for row in tqdm(rows, desc="MFCC", unit="track", leave=False):
            path = audio_dir / row["audio_relpath"]
            try:
                vector, provenance = features_from_file(path, cfg)
            except AudioError as exc:
                failures.append({"track_id": row["track_id"], "path": str(path), "error": str(exc)})
                continue
            X.append(vector)
            track_ids.append(row["track_id"])
            if provenance.get("padded_or_truncated"):
                # Not an error, but worth counting: looping a 12 s clip 2.5x changes its statistics.
                failures.append({"track_id": row["track_id"], "warning": "padded_or_truncated"})
    if not X:
        raise SystemExit("every audio file failed; check data/raw and the audio index")
    X_arr = np.vstack(X)
    np.savez_compressed(
        cache_path,
        X=X_arr,
        track_ids=np.asarray(track_ids),
        requested_ids=np.asarray([row["track_id"] for row in rows]),
        failures=np.asarray(failures, dtype=object),
    )
    return X_arr, track_ids, failures


def align_labels(rows: list[dict], track_ids: list[int]) -> np.ndarray:
    by_id = {row["track_id"]: row for row in rows}
    return label_matrix([by_id[tid] for tid in track_ids])


def choose_thresholds(mode: str, Y_val: np.ndarray, scores: np.ndarray, thresholds_cfg: dict) -> tuple:
    """Return (thresholds, info) using validation data only."""
    if mode == "fixed":
        return float(thresholds_cfg.get("fixed_value", 0.5)), {"mode": "fixed"}
    if mode == "val_global":
        grid = tuple(thresholds_cfg.get("tune_grid", [0.05, 0.95, 0.01]))
        thr, f1 = select_global_threshold(Y_val, scores, grid=grid)
        return thr, {"mode": "val_global", "val_macro_f1_at_threshold": f1}
    if mode == "val_per_class":
        grid = tuple(thresholds_cfg.get("tune_grid", [0.05, 0.95, 0.01]))
        thr = select_per_class_thresholds(Y_val, scores, grid=grid)
        return thr, {"mode": "val_per_class"}
    raise SystemExit(f"unknown threshold mode {mode!r}")


def train_baseline(args, cfg: dict, rows: list[dict], split, out_dir: Path) -> dict:
    from .features.mfcc import MfccConfig
    from .models.baseline import BaselineConfig, MfccBaseline

    mfcc_cfg = MfccConfig(
        sample_rate=cfg["audio"]["mfcc_sample_rate"],
        n_mfcc=cfg["baseline"]["n_mfcc"],
        clip_seconds=cfg["audio"]["clip_seconds"],
    )
    train_rows = select_rows(rows, set(split.train_ids))
    val_rows = select_rows(rows, set(split.val_ids))
    audio_dir = Path(cfg["paths"]["audio_dir"])
    cache_dir = Path(cfg["paths"]["results_dir"]) / "cache"

    X_train, ids_train, fail_train = mfcc_features(
        train_rows,
        audio_dir=audio_dir,
        cfg=mfcc_cfg,
        cache_path=_feature_cache_path(cache_dir, "mfcc_train.npz"),
        force=args.force,
        workers=args.workers,
    )
    X_val, ids_val, fail_val = mfcc_features(
        val_rows,
        audio_dir=audio_dir,
        cfg=mfcc_cfg,
        cache_path=_feature_cache_path(cache_dir, "mfcc_val.npz"),
        force=args.force,
        workers=args.workers,
    )
    Y_train = align_labels(rows, ids_train)
    Y_val = align_labels(rows, ids_val)

    baseline_cfg = BaselineConfig(
        C=float(args.C) if args.C is not None else float(cfg["baseline"]["C"]),
        class_weight=args.class_weight if args.class_weight is not None else cfg["baseline"].get("class_weight"),
    )
    model = MfccBaseline(baseline_cfg, list(L.LABELS)).fit(X_train, Y_train)
    scores = model.predict_proba(X_val)

    thresholds, thr_info = choose_thresholds(args.threshold_mode, Y_val, scores, cfg["thresholds"])
    fixed_eval = compute_metrics(Y_val, scores, 0.5, list(L.LABELS))
    tuned_eval = compute_metrics(Y_val, scores, thresholds, list(L.LABELS))

    model_path = out_dir / "models" / f"baseline{args.tag}.pkl"
    model.save(model_path)
    (out_dir / "models" / f"baseline{args.tag}_feature_config.json").write_text(
        json.dumps({"mfcc": mfcc_cfg.to_dict(), "scaler": "StandardScaler fitted on train split"}, indent=2) + "\n"
    )

    return {
        "model": "baseline_mfcc_lr",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": int(cfg["project"]["seed"]),
        "n_train": int(len(ids_train)),
        "n_val": int(len(ids_val)),
        "audio_failures": {"train": fail_train, "val": fail_val},
        "feature_dim": int(X_train.shape[1]),
        "config": {
            "baseline": baseline_cfg.to_dict(),
            "mfcc": mfcc_cfg.to_dict(),
            "split": {"seed": split.seed, "val_fraction": split.val_fraction},
        },
        "degenerate_labels": model.degenerate,
        "n_train_positives": model.n_train_positives,
        "thresholds": thresholds,
        "threshold_info": thr_info,
        "val_fixed_0.5": fixed_eval.to_dict(),
        "val_selected": tuned_eval.to_dict(),
        "artifacts": {"model": str(model_path)},
        "predictions": {"track_ids": ids_val, "scores": np.round(scores, 6).tolist()},
    }


def train_mert_mlp(args, cfg: dict, rows: list[dict], split, out_dir: Path) -> dict:
    from .models.mlp import MlpConfig, train_mlp

    cache = Path(cfg["paths"]["results_dir"]) / "cache" / args.embedding_file
    if not cache.exists():
        raise SystemExit(f"missing embeddings cache {cache}; run `python -m src.features.mert` first")
    blob = np.load(cache, allow_pickle=True)
    emb_ids = [int(t) for t in blob["track_ids"]]
    X_all = blob["X"]
    if "labels_meta" in blob:
        meta = json.loads(str(blob["labels_meta"]))
    else:
        meta = {}
    emb_by_id = {tid: X_all[i] for i, tid in enumerate(emb_ids)}

    train_rows = select_rows(rows, set(split.train_ids))
    val_rows = select_rows(rows, set(split.val_ids))
    missing = [r["track_id"] for r in train_rows + val_rows if r["track_id"] not in emb_by_id]
    if missing:
        print(f"warning: {len(missing)} tracks have no cached embedding and are skipped", file=sys.stderr)
    train_rows = [r for r in train_rows if r["track_id"] in emb_by_id]
    val_rows = [r for r in val_rows if r["track_id"] in emb_by_id]

    ids_train = [r["track_id"] for r in train_rows]
    ids_val = [r["track_id"] for r in val_rows]
    X_train = np.vstack([emb_by_id[t] for t in ids_train])
    X_val = np.vstack([emb_by_id[t] for t in ids_val])
    Y_train = align_labels(rows, ids_train)
    Y_val = align_labels(rows, ids_val)

    mlp_cfg = MlpConfig(
        hidden_dim=int(cfg["mlp"]["hidden_dim"]),
        dropout=float(cfg["mlp"]["dropout"]),
        lr=float(cfg["mlp"]["lr"]),
        batch_size=int(cfg["mlp"]["batch_size"]),
        max_epochs=int(cfg["mlp"]["max_epochs"]),
        early_stop_patience=int(cfg["mlp"]["early_stop_patience"]),
        weight_decay=float(cfg["mlp"]["weight_decay"]),
        selection_metric=str(cfg["mlp"].get("selection_metric", "macro_f1")),
        pos_weight=float(cfg["mlp"].get("pos_weight", 0.0)),
    )
    model, history, best_epoch = train_mlp(
        X_train,
        Y_train,
        X_val,
        Y_val,
        cfg=mlp_cfg,
        n_labels=len(L.LABELS),
        seed=int(cfg["project"]["seed"]),
    )
    scores = model.predict_proba(X_val)
    thresholds, thr_info = choose_thresholds(args.threshold_mode, Y_val, scores, cfg["thresholds"])
    fixed_eval = compute_metrics(Y_val, scores, 0.5, list(L.LABELS))
    tuned_eval = compute_metrics(Y_val, scores, thresholds, list(L.LABELS))

    model_path = out_dir / "models" / f"mert_mlp{args.tag}.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)

    return {
        "model": "mert_mlp",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": int(cfg["project"]["seed"]),
        "n_train": len(ids_train),
        "n_val": len(ids_val),
        "skipped_no_embedding": missing,
        "embedding": {"file": str(cache), "dim": int(X_train.shape[1]), **meta},
        "config": {"mlp": mlp_cfg.to_dict(), "split": {"seed": split.seed, "val_fraction": split.val_fraction}},
        "best_epoch": best_epoch,
        "history": history,
        "thresholds": thresholds,
        "threshold_info": thr_info,
        "val_fixed_0.5": fixed_eval.to_dict(),
        "val_selected": tuned_eval.to_dict(),
        "artifacts": {"model": str(model_path)},
        "predictions": {"track_ids": ids_val, "scores": np.round(scores, 6).tolist()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train a rock-subgenre multi-label model.")
    ap.add_argument("--model", choices=["baseline", "mert_mlp"], required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    ap.add_argument("--pool", type=Path, default=Path("data/processed/pool.csv"))
    ap.add_argument("--splits", type=Path, default=Path("data/processed/splits.json"))
    ap.add_argument("--threshold-mode", choices=["fixed", "val_global", "val_per_class"], default=None)
    ap.add_argument("--embedding-file", default="mert_embeddings.npz")
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--force", action="store_true", help="recompute feature caches")
    ap.add_argument("--workers", type=int, default=8, help="processes for MFCC extraction")
    ap.add_argument("--class-weight", default=None, help="baseline logistic regression class_weight (e.g. balanced)")
    ap.add_argument("--C", type=float, default=None, help="baseline logistic regression inverse regularisation")
    ap.add_argument("--tag", default="", help="suffix for the result file, e.g. '_balanced'")
    ap.add_argument("--limit-ids", type=Path, default=None, help="only use the track ids listed in this file")
    ap.add_argument("--smoke", action="store_true", help="tiny run to validate the plumbing")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    L.check_label_config(cfg["labels"]["names"])
    args.threshold_mode = args.threshold_mode or cfg["thresholds"]["mode"]

    rows = load_pool_rows(args.pool)
    split = load_split(args.splits)

    if args.limit_ids:
        # Restrict both models to the same track ids, so a comparison is never
        # confounded by "one model saw more data".
        allowed = set()
        for line in Path(args.limit_ids).read_text().split():
            if line.strip().isdigit():
                allowed.add(int(line.strip()))
        if not allowed:
            raise SystemExit(f"no track ids found in {args.limit_ids}")
        rows = [row for row in rows if row["track_id"] in allowed]
        split.train_ids = [t for t in split.train_ids if t in allowed]
        split.val_ids = [t for t in split.val_ids if t in allowed]
        print(f"restricted to {len(rows)} pool tracks from {args.limit_ids}")
    if args.smoke:
        # Only use tracks whose audio is actually on disk, so the smoke run works
        # while the download is still in progress.
        audio_dir = Path(cfg["paths"]["audio_dir"])
        on_disk = {row["track_id"] for row in rows if (audio_dir / row["audio_relpath"]).exists()}
        split.train_ids = [t for t in split.train_ids if t in on_disk][:40]
        split.val_ids = [t for t in split.val_ids if t in on_disk][:15]
        if len(split.train_ids) < 10 or len(split.val_ids) < 5:
            raise SystemExit(
                f"smoke run needs >=10 train and >=5 val tracks with audio on disk; "
                f"found {len(split.train_ids)}/{len(split.val_ids)} (download still running?)"
            )
        args.out_dir = args.out_dir / "smoke"
        print(f"smoke run: {len(split.train_ids)} train / {len(split.val_ids)} val tracks with audio")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.model == "baseline":
        result = train_baseline(args, cfg, rows, split, args.out_dir)
        out = args.out_dir / f"baseline{args.tag}_val.json"
    else:
        result = train_mert_mlp(args, cfg, rows, split, args.out_dir)
        out = args.out_dir / f"mert_mlp{args.tag}_val.json"

    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("model", "n_train", "n_val")}, indent=2))
    print(f"val macro F1 @0.5      : {result['val_fixed_0.5']['macro_f1']:.4f}")
    print(f"val macro F1 @selected : {result['val_selected']['macro_f1']:.4f} "
          f"(thresholds={result['thresholds']})")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
