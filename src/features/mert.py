"""Frozen MERT-v1-95M embedding extraction.

Interface notes (checked against the model card, not assumed):

* MERT-v1-95M is a **remote-code** model: it ships `modeling_MERT.py` and
  `configuration_MERT.py`, and the card loads it with
  ``AutoModel.from_pretrained(..., trust_remote_code=True)``.  It is *not* a
  native `transformers` architecture, so `from transformers import MERTModel`
  fails on both transformers 4.x and 5.x.
* Sampling rate is 24 kHz; the feature rate is 75 Hz; 12 transformer layers of
  width 768; ``output_hidden_states=True`` returns 13 tensors (embeddings + 12).
* Pretraining context is 5 s, so a 30 s clip is split into windows, each window
  is embedded, and the window embeddings are mean-pooled.  This also caps memory:
  a 30 s forward pass is unnecessary and quadratic in attention cost.

The encoder is frozen (``eval()`` + ``requires_grad_(False)`` + ``no_grad``) and
every track's embedding is cached to a single ``.npz``; recomputing embeddings
per epoch would be the difference between seconds and hours per epoch.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

MODEL_ID = "m-a-p/MERT-v1-95M"


@dataclass(slots=True)
class MertConfig:
    model_id: str = MODEL_ID
    sample_rate: int = 24000
    clip_seconds: float = 30.0
    window_seconds: float = 10.0
    batch_size: int = 4
    layer: str = "last"  # "last", "mean", or an int index into hidden_states
    layers: tuple[int, ...] = (4, 7, 10, 12)  # used when layer == "mean"
    device: str = "cpu"
    tracks_per_batch: int = 4  # clips pooled into one forward pass (3 windows each)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["layers"] = list(self.layers)
        data["note"] = (
            "frozen encoder; 30 s clip split into windows, window embeddings mean-pooled; "
            "hidden_states index 0 is the conv feature output, 1..12 are transformer layers"
        )
        return data


def load_encoder(cfg: MertConfig):
    """Return ``(model, feature_extractor)``; frozen, eval mode, on CPU/GPU."""
    import torch
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    model = AutoModel.from_pretrained(cfg.model_id, trust_remote_code=True)
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(cfg.model_id, trust_remote_code=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    model.to(cfg.device)
    return model, feature_extractor


def _aggregate_layers(hidden_states, cfg: MertConfig) -> np.ndarray:
    """Aggregate the 13 hidden-state tensors into one (time, dim) array."""
    if cfg.layer == "last":
        stacked = hidden_states[-1]
    elif cfg.layer == "mean":
        selected = [hidden_states[i] for i in cfg.layers if i < len(hidden_states)]
        if not selected:
            raise ValueError(f"none of layers {cfg.layers} exist in {len(hidden_states)} hidden states")
        stacked = sum(selected) / len(selected)
    else:
        index = int(cfg.layer)
        if index >= len(hidden_states):
            raise ValueError(f"layer {index} out of range ({len(hidden_states)} hidden states)")
        stacked = hidden_states[index]
    # (1, time, dim) -> (time, dim)
    return stacked.squeeze(0).detach().cpu().float().numpy()


def embed_windows(windows: list[np.ndarray], model, feature_extractor, cfg: MertConfig) -> np.ndarray:
    """Embed each window; returns ``(n_windows, dim)`` after time pooling."""
    import torch

    vectors = []
    for start in range(0, len(windows), cfg.batch_size):
        batch = windows[start : start + cfg.batch_size]
        inputs = feature_extractor(
            batch, sampling_rate=cfg.sample_rate, return_tensors="pt", padding=True
        )
        inputs = {k: v.to(cfg.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        hidden = _aggregate_layers(outputs.hidden_states, cfg)  # (batch*time, dim) only when b=1
        if len(batch) == 1:
            vectors.append(hidden.mean(axis=0))
        else:
            # Batched inputs are padded to the same length, so split back per window.
            time_steps = _infer_time_steps(outputs.hidden_states[-1].shape, len(batch))
            stacked = hidden.reshape(len(batch), time_steps, -1)
            vectors.extend(stacked.mean(axis=1))
    return np.vstack(vectors).astype(np.float32)


def _infer_time_steps(shape, batch_size: int) -> int:
    """Hidden-state shape is (batch, time, dim) with batch padded."""
    if len(shape) != 3 or shape[0] != batch_size:
        raise RuntimeError(f"unexpected hidden-state shape {tuple(shape)} for batch {batch_size}")
    return int(shape[1])


def embed_clip(y: np.ndarray, model, feature_extractor, cfg: MertConfig) -> np.ndarray:
    """Embed one fixed-length clip: window -> mean over time -> mean over windows."""
    from ..data.preprocessing import windows as split_windows

    win_list = [window for _, window in split_windows(y, cfg.sample_rate, cfg.window_seconds)]
    per_window = embed_windows(win_list, model, feature_extractor, cfg)
    return per_window.mean(axis=0).astype(np.float32)


def embed_tracks(
    clips: list[np.ndarray],
    model,
    feature_extractor,
    cfg: MertConfig,
) -> list[np.ndarray]:
    """Embed several clips in one forward pass by pooling their windows together.

    All windows have the same length, so padding never happens and the result is
    identical to embedding each clip separately; batching across tracks just keeps
    the CPU matrix multiplies wide enough to be efficient.
    """
    from ..data.preprocessing import windows as split_windows

    per_clip: list[list[int]] = []
    flat: list[np.ndarray] = []
    for clip in clips:
        win_list = [window for _, window in split_windows(clip, cfg.sample_rate, cfg.window_seconds)]
        per_clip.append(list(range(len(flat), len(flat) + len(win_list))))
        flat.extend(win_list)

    vectors = embed_windows(flat, model, feature_extractor, cfg)
    return [vectors[idx].mean(axis=0) for idx in per_clip]


def extract_all(
    rows: list[dict],
    *,
    audio_dir: Path,
    cfg: MertConfig,
    out_path: Path,
    limit: int = 0,
    save_every: int = 200,
) -> dict:
    """Embed every pool track and cache the matrix; resumable across restarts."""
    from tqdm import tqdm

    from ..data.preprocessing import AudioConfig, AudioError, extract_clip

    out_path.parent.mkdir(parents=True, exist_ok=True)
    model, feature_extractor = load_encoder(cfg)
    audio_cfg = AudioConfig(sample_rate=cfg.sample_rate, clip_seconds=cfg.clip_seconds)

    done: dict[int, np.ndarray] = {}
    if out_path.exists():
        blob = np.load(out_path, allow_pickle=True)
        if "meta" in blob:
            _check_cache_compatible(json.loads(str(blob["meta"])).get("config", {}), cfg, out_path)
        ids = [int(t) for t in blob["track_ids"]]
        done = {tid: blob["X"][i] for i, tid in enumerate(ids)}
        print(f"resuming: {len(done)} embeddings already cached")

    todo = [row for row in rows if row["track_id"] not in done]
    if limit:
        todo = todo[:limit]

    failures: list[dict] = []
    group_size = max(1, cfg.tracks_per_batch)
    for start in tqdm(range(0, len(todo), group_size), desc="MERT", unit="batch"):
        batch = todo[start : start + group_size]
        clips, batch_rows = [], []
        for row in batch:
            path = audio_dir / row["audio_relpath"]
            try:
                clip, _ = extract_clip(path, audio_cfg)
            except (AudioError, RuntimeError) as exc:
                failures.append({"track_id": row["track_id"], "path": str(path), "error": str(exc)})
                continue
            clips.append(clip)
            batch_rows.append(row)
        if not clips:
            continue
        try:
            embeddings = embed_tracks(clips, model, feature_extractor, cfg)
        except RuntimeError as exc:
            for row in batch_rows:
                failures.append({"track_id": row["track_id"], "error": f"batched forward failed: {exc}"})
            continue
        for row, embedding in zip(batch_rows, embeddings):
            done[row["track_id"]] = embedding
        if (start // group_size + 1) % max(1, save_every // group_size) == 0:
            _save(out_path, done, cfg, failures)
            print(f"  checkpoint: {len(done)} embeddings cached", flush=True)

    _save(out_path, done, cfg, failures)
    return {"n_embedded": len(done), "n_failed": len(failures), "failures": failures}


CACHE_KEYS = ("model_id", "sample_rate", "clip_seconds", "window_seconds", "layer", "layers")


def _check_cache_compatible(cached: dict, cfg: MertConfig, path: Path) -> None:
    """Refuse to append to a cache produced by a different embedding setup."""
    mismatch = {
        key: (cached.get(key), cfg.to_dict().get(key))
        for key in CACHE_KEYS
        if key in cached and cached[key] != cfg.to_dict().get(key)
    }
    if mismatch:
        raise SystemExit(
            f"refusing to mix embeddings: {path} was built with different settings {mismatch}; "
            "delete it or pass a different --out"
        )


def _save(out_path: Path, done: dict[int, np.ndarray], cfg: MertConfig, failures: list[dict]) -> None:
    ids = sorted(done)
    if not ids:
        return
    np.savez_compressed(
        out_path,
        X=np.vstack([done[t] for t in ids]).astype(np.float32),
        track_ids=np.asarray(ids),
        meta=json.dumps(
            {
                "config": cfg.to_dict(),
                "dim": int(done[ids[0]].shape[0]),
                "n_embeddings": len(ids),
                "n_failures": len(failures),
            }
        ),
    )


def merge_shards(cache_dir: Path, shards: int, out_path: Path | None = None) -> int:
    """Union the per-shard caches into ``results/cache/mert_embeddings.npz``."""
    merged: dict[int, np.ndarray] = {}
    meta: dict = {}
    for shard in range(shards):
        path = cache_dir / f"mert_embeddings_shard{shard}of{shards}.npz"
        if not path.exists():
            print(f"missing shard cache {path}", file=sys.stderr)
            return 1
        blob = np.load(path, allow_pickle=True)
        ids = [int(t) for t in blob["track_ids"]]
        for i, track_id in enumerate(ids):
            merged[track_id] = blob["X"][i]
        if not meta and "meta" in blob:
            meta = json.loads(str(blob["meta"]))
    target = out_path or cache_dir / "mert_embeddings.npz"
    ids = sorted(merged)
    np.savez_compressed(
        target,
        X=np.vstack([merged[t] for t in ids]).astype(np.float32),
        track_ids=np.asarray(ids),
        meta=json.dumps({**meta, "n_embeddings": len(ids)}),
    )
    print(f"merged {len(ids)} embeddings from {shards} shards -> {target}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract and cache frozen MERT-v1-95M embeddings.")
    ap.add_argument("--pool", type=Path, default=Path("data/processed/pool.csv"))
    ap.add_argument("--audio-dir", type=Path, default=Path("data/raw/fma_medium"))
    ap.add_argument("--out", type=Path, default=None, help="default depends on --shards")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1, help="split the pool into N parallel shards")
    ap.add_argument("--shard", type=int, default=0, help="which shard this process handles (0-based)")
    ap.add_argument("--merge", action="store_true", help="merge shard caches into one .npz")
    ap.add_argument("--merge-dir", type=Path, default=Path("results/cache"))
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = leave default)")
    ap.add_argument("--window-seconds", type=float, default=10.0)
    ap.add_argument("--batch-size", type=int, default=8, help="windows per forward pass")
    ap.add_argument("--tracks-per-batch", type=int, default=4, help="clips pooled into one forward pass")
    ap.add_argument("--layer", default="last", help="'last', 'mean', or an integer layer index")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    import csv

    with args.pool.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row["track_id"] = int(row["track_id"])

    if args.merge:
        return merge_shards(args.merge_dir, args.shards)

    if args.shards < 1 or not 0 <= args.shard < args.shards:
        print("--shard must satisfy 0 <= shard < shards", file=sys.stderr)
        return 1

    on_disk = [row for row in rows if (args.audio_dir / row["audio_relpath"]).exists()]
    if not on_disk:
        print("no audio on disk yet; run src.data.download first", file=sys.stderr)
        return 1
    if args.shards > 1:
        on_disk = [row for row in on_disk if row["track_id"] % args.shards == args.shard]
    print(f"shard {args.shard}/{args.shards}: {len(on_disk)} tracks with audio on disk")

    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
        # Without this, torch keeps a second (inter-op) pool sized to the machine and
        # two extraction processes end up with 40+ threads fighting over 22 cores.
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    out_path = args.out or (
        Path("results/cache/mert_embeddings.npz")
        if args.shards == 1
        else Path(f"results/cache/mert_embeddings_shard{args.shard}of{args.shards}.npz")
    )
    cfg = MertConfig(
        window_seconds=args.window_seconds,
        batch_size=args.batch_size,
        layer=args.layer,
        device=args.device,
        tracks_per_batch=args.tracks_per_batch,
    )
    stats = extract_all(on_disk, audio_dir=args.audio_dir, cfg=cfg, out_path=out_path, limit=args.limit)
    print(json.dumps({k: v for k, v in stats.items() if k != "failures"}, indent=2))
    if stats["failures"]:
        print(f"{stats['n_failed']} tracks failed:", file=sys.stderr)
        for failure in stats["failures"][:5]:
            print(f"  {failure['track_id']}: {failure['error']}", file=sys.stderr)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
