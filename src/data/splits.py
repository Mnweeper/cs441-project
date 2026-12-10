"""Artist-disjoint train/validation split.

Requirements (see prompt.md §3.3):
  * the same artist never appears in both splits;
  * every clip of a track stays in the same split;
  * deterministic (fixed seed), manifest saved;
  * grouped stratification is preferred, and class distributions are reported.

Because FMA labels are sparse and tied to artists, exact multi-label
stratification is impossible.  We do the next best thing: bucket artists by
their *rarest* label, then move ~20% of each bucket to validation.  A final
repair pass tops up any label that ended up with too few validation positives.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .labels import LABELS


@dataclass(slots=True)
class Split:
    seed: int
    val_fraction: float
    train_ids: list[int]
    val_ids: list[int]
    train_artists: list[int]
    val_artists: list[int]

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "val_fraction": self.val_fraction,
            "n_train_tracks": len(self.train_ids),
            "n_val_tracks": len(self.val_ids),
            "n_train_artists": len(self.train_artists),
            "n_val_artists": len(self.val_artists),
            "train": self.train_ids,
            "val": self.val_ids,
            "artists": {"train": self.train_artists, "val": self.val_artists},
        }


def _artist_label_counts(pool: list) -> tuple[dict[int, Counter], Counter]:
    per_artist: dict[int, Counter] = defaultdict(Counter)
    global_counts: Counter = Counter()
    for row in pool:
        for label in row.labels:
            per_artist[row.artist_id][label] += 1
            global_counts[label] += 1
    return per_artist, global_counts


def artist_disjoint_split(
    pool: list,
    *,
    val_fraction: float = 0.2,
    seed: int = 441,
    min_val_positives: int = 12,
) -> Split:
    """Assign whole artists to train/validation.

    ``pool`` rows need ``track_id``, ``artist_id`` and ``labels`` attributes
    (see :class:`src.data.metadata.PoolTrack`).
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    per_artist, global_counts = _artist_label_counts(pool)
    tracks_per_artist = Counter(row.artist_id for row in pool)
    rarest = {label: global_counts[label] for label in LABELS}

    # Bucket artists by their rarest label so each bucket is stratified on the
    # label that is hardest to represent.
    buckets: dict[str, list[int]] = defaultdict(list)
    for artist_id, counts in per_artist.items():
        primary = min(counts, key=lambda label: (rarest.get(label, 0), label))
        buckets[primary].append(artist_id)

    rng = random.Random(seed)
    val_artists: list[int] = []
    train_artists: list[int] = []
    for label in sorted(buckets):
        artists = sorted(buckets[label])
        rng.shuffle(artists)
        n_val = max(1, round(val_fraction * len(artists))) if len(artists) > 1 else 0
        val_artists.extend(artists[:n_val])
        train_artists.extend(artists[n_val:])

    def val_label_counts() -> Counter:
        counts: Counter = Counter()
        for artist_id in val_artists:
            counts.update(per_artist[artist_id])
        return counts

    # Repair pass: promote artists (fewest tracks first, to lose the least
    # training data) until every label has enough validation positives.
    for label in LABELS:
        while val_label_counts()[label] < min_val_positives:
            candidates = [a for a in train_artists if per_artist[a].get(label, 0) > 0]
            if not candidates:
                break
            promote = min(candidates, key=lambda a: (tracks_per_artist[a], a))
            train_artists.remove(promote)
            val_artists.append(promote)

    val_set, train_set = set(val_artists), set(train_artists)
    if val_set & train_set:
        raise AssertionError("artist leaked across splits")

    train_ids = sorted(row.track_id for row in pool if row.artist_id in train_set)
    val_ids = sorted(row.track_id for row in pool if row.artist_id in val_set)
    return Split(
        seed=seed,
        val_fraction=val_fraction,
        train_ids=train_ids,
        val_ids=val_ids,
        train_artists=sorted(train_set),
        val_artists=sorted(val_set),
    )


def summarize(pool: list, split: Split) -> dict[str, dict[str, int]]:
    """Per-label track and artist counts in each split (for reports and tests)."""
    train_ids, val_ids = set(split.train_ids), set(split.val_ids)
    out: dict[str, dict[str, int]] = {}
    for label in LABELS:
        train_tracks = sum(1 for row in pool if row.track_id in train_ids and label in row.labels)
        val_tracks = sum(1 for row in pool if row.track_id in val_ids and label in row.labels)
        train_artists = len({row.artist_id for row in pool if row.track_id in train_ids and label in row.labels})
        val_artists = len({row.artist_id for row in pool if row.track_id in val_ids and label in row.labels})
        out[label] = {
            "train_tracks": train_tracks,
            "val_tracks": val_tracks,
            "train_artists": train_artists,
            "val_artists": val_artists,
        }
    return out


def save(split: Split, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split.to_dict(), indent=2) + "\n")


def load(path: Path) -> Split:
    data = json.loads(path.read_text())
    return Split(
        seed=data["seed"],
        val_fraction=data["val_fraction"],
        train_ids=data["train"],
        val_ids=data["val"],
        train_artists=data["artists"]["train"],
        val_artists=data["artists"]["val"],
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build an artist-disjoint train/validation split.")
    ap.add_argument("--pool", type=Path, default=Path("data/processed/pool.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/splits.json"))
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=441)
    ap.add_argument("--min-val-positives", type=int, default=12)
    args = ap.parse_args(argv)

    if not args.pool.exists():
        print(f"missing {args.pool}; run `python -m src.data.metadata` first", file=sys.stderr)
        return 1

    import csv

    from .metadata import PoolTrack

    rows = []
    with args.pool.open(newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                PoolTrack(
                    track_id=int(row["track_id"]),
                    artist_id=int(row["artist_id"]),
                    subset=row["subset"],
                    genre_top=row["genre_top"],
                    labels=row["labels"].split("|") if row["labels"] else [],
                )
            )

    split = artist_disjoint_split(
        rows, val_fraction=args.val_fraction, seed=args.seed, min_val_positives=args.min_val_positives
    )
    save(split, args.out)

    stats = summarize(rows, split)
    print(f"train: {len(split.train_ids)} tracks / {len(split.train_artists)} artists")
    print(f"val:   {len(split.val_ids)} tracks / {len(split.val_artists)} artists")
    print(f"{'label':<20}{'train':>7}{'val':>7}{'train_art':>11}{'val_art':>9}")
    for label, row in stats.items():
        print(
            f"{label:<20}{row['train_tracks']:>7}{row['val_tracks']:>7}"
            f"{row['train_artists']:>11}{row['val_artists']:>9}"
        )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
