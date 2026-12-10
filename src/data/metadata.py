"""Load the FMA metadata tables and build the multi-label training pool.

The metadata archive (`fma_metadata.zip`) ships three tables we need:

* ``genres.csv``  -- 163-row genre taxonomy (id, parent, title, #tracks, top_level)
* ``tracks.csv``  -- 106,574-row track table with a 3-row multi-index header
* ``raw_tracks.csv`` -- free-form tags, only used for sanity checks

Everything here is stdlib-only so that the pool can be built (and audio can be
downloaded) before the ML stack is installed.
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .labels import FMA_GENRE_IDS, LABELS

AUDIO_SUBSETS: tuple[str, ...] = ("small", "medium")


@dataclass(slots=True)
class Track:
    track_id: int
    subset: str
    artist_id: int
    genre_top: str
    genres: set[int] = field(default_factory=set)
    genres_all: set[int] = field(default_factory=set)


@dataclass(slots=True)
class PoolTrack:
    track_id: int
    artist_id: int
    subset: str
    genre_top: str
    labels: list[str]

    @property
    def audio_relpath(self) -> str:
        """Path of this track's mp3 inside fma_{small,medium}.zip."""
        name = f"{self.track_id:06d}"
        return f"{name[:3]}/{name}.mp3"


def _parse_int_list(value: str) -> set[int]:
    """Parse a "[25, 53]" cell into a set of ints; tolerate empty/garbage cells."""
    if not value:
        return set()
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return set()
    if not isinstance(parsed, (list, tuple, set)):
        return set()
    return {int(x) for x in parsed}


def load_genres(metadata_zip: Path) -> dict[int, dict[str, str]]:
    with zipfile.ZipFile(metadata_zip) as zf:
        text = zf.read("fma_metadata/genres.csv").decode("utf-8", errors="replace")
    return {int(row["genre_id"]): row for row in csv.DictReader(io.StringIO(text))}


def load_tracks(metadata_zip: Path) -> list[Track]:
    """Read tracks.csv, which has a two-row column header plus a dtype stub row."""
    with zipfile.ZipFile(metadata_zip) as zf:
        text = zf.read("fma_metadata/tracks.csv").decode("utf-8", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    columns = list(zip(rows[0], rows[1]))
    idx = {name: i for i, name in enumerate(columns)}
    try:
        i_subset = idx[("set", "subset")]
        i_artist = idx[("artist", "id")]
        i_genres = idx[("track", "genres")]
        i_genres_all = idx[("track", "genres_all")]
        i_top = idx[("track", "genre_top")]
    except KeyError as exc:  # pragma: no cover - guards against a bad archive
        raise KeyError(f"unexpected tracks.csv header, missing column {exc}") from exc

    tracks: list[Track] = []
    for row in rows[2:]:
        if not row or row[0] == "track_id" or len(row) <= i_top:
            continue
        tracks.append(
            Track(
                track_id=int(row[0]),
                subset=row[i_subset],
                artist_id=int(row[i_artist]) if row[i_artist] else -1,
                genre_top=row[i_top],
                genres=_parse_int_list(row[i_genres]),
                genres_all=_parse_int_list(row[i_genres_all]),
            )
        )
    return tracks


def build_pool(
    tracks: list[Track],
    *,
    audio_subsets: tuple[str, ...] = AUDIO_SUBSETS,
) -> list[PoolTrack]:
    """Tracks with downloadable audio and at least one final label.

    Weak-label policy (documented in reports/data_audit.md): a track enters the
    pool only if it carries at least one of our labels at the track level.  Rock
    tracks that carry none of them are excluded rather than treated as
    all-negative, because an absent tag in FMA is not a verified negative.
    """
    pool: list[PoolTrack] = []
    for track in tracks:
        if track.subset not in audio_subsets:
            continue
        labels = [label for label in LABELS if FMA_GENRE_IDS[label] in track.genres]
        if not labels:
            continue
        pool.append(
            PoolTrack(
                track_id=track.track_id,
                artist_id=track.artist_id,
                subset=track.subset,
                genre_top=track.genre_top,
                labels=labels,
            )
        )
    return pool


def write_pool_csv(pool: list[PoolTrack], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["track_id", "artist_id", "subset", "genre_top", "labels", "n_labels", "audio_relpath"])
        for row in pool:
            writer.writerow(
                [
                    row.track_id,
                    row.artist_id,
                    row.subset,
                    row.genre_top,
                    "|".join(row.labels),
                    len(row.labels),
                    row.audio_relpath,
                ]
            )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the multi-label training pool from FMA metadata.")
    ap.add_argument("--metadata", type=Path, default=Path("data/metadata/fma_metadata.zip"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/pool.csv"))
    args = ap.parse_args(argv)

    if not args.metadata.exists():
        print(f"missing {args.metadata}: see README 'Data' section", file=sys.stderr)
        return 1

    tracks = load_tracks(args.metadata)
    pool = build_pool(tracks)
    write_pool_csv(pool, args.out)

    per_label = Counter(label for row in pool for label in row.labels)
    print(f"tracks with audio (small+medium): {sum(t.subset in AUDIO_SUBSETS for t in tracks)}")
    print(f"pool size: {len(pool)} tracks, {len({r.artist_id for r in pool})} artists")
    print(f"labels per track: {dict(sorted(Counter(len(r.labels) for r in pool).items()))}")
    print("positives per label:")
    for label in LABELS:
        artists = len({r.artist_id for r in pool if label in r.labels})
        print(f"  {label:<18}{per_label[label]:>6} tracks{artists:>6} artists")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
