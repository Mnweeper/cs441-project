"""Preview audit of FMA metadata against the candidate rock subgenre label set.

This is the *metadata-level* audit used to plan the project. It answers one
question: for each candidate target genre, how many tracks (and unique artists)
exist in FMA, and how many of those tracks have audio we can realistically
download (the `small` and `medium` subsets, which ship as 30s clips).

Usage:
    python3 scripts/audit_preview.py
    python3 scripts/audit_preview.py --metadata data/metadata/fma_metadata.zip \
        --out reports/audit_preview.csv

Notes
-----
* `tracks.csv` has a 3-row multi-index header (level0, level1, then a stub row
  whose first field is literally "track_id"); we skip that stub row.
* Counts use the track-level `genres` column (list of FMA genre ids), not the
  album-level `genres_all` column. FMA genre ids are stable, see genres.csv.
* A `None` candidate means the genre does not exist in FMA's 163-genre taxonomy
  at all; it is reported explicitly instead of being silently mapped to a
  similar-sounding genre.
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

# target label -> FMA genre id (None = absent from the FMA taxonomy)
CANDIDATES: dict[str, int | None] = {
    "punk rock": 25,
    "post-punk": 89,
    "post-rock": 26,
    "shoegaze": 359,
    "progressive rock": 98,
    "noise rock": 53,
    "psychedelic rock": 58,
    "indie rock": 66,
    "garage rock": 85,
    "power pop": 111,
    "hardcore punk": 109,
    "no wave": 71,
    "space rock": 113,
    "krautrock": 36,
    "grunge": None,
    "math rock": None,
    "emo": None,
}

# provisional 8-label set (all present, >=200 tracks and >=50 artists in small+medium)
PRIMARY: list[str] = [
    "punk rock",
    "post-punk",
    "shoegaze",
    "post-rock",
    "progressive rock",
    "noise rock",
    "psychedelic rock",
    "indie rock",
]

AUDIO_SUBSETS = ("small", "medium")  # 25k tracks; both ship as 30s mp3 clips
MIN_TRACKS, MIN_ARTISTS = 200, 50


def _parse_list(value: str) -> list[int]:
    """Parse a '[25, 53]' cell into a list of ints; tolerate empty/garbage."""
    if not value:
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    return [int(x) for x in parsed] if isinstance(parsed, (list, tuple)) else []


def load_genres(zf: zipfile.ZipFile) -> dict[int, dict[str, str]]:
    text = zf.read("fma_metadata/genres.csv").decode("utf-8", errors="replace")
    return {int(r["genre_id"]): r for r in csv.DictReader(io.StringIO(text))}


def load_tracks(zf: zipfile.ZipFile) -> list[dict]:
    text = zf.read("fma_metadata/tracks.csv").decode("utf-8", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    columns = list(zip(rows[0], rows[1]))
    idx = {c: i for i, c in enumerate(columns)}
    i_subset = idx[("set", "subset")]
    i_artist = idx[("artist", "id")]
    i_genres = idx[("track", "genres")]
    i_top = idx[("track", "genre_top")]

    tracks = []
    for row in rows[2:]:
        if not row or row[0] == "track_id" or len(row) <= i_top:
            continue
        tracks.append(
            {
                "track_id": row[0],
                "subset": row[i_subset],
                "artist_id": row[i_artist],
                "genre_top": row[i_top],
                "genres": set(_parse_list(row[i_genres])),
            }
        )
    return tracks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metadata", type=Path, default=Path("data/metadata/fma_metadata.zip"))
    ap.add_argument("--out", type=Path, default=Path("reports/audit_preview.csv"))
    args = ap.parse_args()

    if not args.metadata.exists():
        print(f"missing metadata archive: {args.metadata}", file=sys.stderr)
        return 1

    with zipfile.ZipFile(args.metadata) as zf:
        genres = load_genres(zf)
        tracks = load_tracks(zf)

    subset_sizes = Counter(t["subset"] for t in tracks)
    print(f"tracks: {len(tracks)}  subsets: {dict(subset_sizes)}\n")

    # per-candidate counts
    per_subset = defaultdict(Counter)
    artists = defaultdict(set)
    for t in tracks:
        if t["subset"] not in AUDIO_SUBSETS:
            continue
        for gid in t["genres"]:
            per_subset[gid][t["subset"]] += 1
            artists[gid].add(t["artist_id"])

    full_counts = Counter()
    for t in tracks:
        for gid in t["genres"]:
            full_counts[gid] += 1

    rows = []
    for label, gid in CANDIDATES.items():
        if gid is None:
            rows.append(
                {
                    "target_genre": label,
                    "fma_genre_id": "",
                    "fma_title": "",
                    "full_tracks": 0,
                    "small_tracks": 0,
                    "medium_tracks": 0,
                    "sm_tracks": 0,
                    "sm_artists": 0,
                    "status": "ABSENT from FMA taxonomy",
                }
            )
            continue
        n_sm = per_subset[gid]["small"] + per_subset[gid]["medium"]
        n_art = len(artists[gid])
        if n_sm >= MIN_TRACKS and n_art >= MIN_ARTISTS:
            status = "keep"
        elif n_sm >= 100 and n_art >= 30:
            status = "thin"
        else:
            status = "drop"
        rows.append(
            {
                "target_genre": label,
                "fma_genre_id": gid,
                "fma_title": genres[gid]["title"],
                "full_tracks": full_counts[gid],
                "small_tracks": per_subset[gid]["small"],
                "medium_tracks": per_subset[gid]["medium"],
                "sm_tracks": n_sm,
                "sm_artists": n_art,
                "status": status,
            }
        )

    print(f"{'target':<18}{'fma title':<14}{'full':>7}{'small':>7}{'med':>7}{'s+m':>7}{'artists':>8}  status")
    for r in rows:
        print(
            f"{r['target_genre']:<18}{r['fma_title']:<14}{r['full_tracks']:>7}"
            f"{r['small_tracks']:>7}{r['medium_tracks']:>7}{r['sm_tracks']:>7}"
            f"{r['sm_artists']:>8}  {r['status']}"
        )

    # multi-label pool over the provisional primary label set
    primary_ids = {CANDIDATES[label]: label for label in PRIMARY}
    pool, pool_artists = 0, set()
    labels_per_track: Counter = Counter()
    positives: Counter = Counter()
    cooc: Counter = Counter()
    rock_without_pool = 0
    for t in tracks:
        if t["subset"] not in AUDIO_SUBSETS:
            continue
        hit = sorted(primary_ids[g] for g in t["genres"] if g in primary_ids)
        if not hit:
            if t["genre_top"] == "Rock":
                rock_without_pool += 1
            continue
        pool += 1
        pool_artists.add(t["artist_id"])
        labels_per_track[len(hit)] += 1
        for label in hit:
            positives[label] += 1
        for i, a in enumerate(hit):
            for b in hit[i + 1 :]:
                cooc[(a, b)] += 1

    print(f"\npool (>=1 of the {len(PRIMARY)} primary labels): {pool} tracks, {len(pool_artists)} artists")
    print(f"labels per pooled track: {dict(sorted(labels_per_track.items()))}")
    print(f"Rock-tagged tracks in small+medium with none of the primary labels: {rock_without_pool}")
    print("\npositives within pool:")
    for label in PRIMARY:
        print(f"  {label:<18}{positives[label]:>6}")
    print("\ntop co-occurring pairs within pool:")
    for (a, b), n in cooc.most_common(8):
        print(f"  {a} + {b}: {n}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
