"""Check whether a candidate test-set song would leak into the FMA training data.

    python scripts/check_test_candidate.py --artist "Slowdive" --title "Alison"
    python scripts/check_test_candidate.py --file candidates.csv   # artist,title per line

The independent test set must not contain artists (or re-uploads) that appear in
FMA, otherwise the "independent" claim collapses.  This script answers that
question in one second instead of you remembering 1,003 artist names.

Verdicts
--------
``BLOCK``  the artist (or the exact song) is in FMA -> pick another song.
``WARN``   a very similar artist name exists -> check by hand before using it.
``PASS``   no overlap found.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import io
import re
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def normalize(text: str) -> str:
    """Lowercase, strip punctuation/articles -- same rule as the leakage checker."""
    cleaned = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text.lower())
    words = [w for w in cleaned.split() if w]
    if words and words[0] == "the":
        words = words[1:]
    return " ".join(words)


def build_index(metadata_zip: Path, cache_dir: Path) -> tuple[dict[str, int], set[tuple[str, str]]]:
    """Map normalized artist name -> track count, plus normalized (artist, title) keys.

    Cached as two small text files: parsing raw_tracks.csv takes ~5 s every time,
    and this script is meant to be run once per candidate song.
    """
    artists_cache = cache_dir / "fma_artist_index.tsv"
    titles_cache = cache_dir / "fma_title_index.tsv"
    if artists_cache.exists() and titles_cache.exists():
        with artists_cache.open() as fh:
            artists = {line.split("\t")[0]: int(line.split("\t")[1]) for line in fh if "\t" in line}
        with titles_cache.open() as fh:
            titles = {tuple(line.rstrip("\n").split("\t")) for line in fh if "\t" in line}
        return artists, titles

    cache_dir.mkdir(parents=True, exist_ok=True)
    artists: dict[str, int] = {}
    titles: set[tuple[str, str]] = set()
    with zipfile.ZipFile(metadata_zip) as zf:
        text = zf.read("fma_metadata/raw_tracks.csv").decode("utf-8", errors="replace")
    for row in csv.DictReader(io.StringIO(text)):
        artist = normalize(row.get("artist_name") or "")
        title = normalize(row.get("track_title") or "")
        if not artist:
            continue
        artists[artist] = artists.get(artist, 0) + 1
        if title:
            titles.add((artist, title))

    with artists_cache.open("w") as fh:
        for name, count in artists.items():
            fh.write(f"{name}\t{count}\n")
    with titles_cache.open("w") as fh:
        for artist, title in titles:
            fh.write(f"{artist}\t{title}\n")
    return artists, titles


def check(artist: str, title: str, artists: dict[str, int], titles: set[tuple[str, str]]) -> tuple[str, list[str]]:
    key = normalize(artist)
    detail: list[str] = []
    verdict = "PASS"
    if key in artists:
        return "BLOCK", [f"artist '{artist}' has {artists[key]} tracks in FMA"]
    if title and (key, normalize(title)) in titles:
        return "BLOCK", [f"'{artist} - {title}' is in FMA (same artist and title)"]

    close = difflib.get_close_matches(key, artists.keys(), n=3, cutoff=0.86)
    if close:
        verdict = "WARN"
        for match in close:
            detail.append(f"similar FMA artist '{match}' ({artists[match]} tracks) -- confirm this is not the same band")
    # a bare token overlap is a weaker signal worth mentioning
    tokens = set(re.findall(r"[a-z]{4,}", key))
    if tokens:
        partial = [name for name in artists if tokens and len(tokens & set(name.split())) >= max(2, len(tokens))]
        for name in partial[:3]:
            if name != key:
                verdict = "WARN" if verdict == "PASS" else verdict
                detail.append(f"shares most name tokens with FMA artist '{name}' ({artists[name]} tracks)")
    return verdict, detail


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artist", default="")
    ap.add_argument("--title", default="")
    ap.add_argument("--file", type=Path, default=None, help="CSV with artist,title columns")
    ap.add_argument("--metadata", type=Path, default=REPO_ROOT / "data/metadata/fma_metadata.zip")
    ap.add_argument("--cache-dir", type=Path, default=REPO_ROOT / ".cache/fma_index")
    args = ap.parse_args(argv)

    if not args.metadata.exists():
        raise SystemExit(f"missing {args.metadata}; see README 'Data'")

    artists, titles = build_index(args.metadata, args.cache_dir)

    pairs: list[tuple[str, str]] = []
    if args.file:
        with args.file.open(newline="") as fh:
            for row in csv.DictReader(fh):
                pairs.append((row.get("artist", ""), row.get("title", "")))
    if args.artist:
        pairs.append((args.artist, args.title))
    if not pairs:
        raise SystemExit("give --artist/--title or --file")

    blocked = 0
    for artist, title in pairs:
        verdict, detail = check(artist, title, artists, titles)
        blocked += verdict == "BLOCK"
        label = f"{artist}" + (f" - {title}" if title else "")
        print(f"[{verdict}] {label}")
        for line in detail:
            print(f"        {line}")
    print(f"\n{len(pairs)} candidates checked, {blocked} blocked, {len(artists):,} FMA artists indexed")
    return 1 if blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
