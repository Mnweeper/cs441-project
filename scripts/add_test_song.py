"""Add one hand-curated test song: clip the audio and append a manifest row.

    python scripts/add_test_song.py \
        --audio ~/Music/slowdive-alison.flac \
        --artist "Slowdive" --title "Alison" \
        --source bandcamp --url https://example.bandcamp.com/track/alison \
        --start 62 --labels shoegaze,indie_rock \
        --status confirmed --notes "RYM: shoegaze, dream pop"

The tool never downloads anything: you obtain the audio legally, point it at a
file, and it writes a 30 s clip into `data/test/audio/` plus a row in
`data/test/manifest.csv`.  Labels must be canonical (`src/data/labels.py`), so a
typo fails loudly instead of silently creating a ninth class.

After adding songs, run the checks:

    python -m src.data.testset --manifest data/test/manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data import labels as L  # noqa: E402
from src.data.testset import MANIFEST_FIELDS  # noqa: E402


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "track"


def unique_id(base: str, existing: set[str]) -> str:
    candidate, counter = base, 2
    while candidate in existing:
        candidate = f"{base}-{counter}"
        counter += 1
    return candidate


def read_existing(manifest: Path) -> list[dict]:
    if not manifest.exists():
        return []
    with manifest.open(newline="") as fh:
        return list(csv.DictReader(fh))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", type=Path, required=True, help="source file you obtained legally")
    ap.add_argument("--artist", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--source", default="bandcamp", help="bandcamp / youtube / personal / other")
    ap.add_argument("--url", default="")
    ap.add_argument("--start", type=float, default=0.0, help="clip start in seconds")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--labels", default="", help="comma separated canonical labels, empty if not annotated yet")
    ap.add_argument("--status", default="uncertain", choices=["confirmed", "uncertain", "partial"])
    ap.add_argument("--notes", default="")
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "data/test/manifest.csv")
    ap.add_argument("--audio-dir", type=Path, default=REPO_ROOT / "data/test/audio")
    args = ap.parse_args(argv)

    if not args.audio.exists():
        raise SystemExit(f"audio file not found: {args.audio}")
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is required to cut clips; install it or cut the clip yourself")

    parsed = [name.strip() for name in args.labels.split(",") if name.strip()]
    unknown = [name for name in parsed if name not in L.LABELS]
    if unknown:
        raise SystemExit(f"unknown labels {unknown}; canonical labels are {list(L.LABELS)}")

    existing = read_existing(args.manifest)
    track_id = unique_id(slugify(f"{args.artist}-{args.title}"), {row["track_id"] for row in existing})

    args.audio_dir.mkdir(parents=True, exist_ok=True)
    clip_path = args.audio_dir / f"{track_id}.mp3"
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{args.start}",
        "-t", f"{args.duration}",
        "-i", str(args.audio),
        "-ac", "2", "-ar", "44100", "-b:a", "192k",
        str(clip_path),
    ]
    subprocess.run(command, check=True)
    if not clip_path.exists() or clip_path.stat().st_size == 0:
        raise SystemExit("ffmpeg produced no output; check the start time and the source file")

    row = {
        "track_id": track_id,
        "artist": args.artist,
        "title": args.title,
        "source": args.source,
        "source_url": args.url,
        "audio_path": f"audio/{track_id}.mp3",
        "clip_start_seconds": f"{args.start:g}",
        "clip_duration_seconds": f"{args.duration:g}",
        "labels": "|".join(parsed),
        "annotation_notes": args.notes,
        "annotation_status": args.status,
    }

    write_header = not args.manifest.exists()
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(f"wrote clip  {clip_path}  ({clip_path.stat().st_size/1e6:.2f} MB)")
    print(f"appended    {args.manifest}  (track_id={track_id})")
    print(f"labels      {parsed if parsed else '(none yet — status=' + args.status + ')'}")
    print("\nnext: python -m src.data.testset --manifest data/test/manifest.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
