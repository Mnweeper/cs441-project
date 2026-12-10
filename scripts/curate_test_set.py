"""Build 30-second clips from a CSV of individually reviewed public releases.

The input columns are artist, title, source_url, download_url, license, labels,
evidence, and status. Labels use the manifest's pipe separator. Evidence records
the source and scope of each genre judgment, including any secondary URL. An
exported selection may also provide clip_start_seconds to reproduce the cut.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np

from add_test_song import REPO_ROOT, main as add_song, slugify
from check_test_candidate import build_index, check, normalize
from src.data.labels import LABELS
from src.data.testset import VALID_STATUS


def choose_start(path: Path) -> int:
    """Pick the 30-second non-quiet window closest to the track midpoint."""
    rate = 4000
    pcm = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-",
    ])
    audio = np.frombuffer(pcm, dtype="<f4")
    seconds = len(audio) // rate
    if seconds < 30:
        raise ValueError(f"only {seconds} seconds of decodable audio")
    frames = audio[:seconds * rate].reshape(seconds, rate)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    quiet = rms < max(1e-4, float(np.median(rms)) * 0.1)
    midpoint = (seconds - 30) / 2
    starts = (
        i for i in range(seconds - 29)
        if not quiet[i] and not quiet[i + 29] and np.sum(quiet[i:i + 30]) <= 2
    )
    return min(starts, key=lambda i: (abs(i - midpoint), i), default=-1)


def fetch(url: str, dest: Path) -> None:
    if not url.startswith("https://"):
        raise ValueError("download_url must use HTTPS")
    if dest.is_file() and dest.stat().st_size:
        return
    temporary = dest.with_suffix(".part")
    request = Request(url, headers={"User-Agent": "CS441 Academic Genre Curation/1.0"})
    try:
        with urlopen(request, timeout=40) as response, temporary.open("wb") as out:
            shutil.copyfileobj(response, out)
        if temporary.stat().st_size == 0:
            raise ValueError("empty download")
        temporary.replace(dest)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("--test-dir", type=Path, default=REPO_ROOT / "data/test")
    parser.add_argument("--download-dir", type=Path, default=REPO_ROOT / ".tmp/test-curation/downloads")
    args = parser.parse_args()
    if shutil.which("ffmpeg") is None:
        parser.error("ffmpeg is required")
    artists, titles = build_index(REPO_ROOT / "data/metadata/fma_metadata.zip", REPO_ROOT / ".cache/fma_index")
    manifest = args.test_dir / "manifest.csv"
    seen = set()
    if manifest.exists():
        with manifest.open(newline="") as fh:
            seen = {(normalize(row["artist"]), normalize(row["title"])) for row in csv.DictReader(fh)}
    args.download_dir.mkdir(parents=True, exist_ok=True)
    rejected = 0
    added = 0
    with args.selection.open(newline="") as fh, ThreadPoolExecutor(max_workers=4) as pool:
        pending = []
        for row in csv.DictReader(fh):
            artist, title = row["artist"], row["title"]
            pair = normalize(artist), normalize(title)
            if pair in seen:
                continue
            verdict, detail = check(artist, title, artists, titles)
            labels = row["labels"].split("|") if row["labels"] else []
            status = row["status"]
            if verdict != "PASS":
                rejected += 1
                print(f"Skipped {artist} / {title} [{verdict}]: {'; '.join(detail)}", flush=True)
                continue
            if (status not in VALID_STATUS or any(label not in LABELS for label in labels)
                    or (status == "confirmed" and not labels)):
                raise ValueError(f"invalid annotation for {artist} / {title}")
            if not all(row[field].strip() for field in ("source_url", "download_url", "license", "evidence")):
                raise ValueError(f"missing source or annotation evidence for {artist} / {title}")
            source_name = slugify(artist + "-" + title)[:150]
            url_hash = hashlib.sha256(row["download_url"].encode()).hexdigest()[:12]
            source = args.download_dir / f"{source_name}-{url_hash}.mp3"
            pending.append((row, labels, source, pool.submit(fetch, row["download_url"], source)))
            seen.add(pair)

        for row, labels, source, download in pending:
            artist, title = row["artist"], row["title"]
            try:
                download.result()
                start = float(row["clip_start_seconds"]) if row.get("clip_start_seconds") else choose_start(source)
                if start < 0:
                    raise ValueError("no suitable 30-second window")
                add_song([
                    "--audio", str(source), "--artist", artist, "--title", title,
                    "--source", row.get("source") or urlsplit(row["source_url"]).netloc, "--url", row["source_url"],
                    "--start", str(start), "--labels", ",".join(labels), "--status", row["status"],
                    "--notes", f"{row['evidence']} | License: {row['license']} | Original: {row['download_url']}",
                    "--manifest", str(manifest), "--audio-dir", str(args.test_dir / "audio"),
                ])
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                rejected += 1
                print(f"Skipped {artist} / {title}: {exc}", flush=True)
                continue
            added += 1
    print(f"Added {added} clips, skipped {rejected} candidates.")
    return int(bool(rejected))


if __name__ == "__main__":
    raise SystemExit(main())
