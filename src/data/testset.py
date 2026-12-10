"""Independent test-set manifest schema, validation, and leakage checks.

Manifest columns
----------------
``track_id, artist, title, source, source_url, audio_path, clip_start_seconds,
clip_duration_seconds, labels, annotation_notes, annotation_status``

* ``labels`` is ``|``-separated and uses the canonical label names.
* ``audio_path`` points to the extracted clip. ``clip_start_seconds`` records
  its start in the original recording for reproducibility.
* ``annotation_status`` is ``confirmed``, ``uncertain`` or ``partial``.
  Uncertain/partial rows are *kept* but excluded from headline metrics, and the
  count is reported next to every number.
* An empty ``labels`` cell means "not annotated yet" -- never "no genre".
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from . import labels as L

MANIFEST_FIELDS: tuple[str, ...] = (
    "track_id",
    "artist",
    "title",
    "source",
    "source_url",
    "audio_path",
    "clip_start_seconds",
    "clip_duration_seconds",
    "labels",
    "annotation_notes",
    "annotation_status",
)

VALID_STATUS = ("confirmed", "uncertain", "partial")

# Per-label curation targets.  ~15 songs for Punk Rock / Shoegaze / Indie Rock and
# ~12 for the rest sums to ~105 label instances; at the realistic 1.3-1.5 labels per
# song that is the 100-song budget in the proposal.  Targets are guidance for
# curation, not a pass/fail gate.
DEFAULT_TARGETS: dict[str, int] = {
    "punk_rock": 15,
    "post_punk": 12,
    "shoegaze": 15,
    "post_rock": 12,
    "progressive_rock": 12,
    "noise_rock": 12,
    "psychedelic_rock": 12,
    "indie_rock": 15,
}


@dataclass(slots=True)
class TestItem:
    track_id: str
    artist: str
    title: str
    source: str
    audio_path: Path
    clip_start_seconds: float
    clip_duration_seconds: float
    labels: list[str]
    status: str
    notes: str = ""

    @property
    def is_confirmed(self) -> bool:
        return self.status == "confirmed"

    @property
    def audio_exists(self) -> bool:
        return self.audio_path.is_file() and self.audio_path.stat().st_size > 0


def write_template(path: Path, rows: list[dict] | None = None) -> None:
    """Create an empty (or partially filled) manifest with the canonical header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows or []:
            writer.writerow({field: row.get(field, "") for field in MANIFEST_FIELDS})


def load_manifest(path: Path, *, audio_root: Path | None = None) -> list[TestItem]:
    """Read the manifest; raises ValueError on schema problems (fail loudly)."""
    if not path.exists():
        raise FileNotFoundError(
            f"test manifest not found: {path}. Create it with "
            "`python -m src.data.testset --template data/test/manifest.csv`"
        )
    items: list[TestItem] = []
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [field for field in MANIFEST_FIELDS if field not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"manifest is missing columns: {missing}")
        for line_no, row in enumerate(reader, start=2):
            raw_labels = (row.get("labels") or "").strip()
            parsed = [name.strip() for name in raw_labels.split("|") if name.strip()]
            unknown = [name for name in parsed if name not in L.LABELS]
            if unknown:
                raise ValueError(
                    f"line {line_no}: labels {unknown} are not in the canonical label set {list(L.LABELS)}"
                )
            status = (row.get("annotation_status") or "").strip().lower()
            if status and status not in VALID_STATUS:
                raise ValueError(f"line {line_no}: annotation_status {status!r} not in {VALID_STATUS}")
            audio = Path(row["audio_path"])
            if audio_root is not None and not audio.is_absolute():
                audio = audio_root / audio
            items.append(
                TestItem(
                    track_id=row["track_id"].strip(),
                    artist=(row.get("artist") or "").strip(),
                    title=(row.get("title") or "").strip(),
                    source=(row.get("source") or "").strip(),
                    audio_path=audio,
                    clip_start_seconds=float(row.get("clip_start_seconds") or 0.0),
                    clip_duration_seconds=float(row.get("clip_duration_seconds") or 30.0),
                    labels=parsed,
                    status=status or "uncertain",
                    notes=(row.get("annotation_notes") or "").strip(),
                )
            )
    if len({item.track_id for item in items}) != len(items):
        raise ValueError("duplicate track_id values in the manifest")
    return items


def validate(items: list[TestItem]) -> dict:
    """Report label distribution, missing audio, unannotated rows."""
    per_label: dict[str, int] = {label: 0 for label in L.LABELS}
    for item in items:
        for label in item.labels:
            per_label[label] += 1
    missing_audio = [item.track_id for item in items if not item.audio_exists]
    unannotated = [item.track_id for item in items if not item.labels]
    return {
        "n_items": len(items),
        "n_confirmed": sum(1 for item in items if item.is_confirmed),
        "n_uncertain": sum(1 for item in items if item.status == "uncertain"),
        "n_partial": sum(1 for item in items if item.status == "partial"),
        "n_unannotated": len(unannotated),
        "missing_audio": missing_audio,
        "per_label": per_label,
        "labels_per_item": sum(len(item.labels) for item in items) / max(len(items), 1),
        "ok": not missing_audio and not unannotated,
    }


def progress(items: list[TestItem], targets: dict[str, int] | None = None) -> dict:
    """How far the curation is from the per-label targets (confirmed items only)."""
    targets = targets or DEFAULT_TARGETS
    counts = {label: 0 for label in L.LABELS}
    for item in items:
        if not item.is_confirmed:
            continue
        for label in item.labels:
            counts[label] += 1
    return {
        "n_confirmed": sum(1 for item in items if item.is_confirmed),
        "n_items": len(items),
        "per_label": counts,
        "gaps": {label: max(0, targets[label] - counts[label]) for label in L.LABELS},
        "complete": all(counts[label] >= targets[label] for label in L.LABELS),
    }


def _normalize(text: str) -> str:
    """Lowercase, drop punctuation and a leading article, for fuzzy matching."""
    cleaned = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text.lower())
    words = [w for w in cleaned.split() if w]
    if words and words[0] == "the":
        words = words[1:]
    return " ".join(words)


def leakage_report(items: list[TestItem], *, pool_csv: Path, raw_tracks_lookup: dict[int, tuple[str, str]]) -> dict:
    """Check artist/title overlap between the test set and the training pool.

    Two matches matter: the *same artist* (artist-level leakage, which the split
    is designed to prevent) and the *same song re-uploaded* under another id.
    """
    pool_rows = list(csv.DictReader(pool_csv.open(newline="")))
    pool_artists = set()
    pool_titles = set()
    for row in pool_rows:
        artist_name, title = raw_tracks_lookup.get(int(row["track_id"]), ("", ""))
        if artist_name:
            pool_artists.add(_normalize(artist_name))
        if artist_name and title:
            pool_titles.add((_normalize(artist_name), _normalize(title)))

    artist_hits = []
    title_hits = []
    for item in items:
        artist_key = _normalize(item.artist)
        if artist_key and artist_key in pool_artists:
            artist_hits.append({"test_track_id": item.track_id, "artist": item.artist})
        key = (artist_key, _normalize(item.title))
        if key in pool_titles:
            title_hits.append({"test_track_id": item.track_id, "artist": item.artist, "title": item.title})
    return {
        "artist_overlap": artist_hits,
        "title_overlap": title_hits,
        "clean": not artist_hits and not title_hits,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    import sys

    ap = argparse.ArgumentParser(description="Validate the curated test-set manifest.")
    ap.add_argument("--manifest", type=Path, default=Path("data/test/manifest.csv"))
    ap.add_argument("--audio-root", type=Path, default=Path("data/test"))
    ap.add_argument("--template", type=Path, default=None, help="write an empty manifest template and exit")
    ap.add_argument("--pool", type=Path, default=Path("data/processed/pool.csv"))
    ap.add_argument("--metadata", type=Path, default=Path("data/metadata/fma_metadata.zip"))
    args = ap.parse_args(argv)

    if args.template:
        write_template(args.template)
        print(f"wrote empty manifest template to {args.template}")
        print("columns:", ", ".join(MANIFEST_FIELDS))
        return 0

    items = load_manifest(args.manifest, audio_root=args.audio_root)
    report = validate(items)
    print(json.dumps({k: v for k, v in report.items() if k != "per_label"}, indent=2))
    print("labels per genre:", {k: v for k, v in report["per_label"].items() if v})

    prog = progress(items)
    print(f"\nconfirmed songs: {prog['n_confirmed']} / 100 target")
    print(f"{'label':<20}{'have':>6}{'target':>8}{'gap':>6}")
    for label in L.LABELS:
        flag = "" if prog["gaps"][label] == 0 else "  <-- needs more"
        print(f"{L.DISPLAY_NAMES[label]:<20}{prog['per_label'][label]:>6}{DEFAULT_TARGETS[label]:>8}"
              f"{prog['gaps'][label]:>6}{flag}")
    if prog["complete"]:
        print("\nall per-label targets met -- ready for the final evaluation")
    else:
        print("\nkeep curating; run this again after adding songs")

    if args.pool.exists():
        from .audit import load_raw_track_titles

        lookup = load_raw_track_titles(args.metadata) if args.metadata.exists() else {}
        leakage = leakage_report(items, pool_csv=args.pool, raw_tracks_lookup=lookup)
        print("leakage:", json.dumps(leakage, indent=2))
        if not leakage["clean"]:
            print("remove the overlapping songs (or the artist) before final evaluation", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
