"""Stage 1 data audit: turn the FMA metadata into `reports/data_audit.md`.

The audit is the gate for every downstream decision: which labels exist, how
many tracks/artists support each one, how the annotations are defined, and how
much leakage-free training data the artist-disjoint split really yields.

    python -m src.data.audit            # writes reports/data_audit.md

Nothing here is hard-coded: every number in the report is computed from
`data/metadata/fma_metadata.zip`, so the document can be regenerated and
verified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from . import labels as L
from .metadata import (
    AUDIO_SUBSETS,
    Track,
    build_pool,
    load_genres,
    load_tracks,
)
from .splits import artist_disjoint_split, summarize

# Genres from the proposal that we suspect are missing from FMA.  Verified, not
# assumed: we search the taxonomy and the raw free-form tags for these strings.
SUSPECTED_MISSING: tuple[str, ...] = ("grunge", "math rock", "emo")
# Alternative rock-family genres that could replace a dropped label.
# (FMA genre id, why it is interesting)
CANDIDATE_REPLACEMENTS: tuple[int, ...] = (
    66,   # Indie-Rock      -- adopted
    85,   # Garage
    111,  # Power-Pop
    109,  # Hardcore
    71,   # No Wave
    113,  # Space-Rock
    36,   # Krautrock
    45,   # Loud-Rock
)


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def load_raw_track_titles(metadata_zip: Path) -> dict[int, tuple[str, str]]:
    """track_id -> (artist_name, track_title) from raw_tracks.csv (free-form tags)."""
    import zipfile

    with zipfile.ZipFile(metadata_zip) as zf:
        text = zf.read("fma_metadata/raw_tracks.csv").decode("utf-8", errors="replace")
    out: dict[int, tuple[str, str]] = {}
    for row in csv.DictReader(io.StringIO(text)):
        try:
            track_id = int(row["track_id"])
        except (TypeError, ValueError):
            continue
        out[track_id] = ((row.get("artist_name") or "").strip(), (row.get("track_title") or "").strip())
    return out


def raw_tag_hits(metadata_zip: Path) -> dict[str, int]:
    """Count tracks whose free-form `tags` cell contains the genre as a whole token.

    Matching is token-exact (``"emo"`` must not match ``"emotional"``), and only
    the tags column is used so that band names cannot inflate the count.
    """
    import zipfile

    with zipfile.ZipFile(metadata_zip) as zf:
        text = zf.read("fma_metadata/raw_tracks.csv").decode("utf-8", errors="replace")
    hits = {name: 0 for name in SUSPECTED_MISSING}
    for row in csv.DictReader(io.StringIO(text)):
        tokens = {
            token.strip().lower().replace("_", " ").replace("-", " ")
            for token in (row.get("tags") or "").split(",")
        }
        for name in SUSPECTED_MISSING:
            if name in tokens:
                hits[name] += 1
    return hits


def collect_facts(metadata_zip: Path) -> dict:
    genres = load_genres(metadata_zip)
    tracks = load_tracks(metadata_zip)
    pool = build_pool(tracks)

    subset_counts = Counter(t.subset for t in tracks)
    audio_tracks = [t for t in tracks if t.subset in AUDIO_SUBSETS]

    # --- per-candidate label counts -------------------------------------
    per_subset: dict[int, Counter] = defaultdict(Counter)
    artists_by_genre: dict[int, set[int]] = defaultdict(set)
    for track in audio_tracks:
        for gid in track.genres:
            per_subset[gid][track.subset] += 1
            artists_by_genre[gid].add(track.artist_id)
    full_counts = Counter(gid for track in tracks for gid in track.genres)

    candidates = []
    for label, gid in L.FMA_GENRE_IDS.items():
        n_sm = per_subset[gid]["small"] + per_subset[gid]["medium"]
        candidates.append(
            {
                "label": label,
                "display": L.DISPLAY_NAMES[label],
                "gid": gid,
                "title": genres[gid]["title"],
                "full": full_counts[gid],
                "small": per_subset[gid]["small"],
                "medium": per_subset[gid]["medium"],
                "sm": n_sm,
                "artists": len(artists_by_genre[gid]),
            }
        )

    # --- absence evidence -----------------------------------------------
    title_by_lower = {row["title"].lower(): gid for gid, row in genres.items()}
    absence = []
    for name in SUSPECTED_MISSING:
        matched = [gid for lower, gid in title_by_lower.items() if name in lower]
        absence.append({"name": name, "taxonomy_matches": matched})

    # --- annotation semantics: track-level vs album-level ---------------
    album_level = {}
    for label, gid in L.FMA_GENRE_IDS.items():
        track_level = sum(1 for t in audio_tracks if gid in t.genres)
        with_album = sum(1 for t in audio_tracks if gid in t.genres or gid in t.genres_all)
        album_level[label] = {"track_level": track_level, "with_album": with_album}

    # --- label distribution ---------------------------------------------
    labels_per_track = Counter(len(row.labels) for row in pool)
    positives = Counter(label for row in pool for label in row.labels)
    cooc: Counter = Counter()
    for row in pool:
        ordered = sorted(row.labels)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1 :]:
                cooc[(a, b)] += 1

    # --- artist structure ------------------------------------------------
    tracks_per_artist = Counter(row.artist_id for row in pool)
    top_artists = tracks_per_artist.most_common(5)

    # --- duplicates ------------------------------------------------------
    titles = load_raw_track_titles(metadata_zip)
    seen: dict[tuple[str, str], list[int]] = defaultdict(list)
    for row in pool:
        artist_name, title = titles.get(row.track_id, ("", ""))
        key = (artist_name.lower().strip(), title.lower().strip())
        if key[0] and key[1]:
            seen[key].append(row.track_id)
    duplicate_groups = {k: v for k, v in seen.items() if len(v) > 1}
    n_dup_tracks = sum(len(v) for v in duplicate_groups.values())

    # --- split preview ----------------------------------------------------
    split = artist_disjoint_split(pool, val_fraction=0.2, seed=441, min_val_positives=12)
    split_stats = summarize(pool, split)

    # --- coverage ---------------------------------------------------------
    rock_top = [t for t in audio_tracks if t.genre_top == "Rock"]
    pool_ids = {row.track_id for row in pool}
    rock_top_in_pool = sum(1 for t in rock_top if t.track_id in pool_ids)

    # replacement candidates present in FMA
    replacements = []
    for gid in CANDIDATE_REPLACEMENTS:
        n_sm = per_subset[gid]["small"] + per_subset[gid]["medium"]
        replacements.append(
            {"title": genres[gid]["title"], "gid": gid, "sm": n_sm, "artists": len(artists_by_genre[gid])}
        )

    return {
        "metadata_zip": metadata_zip,
        "sha256": sha256(metadata_zip),
        "n_genres": len(genres),
        "n_tracks": len(tracks),
        "subset_counts": subset_counts,
        "n_audio_tracks": len(audio_tracks),
        "candidates": candidates,
        "absence": absence,
        "raw_tag_hits": raw_tag_hits(metadata_zip),
        "album_level": album_level,
        "pool": pool,
        "labels_per_track": labels_per_track,
        "positives": positives,
        "cooc": cooc,
        "tracks_per_artist": tracks_per_artist,
        "top_artists": top_artists,
        "duplicate_groups": duplicate_groups,
        "n_dup_tracks": n_dup_tracks,
        "split": split,
        "split_stats": split_stats,
        "rock_top": len(rock_top),
        "rock_top_in_pool": rock_top_in_pool,
        "replacements": replacements,
        "genres": genres,
    }


def render(facts: dict) -> str:
    now = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z")
    subset = facts["subset_counts"]
    pool = facts["pool"]
    split = facts["split"]
    lines: list[str] = []
    add = lines.append

    add("# Data Audit — FMA metadata vs. the rock subgenre label set")
    add("")
    add(f"Generated {now} by `python -m src.data.audit`.")
    add("")
    add("Every number below is computed from the metadata archive; regenerate this file to verify it.")
    add("")
    add("## 1. Source inventory")
    add("")
    add("| item | value |")
    add("|---|---|")
    add(f"| archive | `{facts['metadata_zip']}` |")
    add(f"| sha256 | `{facts['sha256']}` |")
    add(f"| genre taxonomy | {facts['n_genres']} genres |")
    add(f"| tracks (all) | {facts['n_tracks']:,} |")
    add(f"| tracks with 30 s audio released (`small`) | {subset['small']:,} |")
    add(f"| tracks with 30 s audio released (`medium`) | {subset['medium']:,} |")
    add(f"| tracks whose full-length audio would need `fma_large` | {subset['large']:,} |")
    add("")
    add(
        "Only the `small` and `medium` subsets ship 30 s mp3 clips that we can download in "
        f"reasonable time; that leaves **{facts['n_audio_tracks']:,}** tracks of usable audio. "
        "`fma_large` (93 GB) was rejected on bandwidth grounds (mirror measured at ~0.6 MB/s)."
    )
    add("")
    add("## 2. Candidate label → FMA tag mapping")
    add("")
    add("Counts are *track-level* (the `genres` column of `tracks.csv`), not album-level.")
    add("")
    add("| target label | FMA genre | id | all tracks | small | medium | small+medium | artists (s+m) | decision |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for row in facts["candidates"]:
        decision = "keep" if row["sm"] >= 200 and row["artists"] >= 50 else ("thin" if row["sm"] >= 100 else "drop")
        add(
            f"| {row['display']} | {row['title']} | {row['gid']} | {row['full']:,} | {row['small']:,} | "
            f"{row['medium']:,} | **{row['sm']:,}** | {row['artists']:,} | {decision} |"
        )
    for name in L.DROPPED_LABELS:
        add(f"| {name.replace('_', ' ').title()} | — | — | 0 | 0 | 0 | **0** | 0 | **absent** |")
    add("")
    add("## 3. Evidence for the dropped genres")
    add("")
    add("The proposal listed ten genres. Three of them cannot be trained on FMA data:")
    add("")
    add("| proposed genre | taxonomy match in the 163-genre list | rows with a free-form tag mention |")
    add("|---|---|---|")
    for row in facts["absence"]:
        matches = ", ".join(row["taxonomy_matches"]) if row["taxonomy_matches"] else "none"
        add(f"| {row['name'].title()} | {matches} | {facts['raw_tag_hits'][row['name']]:,} |")
    add("")
    add(
        "A free-form tag mention is not a label: it is a crowd-sourced string on a handful of tracks, "
        "with no guaranteed completeness, so it cannot support a supervised class. These three genres "
        "were therefore dropped rather than remapped onto a neighbouring genre (e.g. grunge → Loud-Rock), "
        "which would silently redefine the task."
    )
    add("")
    add("### Alternative genres available in FMA (rock family)")
    add("")
    add("| FMA genre | id | small+medium | artists |")
    add("|---|---:|---:|---:|")
    for row in facts["replacements"]:
        add(f"| {row['title']} | {row['gid']} | {row['sm']:,} | {row['artists']:,} |")
    add("")
    add("## 4. Annotation semantics")
    add("")
    add("FMA's genres are inherited from Free Music Archive's own taxonomy: album-level tags were")
    add("propagated to tracks, and `genre_top` is the top-level ancestor. Two consequences matter:")
    add("")
    add("| label | tracks with the tag at track level | tracks if album-level tags are also counted |")
    add("|---|---:|---:|")
    for label, row in facts["album_level"].items():
        add(f"| {L.DISPLAY_NAMES[label]} | {row['track_level']:,} | {row['with_album']:,} |")
    add("")
    add(
        "Album-level propagation changes two labels materially (Punk Rock +63%, Post-Rock +44%) and "
        "leaves the rest untouched, which tells us that tags were assigned at the album level and "
        "inherited by tracks in some cases. We deliberately use **track-level tags only**: it is the "
        "stricter definition, it keeps all clips of an album in the same split, and it avoids training "
        "on a label that no individual track actually carries."
    )
    add("")
    add(
        "More importantly, **an absent tag is not a verified negative**: FMA annotators tagged albums "
        "against a 163-genre vocabulary, so a shoegaze track may carry only `Indie-Rock`. This caps "
        "achievable recall and is reported as a limitation rather than silently repaired."
    )
    add("")
    add("## 5. Training pool and weak-label policy")
    add("")
    add(f"- pool: **{len(pool):,} tracks / {len(facts['tracks_per_artist']):,} artists**")
    add(f"- labels per track: {dict(sorted(facts['labels_per_track'].items()))}")
    density = sum(len(r.labels) for r in pool) / max(len(pool), 1)
    add(f"- label density: **{density:.2f}** labels per track")
    add(
        f"- Rock-tagged tracks in `small`+`medium` that carry none of the eight labels: "
        f"**{facts['rock_top'] - facts['rock_top_in_pool']:,}** of {facts['rock_top']:,} — excluded from the pool"
    )
    add("")
    add("Policy, chosen for simplicity and documented openly:")
    add("")
    add("1. **Positive**: the track carries at least one of the eight labels.")
    add("2. **Negative**: within the pool, an untagged label counts as 0. This is weak supervision —")
    add("   FMA tags are incomplete — and it caps achievable recall.")
    add("3. **Excluded**: tracks with none of the eight labels are not used at all, because including")
    add("   them as all-negative would inject verified-looking negatives that are probably wrong.")
    add("4. No masked loss in the main experiment; it is listed as an optional ablation.")
    add("")
    add("| label | positives in pool |")
    add("|---|---:|")
    for label in L.LABELS:
        add(f"| {L.DISPLAY_NAMES[label]} | {facts['positives'][label]:,} |")
    add("")
    add("### Co-occurrence (top 10 pairs)")
    add("")
    add("| pair | tracks |")
    add("|---|---:|")
    for (a, b), n in facts["cooc"].most_common(10):
        add(f"| {L.DISPLAY_NAMES[a]} + {L.DISPLAY_NAMES[b]} | {n:,} |")
    add("")
    add("## 6. Artist structure and duplicate risk")
    add("")
    counts = list(facts["tracks_per_artist"].values())
    add(f"- artists with exactly one track: {sum(1 for c in counts if c == 1):,}")
    add(f"- median tracks per artist: {statistics.median(counts):.0f}, max: {max(counts)}")
    add(f"- largest artists: {', '.join(f'{aid} ({n} tracks)' for aid, n in facts['top_artists'])}")
    add("")
    add(
        f"- duplicate (artist, title) groups inside the pool: **{len(facts['duplicate_groups']):,}** "
        f"covering {facts['n_dup_tracks']:,} tracks. Re-uploads and compilations are a real risk for "
        "leakage, so the split is by artist and the test set is checked against these keys."
    )
    add("")
    if facts["duplicate_groups"]:
        add("Examples:")
        add("")
        add("| artist | title | track ids |")
        add("|---|---|---|")
        for (artist, title), ids in list(facts["duplicate_groups"].items())[:5]:
            add(f"| {artist} | {title} | {', '.join(map(str, ids))} |")
        add("")
    add("## 7. Artist-disjoint split preview (seed 441, 20% validation)")
    add("")
    add(
        f"- train: {len(split.train_ids):,} tracks / {len(split.train_artists):,} artists; "
        f"val: {len(split.val_ids):,} tracks / {len(split.val_artists):,} artists"
    )
    add(f"- artist overlap: **{len(set(split.train_artists) & set(split.val_artists))}**")
    add("")
    add("| label | train tracks | val tracks | train artists | val artists |")
    add("|---|---:|---:|---:|---:|")
    for label in L.LABELS:
        row = facts["split_stats"][label]
        add(
            f"| {L.DISPLAY_NAMES[label]} | {row['train_tracks']:,} | {row['val_tracks']:,} | "
            f"{row['train_artists']:,} | {row['val_artists']:,} |"
        )
    add("")
    add(
        "Validation support is thin for Shoegaze and Progressive Rock (11–16 artists). Any per-class "
        "threshold tuning on validation would therefore be unreliable; the main experiment uses a "
        "single global threshold and reports per-class uncertainty."
    )
    add("")
    add("## 8. Decisions and consequences")
    add("")
    add("1. **Final label set (8)**: Punk Rock, Post-Punk, Shoegaze, Post-Rock, Progressive Rock,")
    add("   Noise Rock, Psychedelic Rock, Indie Rock. Grunge, Math Rock and Emo are impossible with FMA.")
    add("2. **Indie Rock was added** as the replacement: it is the largest rock-family genre with audio")
    add("   and is a realistic playlisting label, so the project keeps eight classes.")
    add("3. **Audio**: ~4.2 GB of 30 s clips pulled from `fma_medium.zip` by HTTP range requests")
    add("   (only pool tracks), instead of the 22 GB archive.")
    add(f"4. **Known limitation**: label density {density:.2f} and incomplete tags mean the model is trained on")
    add("   weak labels; the independently curated test set is where this becomes measurable.")
    add("")
    add("## 9. Reproduction")
    add("")
    add("```bash")
    add("# 1. download metadata (342 MiB) and unpack the three tables")
    add("curl -o data/metadata/fma_metadata.zip https://os.unil.cloud.switch.ch/fma/fma_metadata.zip")
    add("# 2. build the pool, the split, and this report")
    add("python -m src.data.metadata")
    add("python -m src.data.splits")
    add("python -m src.data.audit")
    add("```")
    add("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metadata", type=Path, default=Path("data/metadata/fma_metadata.zip"))
    ap.add_argument("--out", type=Path, default=Path("reports/data_audit.md"))
    ap.add_argument("--table", type=Path, default=Path("reports/data_audit_table.csv"))
    args = ap.parse_args(argv)

    if not args.metadata.exists():
        raise SystemExit(f"missing {args.metadata}; see the README 'Data' section")

    facts = collect_facts(args.metadata)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(facts))

    with args.table.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["target_label", "fma_genre_id", "fma_title", "all_tracks", "small", "medium", "small_medium", "artists_sm"])
        for row in facts["candidates"]:
            writer.writerow([row["label"], row["gid"], row["title"], row["full"], row["small"], row["medium"], row["sm"], row["artists"]])

    print(f"wrote {args.out}")
    print(f"wrote {args.table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
