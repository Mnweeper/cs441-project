# Data Audit — FMA metadata vs. the rock subgenre label set

Generated 2026-11-26 21:57 CST by `python -m src.data.audit`.

Every number below is computed from the metadata archive; regenerate this file to verify it.

## 1. Source inventory

| item | value |
|---|---|
| archive | `data/metadata/fma_metadata.zip` |
| sha256 | `d9527a5297a65da31c5676484d5047c3e2b8a8060ce72a46e26158be736bf265` |
| genre taxonomy | 163 genres |
| tracks (all) | 106,574 |
| tracks with 30 s audio released (`small`) | 8,000 |
| tracks with 30 s audio released (`medium`) | 17,000 |
| tracks whose full-length audio would need `fma_large` | 81,574 |

Only the `small` and `medium` subsets ship 30 s mp3 clips that we can download in reasonable time; that leaves **25,000** tracks of usable audio. `fma_large` (93 GB) was rejected on bandwidth grounds (mirror measured at ~0.6 MB/s).

## 2. Candidate label → FMA tag mapping

Counts are *track-level* (the `genres` column of `tracks.csv`), not album-level.

| target label | FMA genre | id | all tracks | small | medium | small+medium | artists (s+m) | decision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Punk Rock | Punk | 25 | 5,421 | 167 | 1,871 | **2,038** | 416 | keep |
| Post-Punk | Post-Punk | 89 | 1,858 | 87 | 558 | **645** | 149 | keep |
| Shoegaze | Shoegaze | 359 | 762 | 24 | 205 | **229** | 78 | keep |
| Post-Rock | Post-Rock | 26 | 1,477 | 94 | 266 | **360** | 71 | keep |
| Progressive Rock | Progressive | 98 | 795 | 65 | 212 | **277** | 58 | keep |
| Noise Rock | Noise-Rock | 53 | 1,866 | 32 | 270 | **302** | 88 | keep |
| Psychedelic Rock | Psych-Rock | 58 | 2,502 | 69 | 555 | **624** | 131 | keep |
| Indie Rock | Indie-Rock | 66 | 5,432 | 219 | 1,074 | **1,293** | 300 | keep |
| Grunge | — | — | 0 | 0 | 0 | **0** | 0 | **absent** |
| Math Rock | — | — | 0 | 0 | 0 | **0** | 0 | **absent** |
| Emo | — | — | 0 | 0 | 0 | **0** | 0 | **absent** |

## 3. Evidence for the dropped genres

The proposal listed ten genres. Three of them cannot be trained on FMA data:

| proposed genre | taxonomy match in the 163-genre list | rows with a free-form tag mention |
|---|---|---|
| Grunge | none | 0 |
| Math Rock | none | 0 |
| Emo | none | 0 |

A free-form tag mention is not a label: it is a crowd-sourced string on a handful of tracks, with no guaranteed completeness, so it cannot support a supervised class. These three genres were therefore dropped rather than remapped onto a neighbouring genre (e.g. grunge → Loud-Rock), which would silently redefine the task.

### Alternative genres available in FMA (rock family)

| FMA genre | id | small+medium | artists |
|---|---:|---:|---:|
| Indie-Rock | 66 | 1,293 | 300 |
| Garage | 85 | 1,334 | 239 |
| Power-Pop | 111 | 545 | 74 |
| Hardcore | 109 | 620 | 116 |
| No Wave | 71 | 147 | 32 |
| Space-Rock | 113 | 157 | 26 |
| Krautrock | 36 | 82 | 14 |
| Loud-Rock | 45 | 155 | 43 |

## 4. Annotation semantics

FMA's genres are inherited from Free Music Archive's own taxonomy: album-level tags were
propagated to tracks, and `genre_top` is the top-level ancestor. Two consequences matter:

| label | tracks with the tag at track level | tracks if album-level tags are also counted |
|---|---:|---:|
| Punk Rock | 2,038 | 3,319 |
| Post-Punk | 645 | 645 |
| Shoegaze | 229 | 229 |
| Post-Rock | 360 | 517 |
| Progressive Rock | 277 | 277 |
| Noise Rock | 302 | 394 |
| Psychedelic Rock | 624 | 624 |
| Indie Rock | 1,293 | 1,293 |

Album-level propagation changes two labels materially (Punk Rock +63%, Post-Rock +44%) and leaves the rest untouched, which tells us that tags were assigned at the album level and inherited by tracks in some cases. We deliberately use **track-level tags only**: it is the stricter definition, it keeps all clips of an album in the same split, and it avoids training on a label that no individual track actually carries.

More importantly, **an absent tag is not a verified negative**: FMA annotators tagged albums against a 163-genre vocabulary, so a shoegaze track may carry only `Indie-Rock`. This caps achievable recall and is reported as a limitation rather than silently repaired.

## 5. Training pool and weak-label policy

- pool: **4,698 tracks / 1,003 artists**
- labels per track: {1: 3739, 2: 863, 3: 81, 4: 15}
- label density: **1.23** labels per track
- Rock-tagged tracks in `small`+`medium` that carry none of the eight labels: **2,405** of 7,103 — excluded from the pool

Policy, chosen for simplicity and documented openly:

1. **Positive**: the track carries at least one of the eight labels.
2. **Negative**: within the pool, an untagged label counts as 0. This is weak supervision —
   FMA tags are incomplete — and it caps achievable recall.
3. **Excluded**: tracks with none of the eight labels are not used at all, because including
   them as all-negative would inject verified-looking negatives that are probably wrong.
4. No masked loss in the main experiment; it is listed as an optional ablation.

| label | positives in pool |
|---|---:|
| Punk Rock | 2,038 |
| Post-Punk | 645 |
| Shoegaze | 229 |
| Post-Rock | 360 |
| Progressive Rock | 277 |
| Noise Rock | 302 |
| Psychedelic Rock | 624 |
| Indie Rock | 1,293 |

### Co-occurrence (top 10 pairs)

| pair | tracks |
|---|---:|
| Indie Rock + Shoegaze | 135 |
| Indie Rock + Punk Rock | 126 |
| Post-Punk + Punk Rock | 120 |
| Indie Rock + Post-Punk | 107 |
| Noise Rock + Punk Rock | 79 |
| Indie Rock + Post-Rock | 76 |
| Indie Rock + Psychedelic Rock | 71 |
| Progressive Rock + Psychedelic Rock | 50 |
| Psychedelic Rock + Punk Rock | 47 |
| Post-Rock + Progressive Rock | 47 |

## 6. Artist structure and duplicate risk

- artists with exactly one track: 270
- median tracks per artist: 3, max: 52
- largest artists: 2915 (52 tracks), 4925 (47 tracks), 10023 (46 tracks), 21946 (44 tracks), 20584 (35 tracks)

- duplicate (artist, title) groups inside the pool: **81** covering 183 tracks. Re-uploads and compilations are a real risk for leakage, so the split is by artist and the test set is checked against these keys.

Examples:

| artist | title | track ids |
|---|---|---|
| the shamblers | dog jobs | 4172, 31313 |
| the cute lepers | out of order | 5237, 53735 |
| the cute lepers | fall to pieces | 5245, 53736 |
| the cute lepers | young hearts | 5258, 53744 |
| measles mumps rubella | get your mind right | 17321, 17855 |

## 7. Artist-disjoint split preview (seed 441, 20% validation)

- train: 3,778 tracks / 802 artists; val: 920 tracks / 201 artists
- artist overlap: **0**

| label | train tracks | val tracks | train artists | val artists |
|---|---:|---:|---:|---:|
| Punk Rock | 1,616 | 422 | 329 | 87 |
| Post-Punk | 538 | 107 | 120 | 29 |
| Shoegaze | 185 | 44 | 62 | 16 |
| Post-Rock | 290 | 70 | 57 | 14 |
| Progressive Rock | 233 | 44 | 47 | 11 |
| Noise Rock | 243 | 59 | 71 | 17 |
| Psychedelic Rock | 485 | 139 | 103 | 28 |
| Indie Rock | 1,009 | 284 | 237 | 63 |

Validation support is thin for Shoegaze and Progressive Rock (11–16 artists). Any per-class threshold tuning on validation would therefore be unreliable; the main experiment uses a single global threshold and reports per-class uncertainty.

## 8. Decisions and consequences

1. **Final label set (8)**: Punk Rock, Post-Punk, Shoegaze, Post-Rock, Progressive Rock,
   Noise Rock, Psychedelic Rock, Indie Rock. Grunge, Math Rock and Emo are impossible with FMA.
2. **Indie Rock was added** as the replacement: it is the largest rock-family genre with audio
   and is a realistic playlisting label, so the project keeps eight classes.
3. **Audio**: ~4.2 GB of 30 s clips pulled from `fma_medium.zip` by HTTP range requests
   (only pool tracks), instead of the 22 GB archive.
4. **Known limitation**: label density 1.23 and incomplete tags mean the model is trained on
   weak labels; the independently curated test set is where this becomes measurable.

## 9. Reproduction

```bash
# 1. download metadata (342 MiB) and unpack the three tables
curl -o data/metadata/fma_metadata.zip https://os.unil.cloud.switch.ch/fma/fma_metadata.zip
# 2. build the pool, the split, and this report
python -m src.data.metadata
python -m src.data.splits
python -m src.data.audit
```

