# Fine-Grained Rock Subgenre Multi-Label Classification

CS 441 final project (Fall 2026). Given a 30 s clip of a rock song, predict which
of eight rock subgenres it belongs to — as a **multi-label** problem, because
genres overlap.

Labels (frozen after the data audit): Punk Rock, Post-Punk, Shoegaze, Post-Rock,
Progressive Rock, Noise Rock, Psychedelic Rock, Indie Rock.

Two models are compared on an independently curated test set:

| model | features | classifier | role |
|---|---|---|---|
| A | MFCC (20) mean+std pooling | one-vs-rest logistic regression | baseline |
| B | frozen MERT-v1-95M embeddings | small MLP, BCEWithLogitsLoss | proposed |

Primary metric: macro F1. Secondary: micro F1, per-label precision/recall/F1,
support, average precision, plus a paired bootstrap comparison.

> **Why eight labels and not ten?** Grunge, Math Rock and Emo do not exist in
> FMA's 163-genre taxonomy, and FMA is the only dataset with downloadable audio
> at this granularity. The evidence (counts, taxonomy lookup, free-form tag
> check) is in [`reports/data_audit.md`](reports/data_audit.md).

## Status

| stage | what | state |
|---|---|---|
| 0 | environment, repo layout, config | done, verified |
| 1 | data audit (`reports/data_audit.md`) | done, regenerable |
| 2 | pool, artist-disjoint split, audio preprocessing | done, tested |
| 2b | audio download by HTTP range extraction | done: 4,698/4,698 tracks, 4.3 GB |
| 3 | MFCC + logistic regression baseline | done: val macro F1 0.27–0.30, macro AP 0.24 (see `results/summary_val.md`) |
| 4 | MERT embedding extraction + cache | done on the 2,100-track shared comparison subset |
| 5 | MLP training | done: val macro F1 0.331, macro AP 0.294 on the 2,100-track shared subset |
| 6 | independent test-set evaluation | complete on 56 confirmed tracks across all eight genres ([results](reports/report_outline.md#6-results)) |
| 7 | report, figures, video | result tables, figures, and technical outline available |

Nothing in this repository reports numbers that were not computed from the data.

## 1. Environment

Verified working: Python 3.14.3, CPU only, 22 cores, 15 GB RAM.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/python -m pip install -r requirements.txt
```

Pinned versions that matter: `torch==2.15.0+cpu`, `transformers==4.57.6`,
`librosa==1.0.1`, `numba==0.68.1`, `scikit-learn==1.9.1`, `numpy==2.5.5`,
`pandas==3.1.1`. These are the first releases with CPython 3.14 wheels — do not
"just upgrade" blindly, and do not downgrade `numpy` below 2.

Two version traps, both already hit:

* **MERT is a remote-code model.** `from transformers import MERTModel` does not
  exist in 4.x *or* 5.x; the card loads it with
  `AutoModel.from_pretrained(..., trust_remote_code=True)`. transformers 5.x also
  reorganised the internals the remote code relies on, so we pin 4.57.6.
* **The Hugging Face cache must be writable.** In a sandboxed shell `~/.cache` may
  be read-only; set `HF_HOME=$PWD/.cache/huggingface` (it is git-ignored).
* **Matplotlib wants a writable config dir.** Set `MPLCONFIGDIR=$PWD/.cache/matplotlib`
  to avoid a font-cache rebuild on every run.

For long MERT extraction runs, also pin the thread pools: `OMP_NUM_THREADS=11` plus
`--threads 11`, and the code sets `torch.set_num_interop_threads(1)`. Without that,
two extraction processes end up with 40+ threads on 22 cores and run *slower*.

If pip complains about a read-only cache in a sandboxed shell, redirect it:

```bash
TMPDIR=$PWD/.tmp PIP_CACHE_DIR=$PWD/.cache/pip .venv/bin/python -m pip install -r requirements.txt
```

## 2. Data

Nothing large is committed. To rebuild everything from scratch:

```bash
mkdir -p data/metadata data/raw data/processed
# 1. FMA metadata, 342 MiB (contains tracks.csv, genres.csv, raw_tracks.csv)
curl -o data/metadata/fma_metadata.zip https://os.unil.cloud.switch.ch/fma/fma_metadata.zip

# 2. training pool: tracks in fma_small/fma_medium that carry >=1 final label
.venv/bin/python -m src.data.metadata          # -> data/processed/pool.csv (4,698 tracks)

# 3. artist-disjoint 80/20 split, fixed seed
.venv/bin/python -m src.data.splits            # -> data/processed/splits.json

# 4. regenerate the audit report from metadata
.venv/bin/python -m src.data.audit             # -> reports/data_audit.md
```

### 2b. Audio (~4.2 GB instead of 22 GB)

The FMA mirror gives ~0.6 MB/s, so downloading `fma_medium.zip` (22 GB) would
take ~11 h. Only the pool tracks are needed, so `src.data.download` reads the zip
central directory with HTTP range requests and fetches just those members:

```bash
.venv/bin/python -m src.data.download --workers 6 --out data/raw/fma_medium
```

It is resumable: existing complete files are skipped, `.part` files are ignored
and re-fetched. Every member is verified against the zip's size and CRC32.
Afterwards `data/raw/audio_index.csv` records what is on disk.

## 3. Commands

```bash
# tests (no network needed)
.venv/bin/python -m pytest tests/ -q

# baseline: MFCC + logistic regression, validation metrics
.venv/bin/python -m src.train --model baseline

# smoke run on 40/15 tracks to check the plumbing only
.venv/bin/python -m src.train --model baseline --smoke

# stage 4: extract frozen MERT embeddings once (resumable, cached to .npz)
HF_HOME=$PWD/.cache/huggingface .venv/bin/python -m src.features.mert --limit 8   # smoke
HF_HOME=$PWD/.cache/huggingface .venv/bin/python -m src.features.mert            # all pool tracks

# stage 5: MLP on the cached embeddings
.venv/bin/python -m src.train --model mert_mlp
```

To add a hand-curated test song (clips 30 s and appends a validated manifest row):

```bash
.venv/bin/python scripts/add_test_song.py --audio ~/Music/song.flac \
    --artist "Slowdive" --title "Alison" --source bandcamp --start 62 \
    --labels shoegaze,indie_rock --status confirmed
.venv/bin/python -m src.data.testset --manifest data/test/manifest.csv   # validate + leakage check
```

The independent test set uses official public downloads and cross-checked genre
evidence. Its per-track download URLs, licensing information, annotation status,
and sources are recorded in [reports/test_sources.csv](reports/test_sources.csv).
With the saved checkpoints and validation results in place, rebuild the clips and
run both models from the repository root:

```bash
.venv/bin/python scripts/curate_test_set.py reports/test_sources.csv
.venv/bin/python -m src.data.testset --manifest data/test/manifest.csv
.venv/bin/python -m src.evaluate --model baseline --split test
HF_HOME=$PWD/.cache/huggingface .venv/bin/python -m src.evaluate --model mert_mlp --split test
```

The curation script uses FFmpeg to pick a 30-second window near the track
midpoint and to avoid quiet stretches. The manifest preserves the starting time
in the original recording. Both test models read the extracted clip from its
first sample. Tracks flagged `partial` or `uncertain` are excluded from the
reported comparison.

Training writes `results/<model>_val.json` (or `results/mert_mlp_val.json`) with
the full configuration, per-label metrics, chosen thresholds, and the validation
predictions. Model artifacts go to `results/models/`.

Thresholds are chosen on validation only (`fixed` 0.5, `val_global`, or
`val_per_class`) and stored next to the model; the test set never influences them.

## 4. Layout

```
configs/config.yaml        paths, labels, hyperparameters, seeds
src/data/labels.py         the 8-label space, FMA id mapping, encoding
src/data/metadata.py       FMA metadata loading, pool construction
src/data/audit.py          generates reports/data_audit.md
src/data/splits.py         artist-disjoint train/val split
src/data/preprocessing.py  load/mono/resample/fix-length/window
src/data/download.py       HTTP-range zip member extraction
src/features/mfcc.py       MFCC + statistical pooling
src/features/mert.py       frozen MERT-v1-95M embeddings + cache
src/models/baseline.py     one-vs-rest logistic regression
src/models/mlp.py          MLP on frozen embeddings, early stopping
src/metrics.py             macro/micro F1, AP, thresholding, paired bootstrap
src/train.py               training entry point
scripts/audit_preview.py   quick metadata-only label feasibility check
reports/                   data audit + generated tables
tests/                     manifest, metric, model, and data pipeline tests
```

Use `src.evaluate` for validation and test metrics and `src.predict` for
inference on one audio file.

## 5. Reproducibility

* one seed (`project.seed: 441`) drives the split, MLP init, and bootstrap;
* the split manifest (`data/processed/splits.json`) is persisted, not recomputed;
* feature caches are keyed by configuration and regenerated with `--force`;
* splits are artist-disjoint (verified by a test), and the curated test set will be
  checked against the training manifests before any final number is produced.

## 6. Known limitations (honest list)

* FMA tags are weak labels: a missing tag is not a verified negative, and label
  density is only ~1.23 labels per track.
* Shoegaze and Progressive Rock have few validation positives (16 and 11 artists),
  so per-class threshold tuning is not trustworthy for them.
* Training audio is 30 s mp3 clips at 44.1 kHz (released by FMA), not full tracks;
  MERT sees 10 s windows mean-pooled to one embedding per clip.
* CPU-only: the frozen encoder is evaluated once and cached, never fine-tuned.
