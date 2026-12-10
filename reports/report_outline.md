# Final report — outline and drafted methodology

> Working outline with measured validation and independent test results.

## 1. Application and motivation
- Input: a 30 s clip from a rock song. Output: one probability per rock subgenre (multi-label).
- User: listeners/playlist curators whose streaming metadata stops at "rock"/"alt-rock".
- Why ML: subgenre boundaries depend on guitar tone, distortion, rhythm section, production —
  combinations that rules cannot express, and artist-level tags are too coarse for track-level search.

## 2. ML problem
- Multi-label classification, 8 labels, sigmoid + BCEWithLogitsLoss (not softmax: genres overlap).
- Metric: macro F1 (primary, every subgenre counts equally), micro F1, per-label P/R/F1/support,
  average precision; paired bootstrap for "is model B significantly better than A".
- Thresholds convert probabilities to labels; they are selected on validation only.

## 3. Data
### 3.1 Training data (FMA)
- 106,574 tracks, 163-genre taxonomy; only `small`+`medium` ship downloadable 30 s clips (25,000).
- Audit result: of the 10 proposed genres, Grunge / Math Rock / Emo do not exist in FMA at all;
  the retained 8 labels cover 4,698 tracks / 1,003 artists (see `reports/data_audit.md`).
- Weak-label policy: positive = tag present; within-pool absence = 0; tracks with none of the 8
  labels excluded rather than forced to all-negative. Label density 1.23 labels/track.
- Artist-disjoint 80/20 split (seed 441): 3778/4,698 train and 920 validation pool
  tracks, 802/201 artists, zero overlap.
- **Compute budget**: MERT embeddings were extracted for 2,100 of the 4,698 pool tracks (CPU-only machine,
  3.75 s/track). Both models are therefore trained on the *same* 2,100 tracks (1,671 train / 429 val) so the
  comparison is not confounded by data volume; the baseline was additionally run on the full pool as a
  reference (macro F1 0.30, macro AP 0.24 — no better, so the subset is not a handicap).

### 3.2 Audio pipeline
- FMA 30 s mp3 (44.1 kHz stereo) → mono → resampled per extractor: 22,050 Hz (MFCC), 24,000 Hz (MERT).
- Fixed-length clips, silent/corrupt files rejected with a recorded reason (4 tracks failed decoding).
- MERT: 10 s windows (3 per clip) → per-window time-pooled embedding → mean over windows.

### 3.3 Independent test set

- We collected 88 studio recordings from 33 credited artists by choosing individual public
  releases from netlabel catalogs and publisher-authorized downloads. The sample was designed
  for the project's eight genres. Normalized artist and recording names were checked against
  the frozen FMA metadata. The check found no overlaps in the final manifest.
- The proposal planned manual listening. The final procedure used AI-assisted evidence review
  against original release information and independent reviews or genre databases. Each row
  lists the evidence and download permission. Release-level genre evidence is identified in
  the notes. Multiple tags were assigned where the evidence supported them.
- The main comparison uses 56 confirmed tracks from 20 artists. The other 32 tracks have
  partial annotations and were excluded. The confirmed set includes all eight genres.
  The counts are 16 Punk Rock, 6 Post-Punk, 5 Shoegaze, 15 Post-Rock, 6 Progressive
  Rock, 3 Noise Rock, 2 Psychedelic Rock, and 6 Indie Rock. Some tracks count toward
  more than one genre.
- A fixed amplitude rule chose the 30-second interval nearest the middle of each track,
  with up to two quiet seconds and active endpoints. We verified the duration and a
  distinct file hash for all 88 clips and froze the manifest before scoring the final sample.
  The selection, evidence, and offsets are recorded in [test_sources.csv](test_sources.csv).

## 4. Models
- **A (baseline)**: MFCC(20) mean+std (40 dims) → StandardScaler (fit on train) → one logistic
  regression per genre (OvR). Variants: class weighting, C, threshold operating point.
- **B (proposed)**: frozen MERT-v1-95M (remote code, 24 kHz, 12×768, 75 Hz) → 768-d clip embedding
  → MLP(768→128→ReLU→Dropout 0.4→8) → BCEWithLogitsLoss, Adam lr 1e-3, early stopping on val macro AP.
  Encoder frozen (`eval`, `no_grad`), embeddings cached once.

## 5. Experiments (validation, no test data involved)
| run | n_train | thresholds | macro F1 | micro F1 | macro AP | labels/track |
|---|---:|---|---:|---:|---:|---:|
| baseline, unweighted, tuned thr | 1,671 | 0.12 | 0.306 | 0.404 | 0.259 | 3.43 |
| baseline, `class_weight=balanced` | 1,671 | 0.44 | 0.291 | 0.331 | 0.264 | 3.67 |
| MERT+MLP (tuned on val) | 1,671 | 0.07 | 0.331 | 0.431 | 0.294 | 2.59 |

- Thresholds: 0.5 is a bad operating point for both models (macro F1 0.09 / 0.18); tuned thresholds are
  chosen on validation only, from a 0.01–0.95 grid, and stored with each model.
- The MERT MLP config (dropout 0.4, weight decay 1e-4, early stopping on validation macro AP) was chosen
  from 6 configurations on validation (`scripts/sweep_mlp.py`, `results/sweep_mlp.json`); the baseline had
  2 configurations (weighted / unweighted). The test set was not used for any of this.

**Paired bootstrap (corpus-level macro F1, 2,000 resamples):** difference
+0.025 with 95% CI [-0.012, +0.064], p = 0.216.
The MLP is better on validation but **not significantly better** with 429 validation tracks — the independent
test set is the intended decider, and the report will say so rather than over-claiming from validation.

## 6. Results

Both models ran on the same 56 confirmed clips using their validation-selected thresholds.

| Model | Threshold | Macro F1 | Micro F1 | Macro AP |
|---|---:|---:|---:|---:|
| MFCC + logistic regression | 0.12 | 0.184 | 0.248 | 0.224 |
| MERT + MLP | 0.07 | 0.207 | 0.286 | 0.279 |

The estimated macro F1 difference was +0.023. The 95% confidence interval from
2,000 paired artist-level bootstrap samples was [−0.015, +0.063] with p = 0.254.
The improvement is statistically inconclusive for this sample.
[Baseline results](baseline_test_eval.md) · [MERT results](mert_mlp_test_eval.md) ·
[Paired comparison](comparison_test.json)

Both models scored lower on the independent set than on validation. The MERT model
improved Punk Rock F1 from 0.485 to 0.636 and Post-Rock F1 from 0.286 to 0.370.
The baseline had higher Progressive Rock F1, 0.375 versus 0.240.
[Per-label comparison](figures/per_label_f1_compare_test.png)

## 7. Error analysis
- Generated by `python -m src.analysis --model mert_mlp --split val` into `reports/error_analysis.md`:
  confident false positives/negatives per label plus the top confusion pairs.
- Both models made over two predicted genre assignments per track on average (3.27 for
  the baseline and 2.70 for MERT). The reference annotations averaged 1.05.
  Both models had zero true positives on Post-Punk, Shoegaze, and Noise Rock.
  [Baseline error analysis](error_analysis_baseline_test.md) ·
  [MERT error analysis](error_analysis_mert_test.md)

## 8. Limitations
- Weak labels cap recall; 3 of 10 proposed genres dropped for lack of data.
- 30 s clips, not full songs; MERT sees 10 s windows.
- CPU-only compute budget limited the number of embedded tracks.
- The confirmed sample fell short of the roughly 100-track target and is uneven across genres.
  The two Psychedelic Rock tracks and three Noise Rock tracks each come from a single artist.
  These per-class estimates describe this sample and provide limited evidence about new artists.
- Public genre metadata can omit secondary genres. Some scored false positives may be plausible
  interpretations of those tracks. Recall and precision therefore measure agreement with the
  evidence-backed labels.

## 9. Reproducibility
- Seeds, split manifest, cached features, and every command are in `README.md`.
- Rebuilding from the source table reproduced all 88 audio clip hashes and
  the exact test manifest in a separate directory.
