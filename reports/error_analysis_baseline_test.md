# Error analysis — baseline on `test`

Thresholds: `0.12`

## Prediction density

| quantity | value |
|---|---|
| true labels per track | 1.05 |
| predicted labels per track | 3.27 |
| tracks with no predicted label | 0 |
| tracks with no true label | 0 |
| tracks with an exact label-set match | 3.6% |

## Per-label over/under-prediction

| label | true | predicted | TP | FP | FN |
|---|---:|---:|---:|---:|---:|
| Punk Rock | 16 | 50 | 16 | 34 | 0 |
| Post-Punk | 6 | 18 | 0 | 18 | 6 |
| Shoegaze | 5 | 5 | 0 | 5 | 5 |
| Post-Rock | 15 | 6 | 3 | 3 | 12 |
| Progressive Rock | 6 | 10 | 3 | 7 | 3 |
| Noise Rock | 3 | 9 | 0 | 9 | 3 |
| Psychedelic Rock | 2 | 37 | 2 | 35 | 0 |
| Indie Rock | 6 | 48 | 6 | 42 | 0 |

## Most confident false positives / negatives

### Punk Rock

False positives (score high, label absent):

- Detieti - Milky Squid — 0.665
- O.P.A.L. - Sleepless — 0.615
- Alma Sideris - Castelli in aria — 0.596

### Post-Punk

False positives (score high, label absent):

- Loss of a Child - Saturday Night Star — 0.536
- Fugue - The Sleep of Reason Produces Monsters — 0.402
- Detieti - Disorienteria — 0.329

False negatives (label present, score low):

- The Forced Oscillations - The past day — 0.024
- The Forced Oscillations - Diaries — 0.024
- The Forced Oscillations - On the road — 0.061

### Shoegaze

False positives (score high, label absent):

- sleepmakeswaves - Exits To Nowhere — 0.397
- From the Sky - When The Sun Sets The Clouds On Fire — 0.289
- From the Sky - Electric Snow — 0.285

False negatives (label present, score low):

- O.P.A.L. - Sleepless — 0.023
- A Beautiful Machine - Shining — 0.036
- A Beautiful Machine - Fine — 0.050

### Post-Rock

False positives (score high, label absent):

- Taras Bul'ba - Padiglione Zonda — 0.296
- Detieti - Reflective Architect — 0.155
- Taras Bul'ba - Cranioterapia — 0.126

False negatives (label present, score low):

- Loss of a Child - Saturday Night Star — 0.000
- Loss of a Child - Are You Watching Closely? — 0.003
- Loss of a Child - Black Snow — 0.009

### Progressive Rock

False positives (score high, label absent):

- O.P.A.L. - Sleepless — 0.234
- Fugue - The Sleep of Reason Produces Monsters — 0.178
- Rhetoric States - Bangkit dan Hancurkan — 0.159

False negatives (label present, score low):

- Detieti - Reflective Architect — 0.073
- Alma Sideris - Anime tremano — 0.089
- Detieti - Milky Squid — 0.110

### Noise Rock

False positives (score high, label absent):

- Loss of a Child - Saturday Night Star — 0.393
- The Kuda - Mistery Torpedo — 0.391
- Fugue - How the Grass and Trees Became Enlightened — 0.274

False negatives (label present, score low):

- Taras Bul'ba - Cranioterapia — 0.001
- Taras Bul'ba - Disformofobico — 0.037
- Taras Bul'ba - Padiglione Zonda — 0.060

### Psychedelic Rock

False positives (score high, label absent):

- O.P.A.L. - Christin's Song — 0.773
- Good Shade - Styrofoam — 0.666
- A Beautiful Machine - Shining — 0.419

### Indie Rock

False positives (score high, label absent):

- Bernie Bandicoot - Daggett — 0.763
- Bernie Bandicoot - The Heart Of Japan — 0.661
- Fugue - How the Grass and Trees Became Enlightened — 0.608

## Confusion pairs

True label → a different label predicted on the same track (top 10):

| true | predicted instead | tracks |
|---|---|---:|
| Post-Rock | Punk Rock | 13 |
| Post-Rock | Indie Rock | 13 |
| Punk Rock | Indie Rock | 12 |
| Punk Rock | Psychedelic Rock | 11 |
| Post-Rock | Post-Punk | 8 |
| Post-Rock | Psychedelic Rock | 8 |
| Post-Punk | Indie Rock | 6 |
| Indie Rock | Punk Rock | 6 |
| Post-Punk | Punk Rock | 5 |
| Shoegaze | Punk Rock | 5 |

These pairs are the qualitative answer to "which subgenre boundaries are hard":
a dominant confuser means the two genres share audio characteristics in this dataset,
not that the model is broken.

