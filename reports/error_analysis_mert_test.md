# Error analysis — mert_mlp on `test`

Thresholds: `0.07`

## Prediction density

| quantity | value |
|---|---|
| true labels per track | 1.05 |
| predicted labels per track | 2.70 |
| tracks with no predicted label | 1 |
| tracks with no true label | 0 |
| tracks with an exact label-set match | 10.7% |

## Per-label over/under-prediction

| label | true | predicted | TP | FP | FN |
|---|---:|---:|---:|---:|---:|
| Punk Rock | 16 | 28 | 14 | 14 | 2 |
| Post-Punk | 6 | 8 | 0 | 8 | 6 |
| Shoegaze | 5 | 12 | 0 | 12 | 5 |
| Post-Rock | 15 | 12 | 5 | 7 | 10 |
| Progressive Rock | 6 | 19 | 3 | 16 | 3 |
| Noise Rock | 3 | 6 | 0 | 6 | 3 |
| Psychedelic Rock | 2 | 28 | 2 | 26 | 0 |
| Indie Rock | 6 | 38 | 6 | 32 | 0 |

## Most confident false positives / negatives

### Punk Rock

False positives (score high, label absent):

- Pet Slimmers of the Year - I Am The Ocean — 0.863
- Alma Sideris - Castelli in aria — 0.697
- Pet Slimmers of the Year - Weir — 0.564

False negatives (label present, score low):

- Good Shade - Styrofoam — 0.000
- Antarctigo Vespucci - Breathless on DVD — 0.044

### Post-Punk

False positives (score high, label absent):

- Loss of a Child - Saturday Night Star — 0.278
- Detieti - Disorienteria — 0.163
- Rhetoric States - Bangkit dan Hancurkan — 0.135

False negatives (label present, score low):

- Bernie Bandicoot - Pleasures — 0.002
- The Forced Oscillations - On the road — 0.003
- The Forced Oscillations - Diaries — 0.007

### Shoegaze

False positives (score high, label absent):

- From the Sky - Position Of The Stars — 0.757
- Bernie Bandicoot - Pleasures — 0.366
- Pet Slimmers of the Year - Moravka — 0.230

False negatives (label present, score low):

- O.P.A.L. - Christin's Song — 0.000
- A Beautiful Machine - Fine — 0.001
- A Beautiful Machine - Under Glass — 0.002

### Post-Rock

False positives (score high, label absent):

- O.P.A.L. - Sleepless — 0.330
- Good Shade - Styrofoam — 0.254
- O.P.A.L. - Christin's Song — 0.237

False negatives (label present, score low):

- Fugue - How the Grass and Trees Became Enlightened — 0.000
- Loss of a Child - Saturday Night Star — 0.002
- Pet Slimmers of the Year - Weir — 0.006

### Progressive Rock

False positives (score high, label absent):

- Good Shade - Styrofoam — 0.682
- From the Sky - Electric Snow — 0.368
- O.P.A.L. - Christin's Song — 0.329

False negatives (label present, score low):

- Detieti - Milky Squid — 0.031
- Detieti - Reflective Architect — 0.044
- Alma Sideris - Castelli in aria — 0.050

### Noise Rock

False positives (score high, label absent):

- Jeff Rosenstock - WILL U STILL U — 0.630
- Fugue - The Sleep of Reason Produces Monsters — 0.474
- Pet Slimmers of the Year - Weir — 0.209

False negatives (label present, score low):

- Taras Bul'ba - Cranioterapia — 0.003
- Taras Bul'ba - Padiglione Zonda — 0.005
- Taras Bul'ba - Disformofobico — 0.064

### Psychedelic Rock

False positives (score high, label absent):

- Taras Bul'ba - Cranioterapia — 0.860
- Good Shade - Styrofoam — 0.835
- O.P.A.L. - Christin's Song — 0.778

### Indie Rock

False positives (score high, label absent):

- sleepmakeswaves - Exits To Nowhere — 0.859
- From the Sky - Position Of The Stars — 0.838
- Bernie Bandicoot - Pleasures — 0.750

## Confusion pairs

True label → a different label predicted on the same track (top 10):

| true | predicted instead | tracks |
|---|---|---:|
| Post-Rock | Indie Rock | 12 |
| Punk Rock | Indie Rock | 8 |
| Post-Rock | Psychedelic Rock | 7 |
| Punk Rock | Psychedelic Rock | 6 |
| Post-Rock | Shoegaze | 6 |
| Post-Rock | Punk Rock | 6 |
| Shoegaze | Psychedelic Rock | 5 |
| Progressive Rock | Indie Rock | 5 |
| Post-Rock | Post-Punk | 5 |
| Post-Rock | Progressive Rock | 5 |

These pairs are the qualitative answer to "which subgenre boundaries are hard":
a dominant confuser means the two genres share audio characteristics in this dataset,
not that the model is broken.

