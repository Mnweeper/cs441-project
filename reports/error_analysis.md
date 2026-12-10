# Error analysis — mert_mlp on `val`

Thresholds: `0.07`

## Prediction density

| quantity | value |
|---|---|
| true labels per track | 1.31 |
| predicted labels per track | 2.59 |
| tracks with no predicted label | 1 |
| tracks with no true label | 0 |
| tracks with an exact label-set match | 12.1% |

## Per-label over/under-prediction

| label | true | predicted | TP | FP | FN |
|---|---:|---:|---:|---:|---:|
| Punk Rock | 182 | 309 | 159 | 150 | 23 |
| Post-Punk | 61 | 160 | 17 | 143 | 44 |
| Shoegaze | 7 | 22 | 3 | 19 | 4 |
| Post-Rock | 34 | 24 | 10 | 14 | 24 |
| Progressive Rock | 40 | 75 | 14 | 61 | 26 |
| Noise Rock | 37 | 76 | 14 | 62 | 23 |
| Psychedelic Rock | 70 | 164 | 29 | 135 | 41 |
| Indie Rock | 133 | 280 | 115 | 165 | 18 |

## Most confident false positives / negatives

### Punk Rock

False positives (score high, label absent):

- The Men - Problems/Burning Up — 0.994
- The Men - Immaculada — 0.988
- The Unsacred Hearts - Heart of the City — 0.986

False negatives (label present, score low):

- Los Fancy Free - Hope — 0.004
- Night Beats - Satisfy Your Mind — 0.005
- Ceremony - Dream of Only You — 0.005

### Post-Punk

False positives (score high, label absent):

- Deerhunter - Cryptograms — 0.758
- The Fadeaways - (I Wanna Get Some) Action/That's The Way My Love Is — 0.702
- Los Fancy Free - High Society — 0.673

False negatives (label present, score low):

- The Soft Moon - Total Decay — 0.000
- Happy Refugees - Falling For You — 0.000
- The Unsacred Hearts - Secret Dakota Ring / No Chance — 0.000

### Shoegaze

False positives (score high, label absent):

- The Soft Moon - Parallels — 0.835
- Deerhunter - Hazel St — 0.453
- Deerhunter - Nothing Ever Happens — 0.410

False negatives (label present, score low):

- Depriver - Jakarta Seems Empty Without You Here — 0.003
- Depriver - Midnight Drive In An Empty Highway — 0.003
- Winter Drones - Winnie Cooper's Bones — 0.007

### Post-Rock

False positives (score high, label absent):

- Thulebasen - Thulebasen Live at FoEG — 0.426
- The Asound - Joan — 0.221
- Measles Mumps Rubella - Dynamic Disasters — 0.134

False negatives (label present, score low):

- I Drug Moy Gruzovik... - Sudyonyshko — 0.000
- I Drug Moy Gruzovik... - Zvuk Idyot — 0.000
- The Soft Moon - Into The Depths — 0.001

### Progressive Rock

False positives (score high, label absent):

- NewYX - Storm live at the Winston — 0.513
- Sultan - There Goes My Girl — 0.446
- Wankatorium - Battle Creek (Theme for Boiled Diet Soft Drinks) — 0.437

False negatives (label present, score low):

- Ed Saad - FRUSTRATED — 0.001
- Ed Saad - OVER FIVE YEARS — 0.001
- Ed Saad - HIT STOP WHEN YER DONE — 0.001

### Noise Rock

False positives (score high, label absent):

- Labasheeda - On Tippy Toes — 0.692
- Labasheeda - Fake Italian — 0.677
- Measles Mumps Rubella - Guns Don't Exist — 0.657

False negatives (label present, score low):

- The Men - Immaculada — 0.000
- Stealing Orchestra - O Gajo que trocava Deus por um — 0.001
- Fat Worm of Error - 03  Return of the Thin White Dook — 0.001

### Psychedelic Rock

False positives (score high, label absent):

- Black Bones - The Rattling Bones Of Gill Mc Gee — 0.866
- Cigarettes - Gimme Cigarette — 0.795
- BLOODHUFF - king crab — 0.761

False negatives (label present, score low):

- Night Beats - Useless Game — 0.000
- Spider Bags - Friday Night — 0.001
- The Paperhead - Do You Ever Think of Me / I Got Nightmares (Q65) / Dear Mr. Vacant — 0.003

### Indie Rock

False positives (score high, label absent):

- Happy Refugees - Falling For You — 0.989
- Strange Forces - Soul Window — 0.957
- The Soft Moon - Tiny Spiders — 0.929

False negatives (label present, score low):

- kasparhauser - Sounds of Sebring — 0.007
- Jared Mees & the Grown Children - Juicy Fruit — 0.007
- Schocholautte - Memorial Day — 0.011

## Confusion pairs

True label → a different label predicted on the same track (top 10):

| true | predicted instead | tracks |
|---|---|---:|
| Punk Rock | Indie Rock | 90 |
| Indie Rock | Punk Rock | 89 |
| Punk Rock | Post-Punk | 79 |
| Indie Rock | Psychedelic Rock | 51 |
| Psychedelic Rock | Indie Rock | 49 |
| Punk Rock | Psychedelic Rock | 47 |
| Indie Rock | Post-Punk | 47 |
| Psychedelic Rock | Punk Rock | 46 |
| Post-Punk | Punk Rock | 44 |
| Psychedelic Rock | Post-Punk | 37 |

These pairs are the qualitative answer to "which subgenre boundaries are hard":
a dominant confuser means the two genres share audio characteristics in this dataset,
not that the model is broken.

