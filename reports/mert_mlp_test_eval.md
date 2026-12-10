# mert_mlp on test

```
macro F1 0.207 | micro F1 0.286 | macro AP 0.279 | micro AP 0.289 | n=56

| label | precision | recall | f1 | support |
|---|---:|---:|---:|---:|
| punk_rock | 0.500 | 0.875 | 0.636 | 16 |
| post_punk | 0.000 | 0.000 | 0.000 | 6 |
| shoegaze | 0.000 | 0.000 | 0.000 | 5 |
| post_rock | 0.417 | 0.333 | 0.370 | 15 |
| progressive_rock | 0.158 | 0.500 | 0.240 | 6 |
| noise_rock | 0.000 | 0.000 | 0.000 | 3 |
| psychedelic_rock | 0.071 | 1.000 | 0.133 | 2 |
| indie_rock | 0.158 | 1.000 | 0.273 | 6 |
```

- empty predictions: 1 / 56
- labels per track: truth 1.05, predicted 2.70
- thresholds: 0.07
- excluded (unconfirmed annotations): 32
