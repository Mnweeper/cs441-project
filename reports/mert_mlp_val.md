# mert_mlp on val

```
macro F1 0.236 | micro F1 0.292 | macro AP 0.297 | micro AP 0.362 | n=137

| label | precision | recall | f1 | support |
|---|---:|---:|---:|---:|
| punk_rock | 0.484 | 0.969 | 0.646 | 64 |
| post_punk | 0.108 | 1.000 | 0.195 | 12 |
| shoegaze | 0.000 | 0.000 | 0.000 | 0 |
| post_rock | 0.008 | 1.000 | 0.016 | 1 |
| progressive_rock | 0.023 | 1.000 | 0.044 | 3 |
| noise_rock | 0.035 | 0.429 | 0.065 | 7 |
| psychedelic_rock | 0.150 | 0.905 | 0.257 | 21 |
| indie_rock | 0.504 | 0.985 | 0.667 | 66 |
```

- empty predictions: 0 / 137
- labels per track: truth 1.27, predicted 6.99
- thresholds: 0.27
