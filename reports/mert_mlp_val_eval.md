# mert_mlp on val

```
macro F1 0.331 | micro F1 0.431 | macro AP 0.294 | micro AP 0.422 | n=429

| label | precision | recall | f1 | support |
|---|---:|---:|---:|---:|
| punk_rock | 0.515 | 0.874 | 0.648 | 182 |
| post_punk | 0.106 | 0.279 | 0.154 | 61 |
| shoegaze | 0.136 | 0.429 | 0.207 | 7 |
| post_rock | 0.417 | 0.294 | 0.345 | 34 |
| progressive_rock | 0.187 | 0.350 | 0.243 | 40 |
| noise_rock | 0.184 | 0.378 | 0.248 | 37 |
| psychedelic_rock | 0.177 | 0.414 | 0.248 | 70 |
| indie_rock | 0.411 | 0.865 | 0.557 | 133 |
```

- empty predictions: 1 / 429
- labels per track: truth 1.31, predicted 2.59
- thresholds: 0.07
