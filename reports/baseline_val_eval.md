# baseline on val

```
macro F1 0.306 | micro F1 0.404 | macro AP 0.259 | micro AP 0.386 | n=429

| label | precision | recall | f1 | support |
|---|---:|---:|---:|---:|
| punk_rock | 0.453 | 0.945 | 0.612 | 182 |
| post_punk | 0.118 | 0.393 | 0.181 | 61 |
| shoegaze | 0.094 | 0.429 | 0.154 | 7 |
| post_rock | 0.267 | 0.235 | 0.250 | 34 |
| progressive_rock | 0.152 | 0.250 | 0.189 | 40 |
| noise_rock | 0.213 | 0.514 | 0.302 | 37 |
| psychedelic_rock | 0.177 | 0.714 | 0.284 | 70 |
| indie_rock | 0.321 | 0.940 | 0.478 | 133 |
```

- empty predictions: 0 / 429
- labels per track: truth 1.31, predicted 3.43
- thresholds: 0.12
