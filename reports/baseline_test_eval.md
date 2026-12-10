# baseline on test

```
macro F1 0.184 | micro F1 0.248 | macro AP 0.224 | micro AP 0.219 | n=56

| label | precision | recall | f1 | support |
|---|---:|---:|---:|---:|
| punk_rock | 0.320 | 1.000 | 0.485 | 16 |
| post_punk | 0.000 | 0.000 | 0.000 | 6 |
| shoegaze | 0.000 | 0.000 | 0.000 | 5 |
| post_rock | 0.500 | 0.200 | 0.286 | 15 |
| progressive_rock | 0.300 | 0.500 | 0.375 | 6 |
| noise_rock | 0.000 | 0.000 | 0.000 | 3 |
| psychedelic_rock | 0.054 | 1.000 | 0.103 | 2 |
| indie_rock | 0.125 | 1.000 | 0.222 | 6 |
```

- empty predictions: 0 / 56
- labels per track: truth 1.05, predicted 3.27
- thresholds: 0.12
- excluded (unconfirmed annotations): 32
