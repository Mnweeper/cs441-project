# baseline on val

```
macro F1 0.271 | micro F1 0.326 | macro AP 0.244 | micro AP 0.253 | n=920

| label | precision | recall | f1 | support |
|---|---:|---:|---:|---:|
| punk_rock | 0.549 | 0.675 | 0.606 | 422 |
| post_punk | 0.144 | 0.477 | 0.221 | 107 |
| shoegaze | 0.075 | 0.523 | 0.132 | 44 |
| post_rock | 0.161 | 0.571 | 0.252 | 70 |
| progressive_rock | 0.080 | 0.500 | 0.138 | 44 |
| noise_rock | 0.119 | 0.746 | 0.206 | 59 |
| psychedelic_rock | 0.173 | 0.403 | 0.242 | 139 |
| indie_rock | 0.341 | 0.408 | 0.372 | 284 |
```

- empty predictions: 0 / 920
- labels per track: truth 1.27, predicted 2.97
- thresholds: 0.5
