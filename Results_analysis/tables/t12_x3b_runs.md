| Run | Requests | Non-200 | Pods created | Ready pods, max | First request → first pod Ready [s] | First request → 3 pods Ready for the first time [s] | p50 at 3 req/s, first / second half of the level [ms] | Last response → last pod terminating [s] | Last response → zero pods [s] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2536 | 0 | 148 | 3 | 3.5 | 468 | 2669 / 2496 | 7 | 38 |
| 1 | 2376 | 0 | 173 | 3 | 3.4 | 292 | 1924 / 2632 | 7 | 38 |
| 2 | 2353 | 0 | 166 | 3 | 3.5 | 354 | 3218 / 3058 | 8 | 39 |
