| Run | Requests | Non-200 | Pods created | Ready pods, max | First request → first pod Ready [s] | First request → 3 pods Ready for the first time [s] | p50 at 3 req/s, first / second half of the level [ms] | Last response → last pod terminating [s] | Last response → zero pods [s] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2536 | 0 | 148 | 3 | 3.9 | 467 | 2467 / 2450 | 6 | 38 |
| 1 | 2376 | 0 | 163 | 3 | 3.5 | 28 | 2003 / 2811 | 7 | 38 |
| 2 | 2353 | 0 | 152 | 3 | 2.9 | 245 | 2641 / 3004 | 8 | 39 |
