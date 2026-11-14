| Direction | Offered rate [req/s] | Requests (3 runs) | Achieved rate [req/s] | Non-200 | Latency p50 [ms] | Latency p95 [ms] | Requests with no Ready pod | Ready pods, time mean | Time with 0 Ready pods | Ready pods, max | Pods expected ⌈λS / 0.7⌉, capped at 3 | Existing pods, time mean | Pod starts per minute | Existing pod·s per request | Standing pod (minReplicas 1): pod·s per request |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| up | 0.0167 | 14 | 0.019 | 0 | 4399 | 5419 | 86 % | 0.20 | 88 % | 2 | 1 | 1.32 | 1.9 | 67.9 | 51.4 |
| up | 0.1 | 82 | 0.114 | 0 | 1761 | 4921 | 51 % | 0.77 | 48 % | 3 | 1 | 3.72 | 5.6 | 32.6 | 8.8 |
| up | 0.5 | 373 | 0.518 | 0 | 974 | 3005 | 4 % | 1.32 | 4 % | 3 | 1 | 4.50 | 6.2 | 8.7 | 1.9 |
| up | 1 | 716 | 0.994 | 0 | 991 | 3309 | 0 % | 1.77 | 0 % | 3 | 2 | 5.20 | 6.2 | 5.2 | 1.0 |
| up | 2 | 1426 | 1.981 | 0 | 1105 | 3127 | 0 % | 2.73 | 0 % | 3 | 3 | 3.99 | 2.2 | 2.0 | – (above one pod's capacity) |
| up | 3 | 2100 | 2.917 | 0 | 2621 | 6534 | 0 % | 2.99 | 0 % | 3 | 3 | 3.04 | 0.0 | 1.0 | – (above one pod's capacity) |
| down | 2 | 1435 | 1.993 | 0 | 1110 | 2744 | 0 % | 2.80 | 0 % | 3 | 3 | 3.69 | 1.7 | 1.9 | – (above one pod's capacity) |
| down | 1 | 723 | 1.004 | 0 | 980 | 3796 | 0 % | 1.96 | 0 % | 3 | 2 | 4.75 | 5.2 | 4.7 | 1.0 |
| down | 0.5 | 326 | 0.453 | 0 | 970 | 3725 | 7 % | 1.24 | 7 % | 3 | 1 | 4.44 | 5.8 | 9.8 | 2.2 |
| down | 0.1 | 62 | 0.086 | 0 | 1538 | 4759 | 47 % | 0.67 | 53 % | 3 | 1 | 3.62 | 4.8 | 42.0 | 11.6 |
| down | 0.0167 | 8 | 0.011 | 0 | 4196 | 4455 | 100 % | 0.11 | 93 % | 2 | 1 | 0.87 | 1.2 | 78.1 | 90.0 |
