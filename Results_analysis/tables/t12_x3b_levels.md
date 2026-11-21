| Direction | Offered rate [req/s] | Requests (3 runs) | Achieved rate [req/s] | Non-200 | Latency p50 [ms] | Latency p95 [ms] | Requests with no Ready pod | Ready pods, time mean | Time with 0 Ready pods | Ready pods, max | Pods expected ⌈λS / 0.7⌉, capped at 3 | Existing pods, time mean | Pod starts per minute | Existing pod·s per request | Standing pod (minReplicas 1): pod·s per request |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| up | 0.0167 | 14 | 0.019 | 0 | 4282 | 4890 | 79 % | 0.19 | 87 % | 3 | 1 | 1.20 | 1.8 | 62.0 | 51.4 |
| up | 0.1 | 82 | 0.114 | 0 | 1501 | 4671 | 54 % | 0.78 | 46 % | 3 | 1 | 3.67 | 5.3 | 32.2 | 8.8 |
| up | 0.5 | 373 | 0.518 | 0 | 966 | 2683 | 2 % | 1.33 | 3 % | 3 | 1 | 4.54 | 6.1 | 8.8 | 1.9 |
| up | 1 | 716 | 0.994 | 0 | 988 | 3259 | 0 % | 1.84 | 0 % | 3 | 2 | 5.29 | 6.0 | 5.3 | 1.0 |
| up | 2 | 1426 | 1.981 | 0 | 1060 | 2880 | 0 % | 2.76 | 0 % | 3 | 3 | 3.95 | 2.0 | 2.0 | – (above one pod's capacity) |
| up | 3 | 2100 | 2.917 | 0 | 2561 | 6394 | 0 % | 3.00 | 0 % | 3 | 3 | 3.00 | 0.0 | 1.0 | – (above one pod's capacity) |
| down | 2 | 1435 | 1.993 | 0 | 1104 | 2779 | 0 % | 2.82 | 0 % | 3 | 3 | 3.60 | 1.4 | 1.8 | – (above one pod's capacity) |
| down | 1 | 723 | 1.004 | 0 | 972 | 3253 | 0 % | 1.93 | 0 % | 3 | 2 | 4.65 | 4.8 | 4.6 | 1.0 |
| down | 0.5 | 326 | 0.453 | 0 | 960 | 3471 | 7 % | 1.24 | 5 % | 3 | 1 | 4.38 | 5.4 | 9.7 | 2.2 |
| down | 0.1 | 62 | 0.086 | 0 | 1152 | 4669 | 45 % | 0.67 | 53 % | 3 | 1 | 3.42 | 4.7 | 39.7 | 11.6 |
| down | 0.0167 | 8 | 0.011 | 0 | 4067 | 4599 | 88 % | 0.11 | 93 % | 2 | 1 | 0.81 | 1.2 | 73.3 | 90.0 |
