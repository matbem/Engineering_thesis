| Phase | n | mean [s] | median (p50) [s] | p95 [s] | min – max [s] |
|---|---:|---:|---:|---:|---:|
| message → pod created (KEDA) | 20 | 2.22 | 1.77 | 4.85 | 0.06 – 5.01 |
| schedule | 20 | 0.01 | 0.01 | 0.01 | 0.00 – 0.01 |
| image pull | 20 | 7.13 | 6.76 | 8.67 | 5.97 – 8.71 |
| container create | 20 | 1.76 | 1.66 | 2.61 | 0.91 – 2.84 |
| runtime start + imports | 20 | 1.83 | 1.87 | 2.20 | 1.32 – 2.24 |
| imports → load-data start | 20 | 0.06 | 0.05 | 0.07 | 0.05 – 0.07 |
| load data | 20 | 0.31 | 0.30 | 0.34 | 0.29 – 0.34 |
| total message → train start | 20 | 13.30 | 13.58 | 16.29 | 9.91 – 16.48 |
