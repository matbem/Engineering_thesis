| Phase | n | mean [s] | median (p50) [s] | p95 [s] | min – max [s] |
|---|---:|---:|---:|---:|---:|
| message → pod created (KEDA) | 20 | 2.34 | 2.65 | 4.02 | 0.03 – 5.00 |
| schedule | 20 | 0.01 | 0.01 | 0.01 | 0.00 – 0.01 |
| image pull | 20 | 0.00 | 0.00 | 0.00 | 0.00 – 0.00 |
| container create | 20 | 1.23 | 1.24 | 1.69 | 0.69 – 1.70 |
| runtime start + imports | 20 | 1.76 | 1.77 | 2.34 | 1.25 – 2.40 |
| imports → load-data start | 20 | 0.05 | 0.05 | 0.05 | 0.05 – 0.06 |
| load data | 20 | 0.32 | 0.30 | 0.38 | 0.29 – 0.46 |
| total message → train start | 20 | 5.71 | 6.09 | 7.43 | 3.27 – 8.36 |
