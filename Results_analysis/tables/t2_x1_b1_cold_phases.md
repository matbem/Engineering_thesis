| Phase | n | median [s] | mean ± sd [s] | p95 [s] | range [s] |
|---|---:|---:|---:|---:|---:|
| request → pod created | 9 | 0.05 | 0.06 ± 0.02 | 0.09 | 0.04 – 0.10 |
| created → scheduled | 9 | 0.01 | 0.01 ± 0.00 | 0.01 | 0.00 – 0.01 |
| scheduled → storage-initializer done | 9 | 1.83 | 2.08 ± 0.45 | 2.68 | 1.66 – 2.69 |
| init done → container started | 9 | 1.03 | 1.03 ± 0.01 | 1.05 | 1.02 – 1.05 |
| container started → ready | 9 | 0.09 | 0.09 ± 0.04 | 0.15 | 0.03 – 0.16 |
| ready → response | 9 | 0.06 | 0.08 ± 0.04 | 0.13 | 0.05 – 0.14 |
