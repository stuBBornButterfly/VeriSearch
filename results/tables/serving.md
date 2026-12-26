| Concurrency | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Answered | Failed |
|---|---|---|---|---|---|---|
| 1 | 2.19 [2.15, 2.23] | 441 [431, 451] | 619 [596, 661] | 800 [684, 890] | 0.998 | 0 / 500 |
| 8 | 8.60 [8.24, 8.91] | 872 [851, 895] | 1320 [1247, 1387] | 1553 [1463, 1865] | 1.000 | 0 / 500 |
| 32 | 11.96 [10.52, 13.23] | 2483 [2446, 2537] | 3713 [3485, 3861] | 4624 [4111, 4831] | 1.000 | 0 / 500 |

Measured on `NVIDIA GeForce RTX 3060 (12288 MiB)`, serving `Qwen/Qwen2.5-1.5B-Instruct` with adapter `/home/ayeshasiddika/Projects (Code & Apps)/VeriSearch/checkpoints/lambda_frontier-lam0.05`, server config `414ba189da80`. Closed loop, 500 requests per level after 32 warmup, 120s timeout, 4866 distinct questions. 95% intervals: percentile bootstrap over requests (1000 resamples) for latency, 10 batch means for throughput.
