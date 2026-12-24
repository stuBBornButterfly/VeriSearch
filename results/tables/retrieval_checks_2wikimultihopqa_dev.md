Retrieval checks on de2d9bdcc12d-e7b67c849d5f578f: 1000 questions from data/processed/2wikimultihopqa_dev.jsonl (seed 42), k=3.

| efSearch | depth | recall vs exact | ms / query |
|---:|---:|---:|---:|
| 16 | 3 | 0.5140 | 0.08 |
| 16 | 12 | 0.5353 | 0.09 |
| 32 | 3 | 0.6457 | 0.12 |
| 32 | 12 | 0.6792 | 0.13 |
| 64 | 3 | 0.7447 | 0.19 |
| 64 | 12 | 0.7939 | 0.21 |
| 128 | 3 | 0.8433 | 0.35 |
| 128 | 12 | 0.8817 | 0.36 |
| 256 | 3 | 0.9050 | 0.65 |
| 256 | 12 | 0.9353 | 0.68 |
| 512 | 3 | 0.9450 | 1.24 |
| 512 | 12 | 0.9663 | 1.25 |
| 1024 (configured) | 3 | 0.9623 | 2.42 |
| 1024 (configured) | 12 | 0.9805 | 2.41 |

| query instruction | gold-page recall@k |
|---|---:|
| none | 0.5410 |
| `Represent this sentence for searching relevant passages: ` | 0.5483 |

Searches returning 3 distinct pages: 1.0000. One-passage-per-page fetches depth 12 to return 3.
