Retrieval checks on de2d9bdcc12d-e7b67c849d5f578f: 1000 questions from data/processed/hotpotqa_dev.jsonl (seed 42), k=3.

| efSearch | depth | recall vs exact | ms / query |
|---:|---:|---:|---:|
| 16 | 3 | 0.7850 | 0.47 |
| 16 | 12 | 0.7682 | 0.09 |
| 32 | 3 | 0.8663 | 0.12 |
| 32 | 12 | 0.8571 | 0.14 |
| 64 | 3 | 0.9200 | 0.20 |
| 64 | 12 | 0.9217 | 0.22 |
| 128 | 3 | 0.9507 | 0.35 |
| 128 | 12 | 0.9535 | 0.37 |
| 256 | 3 | 0.9693 | 0.64 |
| 256 | 12 | 0.9768 | 0.65 |
| 512 | 3 | 0.9820 | 1.17 |
| 512 | 12 | 0.9899 | 1.17 |
| 1024 (configured) | 3 | 0.9867 | 2.18 |
| 1024 (configured) | 12 | 0.9938 | 2.23 |

| query instruction | gold-page recall@k |
|---|---:|
| none | 0.6545 |
| `Represent this sentence for searching relevant passages: ` | 0.6625 |

Searches returning 3 distinct pages: 1.0000. One-passage-per-page fetches depth 12 to return 3.
