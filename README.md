# VeriSearch

**RL-trained retrieval reasoning with a faithfulness reward.**

A small LLM (Qwen2.5-1.5B-Instruct) trained with GRPO to interleave reasoning and retrieval: it
decides *when* to search, *what* to search for, and *when it has enough evidence* to answer. The
reward pays for a correct answer, for claims the retrieved passages support, and charges for
every search.

> **Status: complete.** Trained and evaluated 2026-12-24 to 2026-12-27 on one RTX 3060. The
> headline claim holds: against prompted iterative RAG, the trained policy answers better,
> makes fewer unsupported claims and searches less, each with its 95% interval on the
> required side of zero, in distribution and out of it.
>
> The full write-up, with every number, its 95% bootstrap interval and the command that
> produced it, is **[writeup/report.md](writeup/report.md)**. Method detail is in
> [writeup/rl_method.md](writeup/rl_method.md); what went wrong and how it was found is in
> [writeup/failure_cases.md](writeup/failure_cases.md).

---

## Results

| System | F1, in-dist (4,000) | Unsupported claims | Searches / q | F1, OOD (2,542) |
|---|---|---|---|---|
| No retrieval (base model) | 0.184 [0.173, 0.195] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.094 [0.085, 0.103] |
| Vanilla RAG | 0.296 [0.283, 0.310] | 0.246 [0.232, 0.259] | 1.000 [1.000, 1.000] | 0.075 [0.067, 0.084] |
| Prompted iterative RAG | 0.219 [0.205, 0.230] | 0.252 [0.238, 0.266] | 1.360 [1.342, 1.378] | 0.052 [0.045, 0.060] |
| SFT only | 0.307 [0.293, 0.321] | 0.252 [0.238, 0.266] | 1.488 [1.471, 1.504] | 0.064 [0.056, 0.071] |
| **GRPO, lambda=0.05 (this project)** | 0.369 [0.355, 0.383] | 0.242 [0.229, 0.257] | 1.031 [1.026, 1.037] | 0.064 [0.056, 0.072] |

Every cell is a point estimate and its 95% bootstrap interval; in-distribution is 2,000
HotpotQA + 2,000 2WikiMultihopQA test questions, out-of-distribution is Musique + Bamboogle.
The trained system is λ=0.05, fixed before training finished.

**The claim, paired per question against prompted iterative RAG:** F1 +0.151 [+0.135,
+0.167], unsupported-claim rate -0.031 [-0.047, -0.014], searches -0.329 [-0.346, -0.311].
Out of distribution: +0.012, -0.030 and -0.200, all three holding.

What the headline leaves out, all in the report:

- **The faithfulness gain is small.** Three points, and not detected against vanilla RAG. At
  two-token answers the NLI-based unsupported rate has a floor near 0.2 that no system gets
  under (report section 10, failure case 12).
- **Out of distribution, retrieval hurts.** Most of Musique's evidence is not in the corpus,
  and the base model without retrieval has the best F1 there; the trained policy beats its
  reference but not vanilla RAG or no retrieval.
- **The λ sweep has no monotone trade-off.** From λ=0.02 up, searches and F1 fall together;
  λ=0 searched less than λ=0.02. One seed per point.
- **Three of the four policies stopped writing a `<think>` turn.** Nothing in the reward paid
  for one (failure case 11).
- **There are no W&B links.** The runs were logged offline and could not be synced; the
  per-step training logs and their curves are committed instead
  ([`results/tables/training/`](results/tables/training/), report section 11).

![Accuracy versus searches across the λ sweep](results/figures/frontier.png)

---

## The idea in 60 seconds

Ask *"In which country was the director of the film Amélie born?"*

Normal RAG searches once with the question and answers. That fails twice over. The question
needs two hops - find the film's director, *then* find where he was born - and the second
query can't be written until the first one returns. And when the passages come back weak, the
model fills the gap with a confident guess that no document supports.

VeriSearch trains the loop instead of scripting it:

```
question → think → search → read → think → search → read → answer
```

The model chooses how many loops, up to a budget of four searches. The reward has three terms
pulling against each other:

| Term | What it measures | Weight |
|---|---|---|
| correctness | token F1 against the gold answer, plus an exact-match bonus | `1.0` |
| faithfulness | share of the answer's claims entailed by a *retrieved* passage (DeBERTa-v3 NLI) | `0.5` |
| format | the episode followed the protocol | `0.2` |
| retrieval cost | `λ × searches / 4`, subtracted | λ swept: 0, 0.02, 0.05, 0.1 |

Faithfulness is the anti-hallucination lever. Retrieval cost is the dial: turn it up and the
model should search less. Four models trained at four λ values give an accuracy-against-searches
frontier.

---

## Quickstart

The library, tests and CI run on Python 3.11 with no GPU:

```bash
uv sync --locked --extra dev
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

Training and the policy server need an NVIDIA GPU and Python 3.12 (vLLM's kernels need it):

```bash
uv sync --locked --extra dev --extra train --python 3.12
```

| Extra | For |
|---|---|
| `dev` | lint, type-check, tests: everything CI runs on a PR |
| `data` | downloading and preparing the datasets |
| `retrieval` | embedding, the FAISS index, the retrieval service, the NLI scorer |
| `train` | vLLM, LoRA, TRL GRPO, Liger's fused loss |
| `plot` | the frontier figure |

`uv.lock` is the real pin.

---

## Reproduce

Every command below is the one that produced a number in the report. Two servers have to be
up for anything that runs the policy: the retrieval service on :8000 and vLLM on :8001.

```bash
# Data and index (CPU)
scripts/00_prepare_data.sh                 # HotpotQA + 2Wiki + Musique + Bamboogle, splits, corpus
scripts/01_build_index.sh                  # bge-small-en-v1.5, FAISS HNSW

# The two servers
python -m verisearch.cli serve-retrieval --index data/index/corpus --corpus data/processed/corpus.jsonl
python -m verisearch.cli serve-policy      # base model plus every adapter under checkpoints/

# Training: SFT baseline, then one GRPO run per lambda (9.5 to 12.5 h each on an RTX 3060)
python -m verisearch.cli train-sample --per-file 1000 --out data/processed/train_sample_2000.jsonl \
    --questions data/processed/hotpotqa_train.jsonl data/processed/2wikimultihopqa_train.jsonl
python -m verisearch.train.sft --run results/raw/train_sample_2000/prompted_iterative \
    --out checkpoints/sft --config configs/base.yaml --config configs/gpu_12gb.yaml
PHASE=train scripts/04_sweep.sh                 # --resume continues a cut-off run

# Evaluation: one context per test set, one eval-run per system
python -m verisearch.cli eval-run --kind prompted_iterative \
    --examples data/processed/test_in_dist_4000.jsonl \
    --context results/raw/test_in_dist_4000/context.json \
    --run-name test_in_dist_4000-prompted_iterative --out-dir results/raw/test_in_dist_4000/prompted_iterative \
    --config configs/base.yaml configs/gpu_12gb.yaml
PHASE=eval EXAMPLES=data/processed/test_in_dist_4000.jsonl \
    CONTEXT=results/raw/test_in_dist_4000/context.json scripts/04_sweep.sh
python -m verisearch.cli eval-compare --reference results/raw/test_in_dist_4000/prompted_iterative \
    --candidate results/raw/test_in_dist_4000/trained
FIGURE=results/figures/frontier.png scripts/04_sweep.sh

# Serving: serve-api over the episode loop, then the load benchmark
python -m verisearch.cli serve-api --model lambda_frontier-lam0.05 \
    --checkpoint checkpoints/lambda_frontier-lam0.05
scripts/05_serve_bench.sh
```

`writeup/report.md` section 12 has the full sequence, including how the test slices were drawn.

---

## Hardware

Everything reported - data preparation, the index, training, every eval and the serving
benchmark - ran on one machine:

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3060, 12 GB (Ampere) |
| RAM | 31 GB |
| OS | Pop!_OS (Linux) |
| Stack | torch 2.13.0+cu130, vLLM 0.27.0, TRL 1.13.0 |

1.5B GRPO beside a colocated vLLM fits 12 GB only with four changes, none of which changes what
is trained: bf16 weights, vLLM sleeping during the training step, TRL's fused (Liger) loss, and
Python 3.12. `rl_method.md` ("Hardware this runs on") has the measurements. 3B does not fit
without 4-bit, so the final policy is 1.5B, not the 3B PROJECT.md planned.

Earlier machines, for the record: a 2 GB MX330 laptop that could not train at all, and a 16 GB
RTX 5060 Ti used for the first smoke runs (October 2026).

---

## Layout

```
verisearch/
  types.py         shared models, enums, protocols
  config.py        Pydantic settings, layered YAML
  env/             episode loop, parser, protocol and prompts
  rewards/         correctness, faithfulness, cost, composition
  train/           GRPO (TRL rollout_func), SFT baseline, token context
  retrieval/       embedder, FAISS index, retrieval service and client
  faithfulness/    NLI scorer, claim extraction
  data/            datasets, splits, corpus
  eval/            harness, baselines, metrics, comparisons, frontier, regression gate
  serve/           policy server, load benchmark
configs/           base.yaml, gpu_12gb.yaml, sweep_lambda.yaml, ...
scripts/           00-05, the pipeline
writeup/           report.md, rl_method.md, failure_cases.md
spikes/            measurements behind design decisions
```

---

## Engineering standards

Enforced in CI. A PR that breaks one does not merge.

- `mypy --strict` on the whole package. No bare `Any`.
- `from __future__ import annotations` in every module (ruff `I002`).
- Data crossing a module boundary is a Pydantic v2 model or a frozen dataclass, never a raw dict.
- Reward functions are pure: no I/O, no globals, deterministic.
- Coverage floor 80% (the unit suite covers 99%).
- `tests/test_masking.py` is blocking: injected `<info>` tokens were not generated by the policy
  and carry zero loss weight.
- No number without a 95% bootstrap interval; `EvalReport` has no bare-float accuracy field.

## Pipeline

Jenkins, on the training PC.

| Stage | Runs | Blocking |
|---|---|---|
| `lint` | `ruff check`, `ruff format --check` | every PR and `main` |
| `typecheck` | `mypy --strict` | every PR and `main` |
| `unit` | `pytest -m "not gpu and not integration"`, coverage gate | every PR and `main` |
| `integration` | end-to-end on a fake retriever, CPU | every PR and `main` |
| `smoke-train` | 5 GRPO steps on 1.5B | nightly on `main`, when switched on |
| `eval-regression` | fixed 100-question dev set, F1 may not drop more than 2 points | nightly on `main`, when switched on |
| `artifact` | coverage and test reports | `main` |

The two nightly stages need the GPU and each has its own switch in Jenkins' global properties
(`VERISEARCH_GPU_LABEL`, `VERISEARCH_NIGHTLY_SMOKE_TRAIN`, `VERISEARCH_NIGHTLY_EVAL_REGRESSION`),
so neither can fire while a training run holds the card.

---

## Team

| Person | Role | Owns |
|---|---|---|
| Ayesha Siddika | project lead | retrieval, data, eval, serving, faithfulness, CI, the training runs, the report |
| Tahsinul Haque Dhrubo | research engineer, to October 2026 | episode loop, parser, rewards, the GRPO loop and masking, `rl_method.md` |

## License

MIT.
