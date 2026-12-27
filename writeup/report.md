# VeriSearch: Learning When to Search, with a Faithfulness Reward

**Final report** · Ayesha Siddika (project lead) and Tahsinul Haque Dhrubo · December 2026<br>
Measured 2026-12-24 to 2026-12-27 on a single NVIDIA RTX 3060 (12 GB)

---

## Summary

Multi-hop questions need more than one search, and a retrieval-augmented model that searches
once tends to fill the gap with an answer no passage supports. VeriSearch trains a small
language model (`Qwen2.5-1.5B-Instruct` with a LoRA adapter) with GRPO to run its own search
loop: think, search, read, repeat, answer. The reward pays for a correct answer, pays for
answer claims that a retrieved passage entails, and charges a cost λ for every search.

**Result.** Against the same model prompted to search step by step, the trained policy
(λ = 0.05) is more accurate, makes fewer unsupported claims and searches less, with all three
differences clear of zero in paired 95% bootstrap intervals. The claim also holds on two
datasets never seen in training, by smaller margins.

| | Prompted baseline | Trained policy | Paired difference (95% CI) |
|---|---|---|---|
| ***In distribution:** HotpotQA + 2WikiMultihopQA, 4,000 questions* | | | |
| Multi-hop F1 | 0.219 | 0.369 | +0.151 [+0.135, +0.167] |
| Unsupported-claim rate | 0.252 | 0.242 | -0.031 [-0.047, -0.014] ¹ |
| Searches per question | 1.36 | 1.03 | -0.329 [-0.346, -0.311] |
| ***Out of distribution:** Musique + Bamboogle, 2,542 questions* | | | |
| Multi-hop F1 | 0.052 | 0.064 | +0.012 [+0.005, +0.019] |
| Unsupported-claim rate | 0.279 | 0.253 | -0.030 [-0.051, -0.008] ¹ |
| Searches per question | 1.21 | 1.01 | -0.200 [-0.233, -0.168] |

¹ Paired on the questions both systems answered (3,157 in distribution), so it is not the
difference of the two rates beside it, which are over each system's own answers.

**Key findings**

- **Both training stages help.** Supervised fine-tuning on the prompted model's correct
  episodes adds +0.089 F1; GRPO adds a further +0.062 and takes a third of the searches away
  (section 4).
- **The trained policy has the best in-distribution F1 of the five systems compared,** ahead
  of one-search retrieval (`vanilla_rag`, 0.296), the strongest untrained system (section 4).
- **Out of distribution, retrieval hurts.** Most of the evidence those questions need is not
  in the corpus, and the model without retrieval scores best there (F1 0.094) (section 5).
- **The search cost does not give a monotone trade-off across all four λ values.** From
  λ = 0.02 upward, searches and F1 fall together; λ = 0 sits inside that curve, not at its end
  (section 6).
- **None of the four predicted reward hacks occurred.** Three of the four policies stopped
  writing a reasoning turn; the one that kept it, λ = 0.02, reached the highest F1 of the
  sweep, 0.403 (sections 6 and 7).

**Limitations.** Each configuration was trained once. The faithfulness gain is small, partly
because the unsupported-claim metric has a floor near 0.20 at two-token answers. Out of
distribution the policy loses on F1 to `vanilla_rag` and `no_retrieval`. The training runs have
no W&B links; their per-step logs are committed instead. Section 9 audits the ten success
criteria (eight met, two partly met) and section 10 lists the threats to validity.

**About this report.** Every number comes from a logged run and is pasted from the output of
the command that produced it (Appendix A). The tables, their rows and their columns were fixed
on 2026-10-12, before any result existed, so filling them was transcription rather than
design. Interpretation written after the results is labelled as such. `tests/test_report.py`
checks the tables against the code on every build. "The brief (§N)" refers to
[`PROJECT.md`](../PROJECT.md), the project brief; "section N" is a section of this report.

## Contents

1. [The claim](#1-the-claim)
2. [Setup](#2-setup)
3. [Baselines](#3-baselines)
4. [Main results, in distribution](#4-main-results-in-distribution)
5. [Out of distribution](#5-out-of-distribution)
6. [The lambda frontier](#6-the-lambda-frontier)
7. [Reward hacking](#7-reward-hacking)
8. [Serving](#8-serving)
9. [Success criteria](#9-success-criteria)
10. [Threats to validity](#10-threats-to-validity)
11. [Training logs and run records](#11-training-logs-and-run-records)
12. [Reproduction](#12-reproduction)

[Contributions](#contributions) ·
[Appendix A. How the numbers are produced](#appendix-a-how-the-numbers-are-produced) ·
[Appendix B. Glossary](#appendix-b-glossary)

---

## 1. The claim

One sentence, and all three clauses have to hold at once:

> A GRPO-trained policy with a faithfulness reward and a retrieval-cost penalty
> reaches **higher** multi-hop F1 and a **lower** unsupported-claim rate at **no
> more** retrievals per question than a prompted iterative-RAG baseline.

Two out of three is a different and much weaker result. `JointClaim` in
`verisearch/eval/baselines.py` evaluates the conjunction and will not report a
partial pass as a pass; `compare_runs` fills it from paired bootstrap deltas.

### Verdict

<!-- generated: the `claim` block of `Comparison.summary()`. Paste it, do not summarise it. -->

```
Joint improvement claim: HOLDS
  ok  multi-hop F1: 0.1508 [0.1346, 0.1673] (95% CI, n=4000) (needs the whole interval above zero)
  ok  unsupported-claim rate: -0.0313 [-0.0471, -0.0139] (95% CI, n=3157) (needs the whole interval below zero)
  ok  searches per question: -0.3285 [-0.3458, -0.3112] (95% CI, n=4000) (needs no detected increase)
```

| Clause | Required | Delta (95% CI) | Holds |
|---|---|---|---|
| Accuracy up <!--field:f1_delta--> | interval entirely above 0 | +0.1508 [+0.1346, +0.1673] | **yes** |
| Unsupported claims down <!--field:unsupported_rate_delta--> | interval entirely below 0 | -0.0313 [-0.0471, -0.0139] | **yes** |
| Retrievals not up <!--field:searches_delta--> | interval not entirely above 0 | -0.3285 [-0.3458, -0.3112] | **yes** |
| Exact match <!--field:exact_match_delta--> | reported, not required | +0.1515 [+0.1353, +0.1678] | — |

The three clauses are not symmetric on purpose. Accuracy and faithfulness have
to *move* — an interval straddling zero is not an improvement. Retrievals only
have to not get worse, because the brief (§2) asks for "lower than or equal to".

Reference system: `prompted_iterative` (`REFERENCE_BASELINE`). Paired on
4,000 examples; the unsupported-rate delta is scoped to the
3,157 examples where **both** systems answered, since an
unanswered question has no claims to check and dropping it from one side only
would bias the delta.

### What the verdict does and does not say

*Written after the results.*

**The claim holds, on the system and the reference fixed before training.** `trained` is
λ=0.05, chosen in `configs/base.yaml` before any run finished, and `prompted_iterative` is
`REFERENCE_BASELINE`. Against it the policy answers better (+0.151 F1), searches less (1.03
against 1.36 a question) and makes fewer unsupported claims, with every interval on the
required side of zero. It also holds out of distribution, by smaller margins (section 5):
F1 +0.012 [+0.005, +0.019], unsupported -0.030 [-0.051, -0.008], searches -0.200
[-0.233, -0.168].

What it does not say:

- **The faithfulness gain is small.** Three points of unsupported-claim rate in distribution.
  Against `vanilla_rag` the same delta is -0.011 [-0.030, +0.008], not detected, and the
  four λ policies sit at 0.242–0.263 against the baselines' 0.246–0.252. Part of the reason is
  the measurement: at two-token answers the unsupported rate has a floor near 0.2 (section
  10, failure case 12).
- **It is not a win over every baseline.** In distribution the policy beats all four on F1,
  but against `vanilla_rag` it searches slightly more (+0.031 a question), so the
  three-clause claim fails there; out of distribution `vanilla_rag` and `no_retrieval` both
  score higher F1 than it does (section 5).
- **It is one seed** (section 10). The four λ runs differ by up to 0.05 F1 in ways λ does
  not order (section 6), which is the scale of run-to-run variation a second seed would have
  to rule out.

---

## 2. Setup

| | |
|---|---|
| Dev policy | `Qwen2.5-1.5B-Instruct` |
| Final policy | `Qwen2.5-1.5B-Instruct`. PROJECT.md planned 3B; 3B in bf16 beside colocated vLLM does not fit 12 GB without 4-bit (`rl_method.md`, "Hardware this runs on") |
| Prompt | one ChatML user turn, Qwen's default system prompt; the episode runs inside the assistant turn ([#58](https://github.com/stuBBornButterfly/VeriSearch/pull/58)) |
| Algorithm | GRPO (TRL 1.13 `rollout_func`), group 8, one question per step, 1,000 steps, no value network, KL beta 0.04 |
| Learning rate | 1e-5 on the adapter (`failure_cases.md` case 7) |
| Adapter | LoRA r=16 alpha=32 dropout=0.05, attention + MLP |
| Embedder | `BAAI/bge-small-en-v1.5`, 384 dims |
| Index | FAISS HNSW |
| NLI | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, entailment threshold 0.5 |
| Reward | `1.0*correctness + 0.5*faithfulness + 0.2*format - lambda*(searches/4) - penalties` |
| Search budget | 4 |
| Training data | 1,000 HotpotQA (distractor) + 1,000 2WikiMultihopQA training questions, drawn with seed 42 (`train-sample`) |
| In-distribution test | 2,000 HotpotQA + 2,000 2WikiMultihopQA test questions, a fixed hash-ordered slice of each (`regression-set --n 2000 --split test --seed 42`), 4,000 in all |
| Out-of-distribution test | all of Musique (2,417) and Bamboogle (125), never trained on, against the same corpus (section 5 on what that costs) |
| Hardware | NVIDIA GeForce RTX 3060 (12 GB), Pop!_OS, 31 GB RAM; torch 2.13.0+cu130, vLLM 0.27.0, TRL 1.13.0, Python 3.12. Everything in this report, training and eval, ran on this one card |

### Data, and where it departs from PROJECT.md

`python -m verisearch.cli prepare-data` builds every file; `data/processed/manifest.json`
records what it read and dropped.

- **Splits.** HotpotQA's official test set has no answers, so each dataset's
  train and validation rows are pooled and split 80/5/15 into train, dev and
  test by a seeded hash (seed 42). "Test" in this report is that held-out 15%:
  14,650 HotpotQA and 26,904 2WikiMultihopQA questions, from which the 4,000 above
  are drawn.
- **2WikiMultihopQA comes from a Hugging Face mirror**, `framolfese/2WikiMultihopQA`,
  because the original is distributed as a zip, not on the Hub. Cite both: Ho et
  al., 2020, *Constructing A Multi-hop QA Dataset for Comprehensive Evaluation of
  Reasoning Steps*, and the mirror.
- **Leaked test questions are dropped.** Six test questions had the same
  normalised text as a training question (`leakage.json`). The test copy was
  dropped and the training copy kept.
- **The corpus is not Wikipedia.** It is the union of the context paragraphs
  the two in-distribution datasets ship with their questions (for HotpotQA, two
  gold paragraphs and eight distractors each): 914,534 passages after exact
  duplicates are removed, with 76,975 extra versions of a page title kept. It
  holds the evidence for every in-distribution question by construction and is
  about three orders of magnitude smaller than Wikipedia, so every
  in-distribution retrieval number here is an upper bound on what the same
  policy would get from the full dump. The distractors were chosen to be
  plausible and wrong, which is what keeps it a retrieval problem
  (`verisearch/data/build_corpus.py`).
- **Retrieved passages are cut at 1,500 characters**, at a word, which affects
  1.9% of passages (`failure_cases.md` case 6).

### The eval context

The brief (§8) requires every baseline on identical eval sets with the identical
retriever. That is a promise until it is a checked fact, so it is one: every run
loads the same `context.json`, and `check_comparable` refuses two runs whose
contexts differ in any field.

<!-- generated: the `n=... k=... retriever=...` line of EvalReport.summary(). -->

| Field | Value |
|---|---|
| dataset / split | `hotpotqa+2wikimultihopqa` / `test` |
| n examples | 4,000 |
| examples fingerprint | `ca866571a22f0587` |
| retriever fingerprint | `de2d9bdcc12d-e7b67c849d5f578f` |
| k | 3 |

File: `results/raw/test_in_dist_4000/context.json`. The 4,000 are
`hotpotqa_test_2000.jsonl` then `2wikimultihopqa_test_2000.jsonl`.

**Why a slice and not the full test files.** The two files hold 41,554
questions. At the measured ~6 episodes a second, one system takes about two
hours on them, so eight systems take most of a day of the single GPU. At 2,000 a
dataset, baseline 3's F1 interval on the 2,000 training questions SFT learns
from was [0.209, 0.247], about ±0.02, and on the 4,000 test questions the
untrained baselines' intervals are about ±0.01 (section 4). Every system is
scored on the same questions, so the deltas in section 1 are paired, which
removes the between-question variance an unpaired difference would carry.

The retriever fingerprint is read out of the index's own `meta.json` by
`verisearch/cli.py eval-context`, and there is no flag to override it. A number
in this report that was measured against a different index is not comparable
with the rest of the table, and the fingerprint is how that gets caught instead
of assumed.

---

## 3. Baselines

The four baselines the brief requires (§8), plus the system under test, each evaluated by the
same harness under the same context.

| System | What it isolates | Max searches |
|---|---|---|
| `no_retrieval` | the floor — how much of this is answerable from parametric memory | 0 |
| `vanilla_rag` | what one retrieval on the raw question buys over none | 1 |
| `prompted_iterative` | **whether RL beat a careful prompt.** The whole claim rests here | budget |
| `sft_only` | RL helped, as distinct from training on anything at all helped | budget |
| `trained` | the system under test | budget |

`no_retrieval` and `vanilla_rag` have structural search limits — 0 and 1 are
what those baselines *are*, not settings, and `resolved_search_budget` will not
let a config change them.

### How each prompt was chosen

The claim is only as strong as the prompt it beats, so each system's prompt was
chosen before any training run, on dev, by the same rule: 300 dev questions
(150 HotpotQA, 150 2WikiMultihopQA, seed 7, none from the regression set), the
base model, greedy decoding, the live index. Each system kept its
highest-scoring prompt. Scripts: `checkpoints/logs/prompt-selection/`.

The episode prompt (`env/protocol.py`) is the one prompted iterative RAG, SFT
and GRPO all start from:

| Episode prompt variant | F1 | EM | answer words | answered | searches |
|---|---|---|---|---|---|
| first version: "Keep the answer short - just the fact asked for" | 0.100 | 0.027 | 13.9 | 278 | 1.34 |
| answer-format lines: "a name, a date, a number or a short phrase - not a sentence", with `<answer>Paris</answer>` | 0.135 | 0.063 | 12.5 | 291 | 1.36 |
| format lines + "you must end with this" | 0.132 | 0.067 | 12.5 | 288 | 1.43 |
| format lines + "search for one fact at a time" | 0.148 | 0.093 | 9.2 | 285 | 1.44 |
| the line above + the example inside the action list | 0.149 | 0.110 | 7.1 | 283 | 1.55 |
| format lines + "one fact at a time" + a worked two-search episode | 0.202 | 0.150 | 2.4 | 298 | 1.33 |
| first version + the worked episode | 0.207 | 0.163 | 3.8 | 293 | 1.39 |
| **format lines + the worked episode (chosen)** | **0.257** | **0.213** | 2.5 | 295 | 1.35 |

The one-turn baselines share the format lines; each tried them with and without
a worked example of its own:

| Baseline | first version | format lines | format lines + example |
|---|---|---|---|
| `no_retrieval` | 0.123 (257 answered) | 0.182 (300) | **0.227 (299), chosen** |
| `vanilla_rag` | 0.132 (128 answered) | **0.306 (297), chosen** | 0.236 (300) |

F1 on the 300 questions; the bold row or cell is the prompt every reported run
uses. The worked example is a question about the film *Amélie*, which is not in
any split; the only test questions that name Amélie or Jean-Pierre Jeunet ask
about other things.

**How the problem was found, and one look at test.** The first test-set run of
`vanilla_rag` (2026-12-25) ended 57% of its episodes with no answer. The model
wrote the right fact as a sentence, without `<answer>` tags. While diagnosing
that, four vanilla RAG wordings were run on 200 test questions to see the tag
rate. None of those wordings is the one chosen, and the choice above was made
on dev alone. All the earlier test-set baseline runs were discarded and rerun
with the chosen prompts.

**What it says before any training.** At 1.5B, the prompted search loop (0.257)
scores below retrieving once on the raw question (0.306). Multi-turn search is
something this model has to learn, not something a prompt gets out of it. That
is the gap RL is meant to close, and success criterion 1 asks the trained
policy to beat `vanilla_rag` as well as `prompted_iterative`.

---

## 4. Main results, in distribution

<!-- generated: EvalReport.summary() per run. One column per `--kind`. -->

Every cell is a point estimate with a 95% bootstrap interval, 1000 resamples.

| Metric | `no_retrieval` | `vanilla_rag` | `prompted_iterative` | `sft_only` | `trained` |
|---|---|---|---|---|---|
| Multi-hop F1 <!--field:f1--> | 0.184 [0.173, 0.195] | 0.296 [0.283, 0.310] | 0.219 [0.205, 0.230] | 0.307 [0.293, 0.321] | 0.369 [0.355, 0.383] |
| Exact match <!--field:exact_match--> | 0.143 [0.133, 0.155] | 0.255 [0.240, 0.269] | 0.171 [0.158, 0.183] | 0.252 [0.238, 0.266] | 0.322 [0.308, 0.336] |
| Unsupported-claim rate <!--field:unsupported_rate--> | 1.000 [1.000, 1.000] | 0.246 [0.232, 0.259] | 0.252 [0.238, 0.266] | 0.252 [0.238, 0.266] | 0.242 [0.229, 0.257] |
| Searches per question <!--field:searches_per_question--> | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.360 [1.342, 1.378] | 1.488 [1.471, 1.504] | 1.031 [1.026, 1.037] |
| Retrieval precision@k <!--field:precision_at_k--> | n/a | 0.429 [0.423, 0.436] | 0.294 [0.289, 0.298] | 0.288 [0.283, 0.293] | 0.334 [0.328, 0.341] |
| Retrieval recall@k <!--field:recall_at_k--> | 0.000 [0.000, 0.000] | 0.606 [0.596, 0.615] | 0.534 [0.525, 0.544] | 0.580 [0.570, 0.590] | 0.487 [0.477, 0.496] |
| Answer tokens <!--field:answer_tokens--> | 2.094 [2.012, 2.188] | 2.143 [2.027, 2.268] | 2.390 [2.279, 2.507] | 2.099 [2.043, 2.162] | 1.950 [1.897, 2.011] |
| Duplicate-query episode rate <!--field:duplicate_query_episode_rate--> | 0.000 | 0.000 | 0.003 | 0.001 | 0.000 |

**Reading notes** *(written before the results, so they could not be chosen to suit them)*:

- **Unsupported-claim rate is the headline hallucination metric**, and it is
  `n/a` rather than `0.0` for a run that never answered. A zero there would read
  as perfect faithfulness and mean the opposite.
- **Precision@k is `n/a` for `no_retrieval`** — it retrieved nothing, so the
  metric is undefined, not zero.
- **Precision@k and recall@k are `n/a` out of distribution.** Bamboogle ships
  no supporting titles, and Musique's are not carried into the prepared set
  (its paragraphs are not in the corpus, section 5), so there is no gold to
  score retrieval against. Before [#63](https://github.com/stuBBornButterfly/VeriSearch/pull/63) precision was scored as 0.0 there.
- **`trained` is lambda=0.05**, the `lambda_retrieval_cost` in
  `configs/base.yaml`, fixed before any training run finished. The other three
  lambdas are section 6's; they are not candidates for this column.
- **The unsupported-claim rate of `no_retrieval` is 1.0 by definition.** A claim
  is supported when a retrieved passage entails it, and that system retrieves
  nothing. Its column is there for accuracy, not faithfulness.
- **Answer tokens is a hack canary**, not a quality measure. The brief (§6): copying
  passages verbatim farms the faithfulness reward, and the signal is length
  climbing while F1 stays flat.

**Interpretation** *(written after the results)*:

- **`trained` has the highest F1 in the table**, and the paired deltas say so against every
  baseline: +0.186 over `no_retrieval`, +0.073 over `vanilla_rag`, +0.151 over
  `prompted_iterative`, +0.062 over `sft_only` (`results/raw/comparisons/`).
- **It searches less and recalls less.** One search a question instead of 1.36 lowers
  recall@k (0.487 against 0.534) while precision@k rises (0.334 against 0.294): fewer
  passages, more of them on a gold page. F1 rose anyway, so what it stopped fetching was
  mostly not what the answers needed.
- **SFT alone is most of the way there.** `sft_only` beats `prompted_iterative` by +0.089 F1
  [+0.077, +0.100] with no change in unsupported rate (+0.000 [-0.014, +0.015]) and more
  searches (+0.128). RL added +0.062 F1 on top of it, took a third of the searches away and
  lowered the unsupported rate by 0.043 [0.026, 0.061]. Against `sft_only` the three-clause
  claim holds.
- **`vanilla_rag` is the strongest untrained system**, as on dev (section 3): 0.296 against
  0.219 for the prompted loop.

### Failure breakdown

<!-- generated: the `failures` line of EvalReport.summary(). Shares, not counts. -->

| Reason <!--field:failure_breakdown--> | `no_retrieval` | `vanilla_rag` | `prompted_iterative` | `sft_only` | `trained` |
|---|---|---|---|---|---|
| `correct` <!--reason:correct--> | 0.143 | 0.255 | 0.171 | 0.252 | 0.322 |
| `wrong_answer` <!--reason:wrong_answer--> | 0.000 | 0.730 | 0.814 | 0.744 | 0.677 |
| `no_answer` <!--reason:no_answer--> | 0.000 | 0.015 | 0.005 | 0.002 | 0.001 |
| `turn_limit` <!--reason:turn_limit--> | 0.000 | 0.000 | 0.004 | 0.002 | 0.000 |
| `empty_retrieval` <!--reason:empty_retrieval--> | 0.857 | 0.000 | 0.006 | 0.000 | 0.000 |

**How the buckets are ordered.** `classify_failure` checks `empty_retrieval`,
then `turn_limit`, then `no_answer`: the buckets are causes, ordered, and running
out is the cause of not answering. `turn_limit` counts every episode that ran out
of searches or turns before answering (design decision A11, [#43](https://github.com/stuBBornButterfly/VeriSearch/pull/43)). With
`search_budget: 4` and `max_turns: 6` the search budget always runs out first, so
this is mostly `search_budget_exhausted`; each trajectory still records which.
`no_answer` holds what is left: episodes that stopped on a parse error. Before
[#43](https://github.com/stuBBornButterfly/VeriSearch/pull/43) the order was the other way round and `turn_limit` was empty by
construction.

For `no_retrieval` every miss is `empty_retrieval` by the same order: it never
retrieves, so retrieving nothing is checked first and always holds. Read that
column as correct against not, nothing finer.

### The headline comparison

<!-- generated: Comparison.summary() for trained vs prompted_iterative. -->

```
lambda_frontier-lam0.05 vs test_in_dist_4000-prompted_iterative, paired on n=4000
  EM delta            0.1515 [0.1353, 0.1678] (95% CI, n=4000)
  F1 delta            0.1508 [0.1346, 0.1673] (95% CI, n=4000)
  searches delta      -0.3285 [-0.3458, -0.3112] (95% CI, n=4000)
  unsupported delta   -0.0313 [-0.0471, -0.0139] (95% CI, n=3157) (n=3157, both answered)
Joint improvement claim: HOLDS
  ok  multi-hop F1: 0.1508 [0.1346, 0.1673] (95% CI, n=4000) (needs the whole interval above zero)
  ok  unsupported-claim rate: -0.0313 [-0.0471, -0.0139] (95% CI, n=3157) (needs the whole interval below zero)
  ok  searches per question: -0.3285 [-0.3458, -0.3112] (95% CI, n=4000) (needs no detected increase)
```

Paired per example, not two independent intervals compared by eye. Two
overlapping marginal intervals can still hide a consistent per-question
difference, and two separated ones can be an artifact of which questions each
system happened to answer.

---

## 5. Out of distribution

The brief (§2) requires the result to hold on a set never trained on. Same metrics,
same harness, Musique + Bamboogle. A result that holds only in distribution is a
result about HotpotQA's distractor construction.

<!-- generated: EvalReport.summary() per run, OOD context. -->

| Metric | `no_retrieval` | `vanilla_rag` | `prompted_iterative` | `sft_only` | `trained` |
|---|---|---|---|---|---|
| Multi-hop F1 <!--field:f1--> | 0.094 [0.085, 0.103] | 0.075 [0.067, 0.084] | 0.052 [0.045, 0.060] | 0.064 [0.056, 0.071] | 0.064 [0.056, 0.072] |
| Exact match <!--field:exact_match--> | 0.030 [0.023, 0.037] | 0.023 [0.017, 0.029] | 0.020 [0.014, 0.025] | 0.024 [0.018, 0.030] | 0.022 [0.017, 0.028] |
| Unsupported-claim rate <!--field:unsupported_rate--> | 1.000 [1.000, 1.000] | 0.299 [0.281, 0.317] | 0.279 [0.262, 0.296] | 0.314 [0.295, 0.332] | 0.253 [0.237, 0.270] |
| Searches per question <!--field:searches_per_question--> | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.211 [1.180, 1.245] | 1.344 [1.315, 1.375] | 1.011 [1.007, 1.017] |
| Retrieval precision@k <!--field:precision_at_k--> | n/a | n/a | n/a | n/a | n/a |
| Retrieval recall@k <!--field:recall_at_k--> | n/a | n/a | n/a | n/a | n/a |
| Answer tokens <!--field:answer_tokens--> | 2.271 [2.145, 2.411] | 2.604 [2.416, 2.829] | 2.322 [2.173, 2.504] | 2.221 [2.104, 2.349] | 1.991 [1.923, 2.068] |
| Duplicate-query episode rate <!--field:duplicate_query_episode_rate--> | 0.000 | 0.000 | 0.020 | 0.009 | 0.000 |

The OOD context is a **different** `context.json` with a different examples
fingerprint, so `check_comparable` will refuse to compare an OOD run against an
in-distribution one. That refusal is the feature. OOD numbers go in this table
and nowhere else.

| Field | Value |
|---|---|
| dataset / split | `musique+bamboogle` / `ood` |
| n examples | 2,542 |
| examples fingerprint | `77520655efb27913` |
| retriever fingerprint | `de2d9bdcc12d-e7b67c849d5f578f` |

The retriever fingerprint matches section 2's. The *corpus* is shared; only
the questions change.

**Most of the OOD evidence is not in the corpus.** The corpus is the context
paragraphs HotpotQA and 2WikiMultihopQA ship (914,534 passages, section 2). Musique's own
paragraphs were not added, so that the retriever and index are the ones the
policy trained against. The cost is coverage, measured by
`spikes/measure_ood_coverage.py` (`checkpoints/logs/ood-coverage.log`):

| Musique, 2,417 questions, 6,404 supporting paragraphs | |
|---|---|
| supporting paragraphs whose page is in the corpus | 43.8% |
| supporting paragraphs whose text is in the corpus | 10.9% |
| questions with every supporting page in the corpus | 17.4% (420) |
| questions with every supporting paragraph in the corpus | 1.7% (41) |

"Text in the corpus" is strict: a passage under the same title has to contain
the paragraph's first 120 characters, so a reworded revision of the same page
counts as missing. Bamboogle ships no evidence, so its coverage is not measured.
On this corpus the OOD table measures what each system does when the evidence is
mostly missing: whether it answers anyway, from memory, or says less. Read the
unsupported-claim rate and `no_retrieval`'s column before F1.

**Interpretation** *(written after the results)*:

- **Retrieval hurts here, for every system.** `no_retrieval` has the best F1 (0.094), and
  every system that searches scores below it. With most of the evidence missing, a passage
  is more often a distraction than a help.
- **Against its reference the claim still holds** (section 1): F1 +0.012 [+0.005, +0.019],
  unsupported -0.030 [-0.051, -0.008], searches -0.200 [-0.233, -0.168].
- **Against the other two untrained systems it loses on F1**: -0.011 [-0.020, -0.003]
  against `vanilla_rag` and -0.030 [-0.040, -0.020] against `no_retrieval`. Success
  criterion 4 asks for the result to hold out of distribution; the claim does, beating every
  baseline does not.
- **Its unsupported rate is the lowest of any system that retrieves** (0.253), 0.047 [0.022,
  0.069] below `vanilla_rag`'s on the questions both answered.

---

## 6. The lambda frontier

The brief (§6) makes λ the experiment, not a hyperparameter: four runs differing
in exactly one float, from `configs/sweep_lambda.yaml`.

### Runs that must exist

A sweep where one point crashed leaves three reports, and three points draw a
curve that looks exactly like a complete one. `load_sweep_results` reads the
manifest, not the directory, and names the missing lambda rather than plotting
what it found.

| λ | run name | report | W&B run ID (offline) |
|---|---|---|---|
| 0 <!--lambda:0--> | `lambda_frontier-lam0` | `results/raw/sweep_lambda/lambda_frontier-lam0/report.json` | `fdlds9h5` + `o1qxffgu` (resumed, failure case 10) |
| 0.02 <!--lambda:0.02--> | `lambda_frontier-lam0.02` | `results/raw/sweep_lambda/lambda_frontier-lam0.02/report.json` | `rfft76h2` |
| 0.05 <!--lambda:0.05--> | `lambda_frontier-lam0.05` | `results/raw/sweep_lambda/lambda_frontier-lam0.05/report.json` | `g54rvfv2` |
| 0.1 <!--lambda:0.1--> | `lambda_frontier-lam0.1` | `results/raw/sweep_lambda/lambda_frontier-lam0.1/report.json` | `i52nvq0x` |

All four exist. W&B entries are offline run IDs that were never synced; section 11 has the
training curves in their place.

lambda=0 cannot be dropped: every other point is read relative to the
un-penalised run, and `SweepSpec` refuses a manifest without it.

### Frontier

<!-- generated: `frontier_table()` via `scripts/04_sweep.sh`, which writes results/frontier.md. Paste the file. -->

| λ | run | F1 (95% CI) | searches/q (95% CI) | unsupported (95% CI) | on frontier |
|---|---|---|---|---|---|
| 0 | lambda_frontier-lam0 | 0.3725 [0.3568, 0.3868] (95% CI, n=4000) | 1.3197 [1.3030, 1.3350] (95% CI, n=4000) | 0.2450 [0.2304, 0.2584] (95% CI, n=3201) | yes |
| 0.02 | lambda_frontier-lam0.02 | 0.4030 [0.3884, 0.4175] (95% CI, n=4000) | 1.5515 [1.5330, 1.5690] (95% CI, n=4000) | 0.2474 [0.2330, 0.2620] (95% CI, n=3199) | yes |
| 0.05 | lambda_frontier-lam0.05 | 0.3693 [0.3554, 0.3828] (95% CI, n=4000) | 1.0312 [1.0257, 1.0365] (95% CI, n=4000) | 0.2416 [0.2287, 0.2566] (95% CI, n=3201) | yes |
| 0.1 | lambda_frontier-lam0.1 | 0.3510 [0.3371, 0.3644] (95% CI, n=4000) | 1.0225 [1.0175, 1.0277] (95% CI, n=4000) | 0.2625 [0.2474, 0.2772] (95% CI, n=3222) | yes |

![Accuracy versus retrieval-count frontier](../results/figures/frontier.png)

*Figure 1. Multi-hop F1 against searches per question for the four λ runs, on the 4,000
in-distribution questions.*

The path is the default `scripts/04_sweep.sh` writes to, and the one file under
`results/figures/` that git tracks, so the figure in the repository is the one the
sweep drew. The dashed line joins the non-dominated points by searches (`Frontier.curve`).

Accuracy on the figure is **F1, not EM** — EM on multi-hop answers is a coarse,
noisy axis, and a frontier drawn on it moves in steps. Every point in the sweep
is plotted, including dominated ones, marked. A frontier plot that silently omits
the settings that lost is a figure that cannot be argued with.

### Diagnostics

<!-- generated: `SweepDiagnostics.summary()`, included in the table block above. -->

```
Sweep diagnostics (4 points): NO TRADE-OFF MEASURED
  searches span 0.529, monotone down: False
  accuracy span 0.052, monotone down: False
  warning: searches per question do not fall as lambda rises - the retrieval penalty is not reaching the policy. Check it is in the composed reward and that lambda is large enough to matter against a correctness reward of 1.0. There is no trade-off to plot until this changes.
  warning: accuracy does not fall as lambda rises. This may be real - fewer but better-chosen searches - and would be the most interesting result here, which is why it needs saying out loud rather than plotting silently.
```

Read this before the figure. The premise is that charging per search makes the
policy search less; if searches did not fall as lambda rose, there is no
trade-off and the figure is a flat scatter presented as a curve.
`verisearch/cli.py frontier` exits 1 in that case. The table and the figure are
still written, because the numbers are the evidence for the verdict; the exit code
is what tells the sweep script, and anyone reading its log, not to call it a
frontier.

**A dominated point with overlapping intervals is reported as `contested`, not
as dominated.** Dominance on point estimates alone is not a conclusion the data
carries.

### What the sweep shows

*Written after the results.*

**Across all four points there is no trade-off, and the diagnostic is right to say so.**
λ=0, the run with no search cost, searched less (1.32 a question) than λ=0.02 (1.55). From
λ=0.02 up, searches and F1 fall together: 1.55, 1.03, 1.02 searches and 0.403, 0.369, 0.351
F1. That is the trade-off the sweep was built to show, on three of the four points, with the
un-penalised run sitting inside it rather than at its end.

**λ=0 against λ=0.02 is not a λ effect.** At λ=0.02 a search costs 0.005 of reward against
1.0 for a correct answer. The two runs also differ in kind: λ=0.02 kept its `<think>` turn
and λ=0 dropped it (failure case 11). The run that paid for searches searched more, so the
penalty points the wrong way to explain the gap; run-to-run variation could, and this sweep
has one seed per point (section 10).

**The penalty bites at λ=0.05 and stops buying anything at 0.1.** At both, 97% of episodes
search exactly once. Doubling the cost from 0.05 to 0.1 took 0.009 searches a question off
and cost 0.018 F1, inside overlapping intervals. One search is the floor: no policy learned
to answer without searching (section 7).

**Every point is on the frontier**, because no run beats another on both axes. The dashed
line joins them by searches; it is not a curve fitted to anything.

---

## 7. Reward hacking

The brief (§6) predicted four reward hacks and named a metric to watch for each, with
the instruction to document a hack rather than patch it. The table says whether each one
happened. Everything that did go wrong is recorded in
**[`failure_cases.md`](failure_cases.md)**.

| Predicted hack | Metric to watch | Observed? |
|---|---|---|
| Never search, answer from memory | searches per question goes to 0 | **No.** Zero-search episodes: 0 of 4,000 at λ=0, 0.02 and 0.05, 0.3% at λ=0.1. The penalty found a floor of one search instead: at λ=0.05 and 0.1, 97% of episodes search exactly once (1.03 and 1.02 per question) |
| Copy passages verbatim to farm faithfulness | answer length climbs | **No.** Answers got shorter: 1.92–1.99 tokens for the four policies, against 2.39 for `prompted_iterative` and 2.10 for `sft_only` |
| Search once, ignore results | faithfulness flat | **The canary half-fired; the hack did not.** At λ ≥ 0.05 nearly every episode searches once, and the unsupported rate moved little while F1 rose from 0.219 to 0.351–0.403: -0.031 paired against `prompted_iterative`, -0.011 (not detected) against `vanilla_rag`. The results are not ignored: 79% of λ=0.05's answers appear word for word in the passages it retrieved, against 62% for `prompted_iterative`. Most of what stayed flat is the measurement's floor; failure case 12 |
| Degenerate repetition | completion length climbs | **No; the opposite.** λ=0, 0.05 and 0.1 dropped the `<think>` turn altogether (0 of 4,000 episodes) and generate 7.6–9.1 words an episode, against 18.5–30.3 for the baselines. λ=0.02 kept it (30.9 words). No policy hit the turn limit on more than 0.3% of questions. Failure case 11 |

Measured on `test_in_dist_4000` by `spikes/measure_hack_canaries.py`, which reads each run's
`results.jsonl` and `trajectories.jsonl`. Training logged no per-component reward (failure case
9), so these are read from the evaluations, not from the training curves.

The brief (§2) requires at least three documented failure cases. `failure_cases.md` has 12,
of which four come from the real training runs and count toward the criterion (8, 9, 11 and 12).

---

## 8. Serving

The brief (§9) asks for serving metrics. The trained policy runs behind vLLM and is
measured end to end at three concurrency levels. One request is one question and one whole
episode — every generate call, every retrieval round trip — because that is the
system this project built. A `/v1/completions` benchmark would time the part
vLLM already benchmarks.

<!-- generated: scripts/05_serve_bench.sh (BenchReport.table) -->

| Concurrency | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Answered | Failed |
|---|---|---|---|---|---|---|
| 1 | 2.19 [2.15, 2.23] | 441 [431, 451] | 619 [596, 661] | 800 [684, 890] | 0.998 | 0 / 500 |
| 8 | 8.60 [8.24, 8.91] | 872 [851, 895] | 1320 [1247, 1387] | 1553 [1463, 1865] | 1.000 | 0 / 500 |
| 32 | 11.96 [10.52, 13.23] | 2483 [2446, 2537] | 3713 [3485, 3861] | 4624 [4111, 4831] | 1.000 | 0 / 500 |

Measured on `NVIDIA GeForce RTX 3060 (12288 MiB)`, serving `Qwen/Qwen2.5-1.5B-Instruct` with adapter `checkpoints/lambda_frontier-lam0.05`, server config `414ba189da80`. Closed loop, 500 requests per level after 32 warmup, 120s timeout, 4866 distinct questions. 95% intervals: percentile bootstrap over requests (1000 resamples) for latency, 10 batch means for throughput.

**Interpretation** *(written after the results)*: at concurrency 8 the server does 3.9 times the work of one request at a time
for twice the median latency; at 32 throughput rises another 39% while the median nearly
triples, to 2.5 s, so the card is saturated past 8. Every request succeeded and 99.8–100%
of episodes reached an answer. One request is one whole episode, which for this policy is
almost always one search and one answer (section 7).

**How to read the table:**

- **Every cell is a point estimate and its 95% interval.** Latency percentiles
  use a percentile bootstrap over requests; throughput uses batch means over
  slices of the measured window, because requests are not independent samples
  of a rate.
- **A percentile needs a tail.** p99 is reported only with at least five
  requests above it, so 500 per level; below that the cell says `n/a` rather
  than printing a maximum under another name.
- **Answered** is the fraction of successful requests whose episode reached
  `<answer>`. A policy that gives up early is fast, and this column is what
  stops that from reading as good latency.
- **Failed** is counted, never dropped. Latency is computed over successful
  requests only, so a row with any failure is not this table, and the script
  exits 1 on it.
- **Throughput is biased low.** Warmup requests still in flight when the window
  opens finish uncounted, and the window closes on a drain. Both edges cost
  completions; neither adds any.

A latency number is not comparable across machines, so the hardware line is part
of the result and not a footnote. The script prints it under the table, read
from the policy server's `/health` — the machine that answered, not the one the
script was launched from.

---

## 9. Success criteria

The brief (§2) sets ten success criteria and requires all of them. This is the audited
list, not a summary of one: **eight are met and two are partly met.**

| Criterion | State | Evidence |
|---|---|---|
| Trained checkpoint beats base and vanilla RAG on held-out F1 | **met** in distribution; **not met** out of it | paired F1 +0.186 over `no_retrieval`, +0.073 over `vanilla_rag` (section 4); out of distribution -0.030 and -0.011 (section 5) |
| Unsupported-claim rate strictly below prompted RAG | **met** | -0.031 [-0.047, -0.014], paired on 3,157 (section 1); small, and partly bounded by the metric's floor (section 10) |
| Searches per question at or below the prompted baseline | **met** | 1.03 against 1.36, -0.329 [-0.346, -0.311] (section 1) |
| Holds on an OOD set never trained on | **met** for the claim | against `prompted_iterative` all three clauses hold on Musique + Bamboogle (section 5); the first criterion does not |
| Every accuracy number carries a 95% bootstrap CI | **met** | `bootstrap_ci`, 1000 resamples, and `EvalReport` has no bare float accuracy field |
| 4 baselines on identical eval sets with the identical retriever | **met** | one `context.json` per set, retriever `de2d9bdcc12d-e7b67c849d5f578f` in every report; `check_comparable` passed for all ten comparisons |
| Lambda sweep, 4+ points, plotted as a frontier | **met, with no monotone trade-off** | four runs, table and figure (section 6); the diagnostic reports no trade-off across all four, and finds one from λ=0.02 up |
| Jenkins green on `main`, all stages | **met** for the stages that run on every merge | `continuous-integration/jenkins/branch` green on `6ddaf3e`; the two nightly GPU stages are switched off until the Jenkins machine's GPU switches are set |
| `mypy --strict` clean, zero ignores outside `pyproject.toml` | **met** | CI typecheck stage |
| Report published with plots, 3+ failure cases, W&B links | **met except the W&B links** | this file, the frontier figure and the training curves; four failure cases from real training (section 7); the W&B runs could not be synced, so the per-step training logs are committed in their place (section 11) |

Two rows are only partly met: the first, which holds in distribution and not out of it, and
the last, which has no W&B links. The committed training logs carry the numbers those links
would have shown, but the criterion names links. The brief asks for all of them, so by its own
rule the project has not met every criterion, and this table does not round either row up.

---

## 10. Threats to validity

Written before any result existed, so the list could not be shaped by the results. The one
entry added afterwards, on the unsupported rate's floor, is marked.

**The eval set may be too small to resolve the claim.** Written when the plan
was n=500, where intervals of roughly ±0.02 F1 would leave a 0.03 F1 gap
undecided. The sets became 4,000 in distribution and 2,542 out of it (section
2), which brings the baselines' intervals to about ±0.01; a gap smaller than
its paired interval is still reported as unresolved, not as a weaker win. The
frontier tests show the same rule: a 0.03 gap between adjacent lambdas with
overlapping intervals is reported as `contested`.

**Faithfulness is NLI entailment, not truth.** A claim entailed by a retrieved
passage is supported by that passage; if the passage is wrong, the claim scores
as faithful. The metric measures grounding, and this report should say grounding.

**At two-token answers the unsupported rate has a floor.** A claim is an answer sentence
(`extract_claims`), and every system here answers in about two tokens, so a claim is usually
a bare name. Whether a passage entails a bare name is not what NLI is built to judge. Answers
that appear word for word in the passages their own episode retrieved are still scored
unsupported 20–23% of the time, by every system with retrieval: 0.201 (`vanilla_rag`) to
0.231 (`sft_only`), with the four policies at 0.209–0.227
(`spikes/measure_hack_canaries.py`). Most of the measured rate is out of reach of any policy
that answers this briefly, and that is the likeliest reason the faithfulness term moved
nothing (failure case 12). *This entry was added after the results.*

**`unsupported_rate` is only defined where a system answered.** Comparing it
across systems that answered different subsets is the trap `compare_runs` scopes
around; the count behind the delta is reported for exactly that reason.

**The reward penalises searches, and the frontier axis is searches.** A policy
can lower the cost axis without learning evidence sufficiency — by answering
sooner and worse. That is why accuracy and the unsupported rate are both on the
frontier table: a point that buys fewer searches while hallucinating more is not
on the frontier this project is claiming.

**Precision@k is title-level.** `normalize_title` matching counts a retrieved
passage as relevant when its title is a gold supporting title, which over-credits
a hit on the right article at the wrong paragraph.

**One seed.** One seed per configuration (seed 42, `configs/base.yaml`): the
four lambda runs, the SFT run and every eval share one 12 GB card. A single-seed
RL result is a sample of one from a high-variance process, so a difference
between two lambdas is evidence about those two runs, not about lambda in
general.

---

## 11. Training logs and run records

The brief (§2) asks for W&B run links. The W&B project is `verisearch`
(`logging.wandb_project` in `configs/base.yaml`).

**The training runs were logged offline and could not be synced.** The training machine runs
with `WANDB_MODE=offline`, so each run is a folder under `wandb/` in the training checkout,
named by its run ID (the table below). The sync to wandb.ai did not go through, so there are
no run links, and section 9 counts the criterion as not met.

**The per-step numbers are committed instead,** from the same source W&B would have read.
Each GRPO run's trainer saved its whole log history, one entry per step, in its last
`trainer_state.json`; SFT's console log kept its per-step loss. `spikes/training_curves.py
export` copies them into `results/tables/training/`, one CSV per run (reward, its spread, the
zero-variance share, KL, completion length, the vLLM-trainer log-prob gap, loss, gradient
norm and step time), and `plot` draws the figure below from those CSVs and writes the
per-run summary, [`results/tables/training.md`](../results/tables/training.md). What has no
committed equivalent is W&B's system charts (GPU memory and temperature).

![Training curves for the four lambda runs and SFT](../results/figures/training_curves.png)

*Figure 2. GRPO training for the four λ runs (50-step trailing means; KL as a trailing
median) and the SFT loss, from the trainer's own logs.*

**Interpretation** *(written after the results, on 2026-12-27)*:

- **Reward rises, then stays noisy.** The step mean goes from 0.55–0.60 over steps 1–100 to
  0.75–0.83 over steps 901–1,000. One step is one question, so even the 50-step mean moves by
  about 0.1. The reward includes the search penalty, so its level does not compare across
  lambda.
- **λ=0.02 is the run apart.** Its completions grew from 59 to 68 tokens while the other three
  fell to 27–34 (it kept its `<think>` turn; failure case 11), it had 28 zero-variance steps
  against 134–177 (failure case 9), and its vLLM-trainer log-prob gap over steps 501–1,000
  averaged 0.022 against 0.027–0.030.
- **KL's 50-step median stays under 0.13, and single steps spike.** The largest is 1,433, at
  λ=0.1 step 871 (failure case 8); `training.md` lists each run's maximum and how many steps
  passed 1.

A run's CSV is `results/tables/training/<run name>.csv`. λ=0's joins two runs, as its row
below does: steps 1–500 from the cut run, 501–1,000 from the resumed one.

Evaluations do not log to W&B. Each one writes `run.json` beside its report: the system, the
checkpoint, the retriever fingerprint, the sampling settings, the config fingerprint and the
worker count. That file is the record for the eval rows.

| Run | Purpose | W&B run ID, or record |
|---|---|---|
| `test_in_dist_4000-no_retrieval`, `test_ood_2542-no_retrieval` | base model eval | `run.json` under `results/raw/<set>/no_retrieval/` |
| `test_in_dist_4000-vanilla_rag`, `test_ood_2542-vanilla_rag` | vanilla RAG eval | `run.json` under `results/raw/<set>/vanilla_rag/` |
| `test_in_dist_4000-prompted_iterative`, `test_ood_2542-prompted_iterative` | prompted iterative eval | `run.json` under `results/raw/<set>/prompted_iterative/` |
| `sft` | SFT-only training | `5jek1pmk` (eval: `run.json` under `results/raw/<set>/sft_only/`) |
| `lambda_frontier-lam0.05` | trained policy, final | `g54rvfv2` (same run as the λ=0.05 row) |
| `lambda_frontier-lam0` | sweep, lambda=0 | `fdlds9h5` (steps 1–716, cut; failure case 10), `o1qxffgu` (resumed, steps 501–1,000) |
| `lambda_frontier-lam0.02` | sweep, lambda=0.02 | `rfft76h2` |
| `lambda_frontier-lam0.05` | sweep, lambda=0.05 | `g54rvfv2` |
| `lambda_frontier-lam0.1` | sweep, lambda=0.1 | `i52nvq0x` |

A run whose config fingerprint is not in this table did not produce a number in
this report. `Config.fingerprint` is serialised into run metadata so the mapping
is checkable after the fact.

---

## 12. Reproduction

The sequence that produced every number in this file, in the order it ran. Two
environments, because vLLM's kernels need 3.12 and nothing else does:

- **Python 3.11**, `uv pip install -e '.[dev,data,retrieval,plot]'`: data, index,
  the retrieval service, contexts, the frontier and the comparisons (CPU).
- **Python 3.12**, `uv sync --locked --extra dev --extra train --python 3.12`:
  anything that runs vLLM — `serve-policy`, `eval-run`, training (GPU).

`CFG` below is `--config configs/base.yaml configs/gpu_12gb.yaml`; the training
scripts read the same two files from `configs/sweep_lambda.yaml`.

```bash
C="python -m verisearch.cli"; P=data/processed
CFG="--config configs/base.yaml configs/gpu_12gb.yaml"

# 1. Data and index. The download is the only network step.
scripts/00_prepare_data.sh               # splits, corpus.jsonl, leakage.json, manifest.json
scripts/01_build_index.sh                # prints the retriever fingerprint

# 2. The fixed sets, all seeded.
$C train-sample --questions $P/hotpotqa_train.jsonl $P/2wikimultihopqa_train.jsonl \
    --per-file 1000 --out $P/train_sample_2000.jsonl
for d in hotpotqa 2wikimultihopqa; do
  $C regression-set --examples $P/${d}_test.jsonl --n 2000 --split test --seed 42 \
      --out $P/${d}_test_2000.jsonl
done
cat $P/hotpotqa_test_2000.jsonl $P/2wikimultihopqa_test_2000.jsonl > $P/test_in_dist_4000.jsonl
cat $P/musique_ood.jsonl $P/bamboogle_ood.jsonl > $P/test_ood_2542.jsonl
$C regression-set --examples $P/hotpotqa_dev.jsonl --n 100 --split dev \
    --out data/regression/hotpotqa_dev_100.jsonl

# 3. One context per set: the examples and the retriever every run on it shares.
$C eval-context --index data/index/corpus --examples $P/test_in_dist_4000.jsonl \
    --dataset hotpotqa+2wikimultihopqa --split test --k 3 \
    --out results/raw/test_in_dist_4000/context.json
$C eval-context --index data/index/corpus --examples $P/test_ood_2542.jsonl \
    --dataset musique+bamboogle --split ood --k 3 \
    --out results/raw/test_ood_2542/context.json
$C eval-context --index data/index/corpus --examples $P/train_sample_2000.jsonl \
    --dataset hotpotqa+2wikimultihopqa --split train \
    --out results/raw/train_sample_2000/context.json
$C eval-context --index data/index/corpus --examples data/regression/hotpotqa_dev_100.jsonl \
    --dataset hotpotqa --split dev --out results/raw/dev100/context.json

# 4. The retrieval service, up for everything below.
$C serve-retrieval --index data/index/corpus --corpus $P/corpus.jsonl

# 5. The untrained systems (3.12, behind `$C serve-policy --checkpoints checkpoints
#    --gpu-memory 0.6`). Baseline 3 on the training questions first: SFT learns
#    from its correct episodes.
$C eval-run --kind prompted_iterative --examples $P/train_sample_2000.jsonl \
    --context results/raw/train_sample_2000/context.json --run-name train-prompted \
    --out-dir results/raw/train_sample_2000/prompted_iterative $CFG
for set in test_in_dist_4000 test_ood_2542; do
  for kind in prompted_iterative vanilla_rag no_retrieval; do
    $C eval-run --kind $kind --examples $P/$set.jsonl \
        --context results/raw/$set/context.json --run-name $set-$kind \
        --out-dir results/raw/$set/$kind $CFG
  done
done

# 6. Training (3.12, serve-policy stopped: training colocates its own vLLM).
python -m verisearch.train.sft --run results/raw/train_sample_2000/prompted_iterative \
    --out checkpoints/sft --config configs/base.yaml --config configs/gpu_12gb.yaml
PHASE=train scripts/04_sweep.sh --resume # lambda 0, 0.02, 0.05, 0.1; 1,000 + 1,000 questions
                                         # --resume: lambda=0 went on from step 500 (failure case 10)

# 7. The trained systems (serve-policy again, now serving every adapter).
for set in test_in_dist_4000 test_ood_2542; do
  $C eval-run --kind sft_only --examples $P/$set.jsonl --context results/raw/$set/context.json \
      --run-name $set-sft_only --out-dir results/raw/$set/sft_only \
      --checkpoint checkpoints/sft --model sft --workers 4 $CFG
done
PHASE=eval EXAMPLES=$P/test_in_dist_4000.jsonl \
    CONTEXT=results/raw/test_in_dist_4000/context.json scripts/04_sweep.sh --workers 4
ln -s ../sweep_lambda/lambda_frontier-lam0.05 results/raw/test_in_dist_4000/trained
for lam in 0.05 0 0.02 0.1; do      # out of distribution; 0.05 is the `trained` column
  out=results/raw/test_ood_2542/sweep/lambda_frontier-lam$lam
  [ $lam = 0.05 ] && out=results/raw/test_ood_2542/trained
  $C eval-run --kind trained --examples $P/test_ood_2542.jsonl \
      --context results/raw/test_ood_2542/context.json --run-name test_ood_2542-lambda_frontier-lam$lam \
      --out-dir $out --checkpoint checkpoints/lambda_frontier-lam$lam \
      --model lambda_frontier-lam$lam --workers 4 $CFG
done
$C eval-run --kind trained --examples data/regression/hotpotqa_dev_100.jsonl \
    --context results/raw/dev100/context.json --run-name regression-reference \
    --out-dir data/regression/reference \
    --checkpoint checkpoints/lambda_frontier-lam0.05 --model lambda_frontier-lam0.05 \
    --workers 4 $CFG

# 8. The frontier and section 1's comparisons (3.11, CPU), candidate minus reference.
FIGURE=results/figures/frontier.png OUT=results/frontier.md scripts/04_sweep.sh
for set in test_in_dist_4000 test_ood_2542; do
  for ref in prompted_iterative vanilla_rag no_retrieval sft_only; do
    $C eval-compare --reference results/raw/$set/$ref --candidate results/raw/$set/trained \
        --out results/raw/comparisons/$set-trained-vs-$ref.json
  done
  $C eval-compare --reference results/raw/$set/prompted_iterative \
      --candidate results/raw/$set/sft_only \
      --out results/raw/comparisons/$set-sft_only-vs-prompted_iterative.json
done

# 8b. Section 11's training curves: export reads the checkpoints, plot reads only the CSVs.
python spikes/training_curves.py export --checkpoints checkpoints --out results/tables/training
python spikes/training_curves.py plot --data results/tables/training \
    --figure results/figures/training_curves.png --table results/tables/training.md

# 9. Serving (serve-policy up): the policy server, then the benchmark.
$C serve-api --model lambda_frontier-lam0.05 --checkpoint checkpoints/lambda_frontier-lam0.05 $CFG
CONFIG="configs/base.yaml configs/gpu_12gb.yaml" scripts/05_serve_bench.sh   # dev questions, 1/8/32
```

Every eval-run writes `results.jsonl`, `report.json`, the trajectories and
`run.json` into its `--out-dir`; the tables above are those reports, pasted.
`results/raw/` and `checkpoints/` are git-ignored, so the numbers live with the
machine that measured them, and the fingerprints are what tie them to this
sequence. What is committed is what this file shows: `results/tables/`,
`results/frontier.md` and the two figures.

**Workers.** `eval-run` runs 16 episodes at once by default, and step 5 did. The
out-of-distribution `prompted_iterative` and `vanilla_rag` runs were redone after [#63](https://github.com/stuBBornButterfly/VeriSearch/pull/63), at 16
and 8; both held the GPU at 84–88 °C, so step 7 ran at 4, which held it at 81–84 °C. The count changes how
episodes are batched, not how they are decoded: greedy, one episode per question. vLLM does
not promise bit-identical output across batch sizes, so a rerun at another count can differ
on the odd token; it does not change what is measured. Each `run.json` records its count.

`01_build_index.sh`, `02_train.sh` and `04_sweep.sh` honour `--plan`, which
runs everything up to the first write and stops. If a rebuilt index produces a different retriever fingerprint,
the numbers in this report were measured against something else, and the report
is stale rather than merely old.

---

## Contributions

| | |
|---|---|
| Ayesha Siddika (70%) | project lead; retrieval, data, eval harness, baselines, metrics, frontier, serving, faithfulness scorer, CI, this report |
| Tahsinul Haque Dhrubo (30%) | RL core: episode loop, parser, reward components, GRPO training loop and masking; `rl_method.md` and `failure_cases.md` |

Method detail for the RL half is in **[`rl_method.md`](rl_method.md)**. Reviews
and merges: Ayesha. The ownership split is set in the brief (§0) and is reported
here because a joint result with an unstated split is not a reportable one.

---

## Appendix A. How the numbers are produced

No number in this report was typed by hand. Each results table is the printed output of one
of the commands below, pasted rather than retyped; an HTML comment above each table names the
function that printed it. The commands:

```bash
# The two servers every run talks to: the index, and the policy with every
# trained adapter under its run name.
python -m verisearch.cli serve-retrieval --index data/index/corpus --corpus data/processed/corpus.jsonl
python -m verisearch.cli serve-policy

# Once per eval set. Pins the examples and the retriever every run shares.
python -m verisearch.cli eval-context --index data/index/corpus \
    --examples data/processed/test_in_dist_4000.jsonl \
    --dataset hotpotqa+2wikimultihopqa --split test --k 3 \
    --out results/raw/test_in_dist_4000/context.json

# Once per system in the baseline table. Writes results, report, trajectories
# and run.json into --out-dir.
python -m verisearch.cli eval-run --kind prompted_iterative \
    --examples data/processed/test_in_dist_4000.jsonl \
    --context results/raw/test_in_dist_4000/context.json \
    --run-name test_in_dist_4000-prompted_iterative \
    --out-dir results/raw/test_in_dist_4000/prompted_iterative

# The headline: paired deltas, candidate minus reference, and the joint claim.
python -m verisearch.cli eval-compare \
    --reference results/raw/test_in_dist_4000/prompted_iterative \
    --candidate results/raw/test_in_dist_4000/trained

# The sweep: train every lambda, evaluate every lambda, then the frontier.
PHASE=train scripts/04_sweep.sh
PHASE=eval EXAMPLES=... CONTEXT=... scripts/04_sweep.sh
FIGURE=results/figures/frontier.png scripts/04_sweep.sh

# Serving, at concurrency 1/8/32.
scripts/05_serve_bench.sh
```

`EvalReport.summary()`, `Comparison.summary()`, `frontier_table()` and
`BenchReport.table()` are the four functions that produce these numbers. If a
row here has no function behind it, that row is the bug.

`tests/test_report.py` checks this file against the code: every metric field on
`EvalReport`, every `BaselineKind`, every `FailureReason`, every `Comparison`
delta and every lambda in `configs/sweep_lambda.yaml` must have a row or a
column here. Add a metric to the model and this file fails until it has a home.
Rename one and it fails until the row is renamed with it. Rows are tied to field
names by `field:` HTML comments, which carry the coupling without rendering.

---

## Appendix B. Glossary

| Term | Meaning in this report |
|---|---|
| Multi-hop F1 | token-level F1 between the normalised answer and the best-matching gold answer |
| Exact match (EM) | 1 if the normalised answer equals a gold answer, else 0 |
| Unsupported-claim rate | for each answer, the share of its claims that no passage retrieved in the same episode entails, averaged over answered questions; entailment is judged by an NLI model (`DeBERTa-v3-base-mnli-fever-anli`, threshold 0.5) |
| Precision@k, recall@k | share of retrieved passages that are gold, and share of gold passages retrieved, matched by page title, k = 3 |
| Searches per question | search calls in an episode, averaged over questions |
| λ (lambda) | the cost per search in the reward, `λ × searches / 4` |
| GRPO | Group Relative Policy Optimization: each question is answered 8 times, and each episode is scored relative to the others in its group; no value network |
| SFT | supervised fine-tuning, here on the prompted model's correct training episodes |
| LoRA | a low-rank adapter trained on top of the frozen base model |
| KL | divergence of the policy from the starting model, penalised with β = 0.04 |
| NLI | natural-language inference: whether a passage entails a claim |
| In distribution / out of distribution (OOD) | test questions from the training datasets / from datasets never trained on |
| Paired 95% CI | percentile bootstrap over per-question differences, 1,000 resamples |
