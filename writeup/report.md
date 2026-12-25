# VeriSearch — results

RL-trained retrieval reasoning with a faithfulness reward. Two-person project;
see [Contributions](#contributions).

> ## Status: skeleton. No number in this file has been measured.
>
> Every result cell reads `{{?}}`. The tables, their rows and their columns are
> fixed now — while the metric schema is being designed — so that filling them
> in later is transcription and not design. PROJECT.md section 15 rule 4: *never
> fabricate a number*. A table that already exists is the cheapest way to keep
> that rule, because the alternative at write-up time is building the table
> around whichever numbers happen to be on hand.
>
> **Before this file is published, `grep '{{' writeup/report.md` must return
> nothing.** A leftover `{{?}}` is an unmeasured claim.
>
> Skeleton written 2026-10-12. Nothing below is a result.

---

## How every table in this file gets filled

Not by hand. Each table has a command above it that prints exactly those rows,
and the rule is paste, never retype. The commands:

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
{{claim-verdict}}
```

| Clause | Required | Delta (95% CI) | Holds |
|---|---|---|---|
| Accuracy up <!--field:f1_delta--> | interval entirely above 0 | `{{?}}` | `{{?}}` |
| Unsupported claims down <!--field:unsupported_rate_delta--> | interval entirely below 0 | `{{?}}` | `{{?}}` |
| Retrievals not up <!--field:searches_delta--> | interval not entirely above 0 | `{{?}}` | `{{?}}` |
| Exact match <!--field:exact_match_delta--> | reported, not required | `{{?}}` | — |

The three clauses are not symmetric on purpose. Accuracy and faithfulness have
to *move* — an interval straddling zero is not an improvement. Retrievals only
have to not get worse, because section 2 asks for "lower than or equal to".

Reference system: `prompted_iterative` (`REFERENCE_BASELINE`). Paired on
`{{n-paired}}` examples; the unsupported-rate delta is scoped to the
`{{n-paired-unsupported}}` examples where **both** systems answered, since an
unanswered question has no claims to check and dropping it from one side only
would bias the delta.

---

## 2. Setup

Nothing in this section is a result, so it can be filled in now and is.

| | |
|---|---|
| Dev policy | `Qwen2.5-1.5B-Instruct` |
| Final policy | `Qwen2.5-1.5B-Instruct`. PROJECT.md planned 3B; 3B in bf16 beside colocated vLLM does not fit 12 GB without 4-bit (`rl_method.md`, "Hardware this runs on") |
| Prompt | one ChatML user turn, Qwen's default system prompt; the episode runs inside the assistant turn (#58) |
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

Section 8 requires every baseline on identical eval sets with the identical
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
from was [0.209, 0.247], about +/-0.02, and on the 4,000 test questions the
untrained baselines' intervals are about +/-0.01 (section 4). Every system is
scored on the same questions, so the deltas in section 1 are paired, which
removes the between-question variance an unpaired difference would carry.

The retriever fingerprint is read out of the index's own `meta.json` by
`verisearch/cli.py eval-context`, and there is no flag to override it. A number
in this report that was measured against a different index is not comparable
with the rest of the table, and the fingerprint is how that gets caught instead
of assumed.

---

## 3. Baselines

The four systems of section 8 plus the system under test, each evaluated by the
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
| Multi-hop F1 <!--field:f1--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| Exact match <!--field:exact_match--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| Unsupported-claim rate <!--field:unsupported_rate--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| Searches per question <!--field:searches_per_question--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| Retrieval precision@k <!--field:precision_at_k--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| Retrieval recall@k <!--field:recall_at_k--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| Answer tokens <!--field:answer_tokens--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| Duplicate-query episode rate <!--field:duplicate_query_episode_rate--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |

Reading notes, written before the numbers so they cannot be chosen to suit them:

- **Unsupported-claim rate is the headline hallucination metric**, and it is
  `n/a` rather than `0.0` for a run that never answered. A zero there would read
  as perfect faithfulness and mean the opposite.
- **Precision@k is `n/a` for `no_retrieval`** — it retrieved nothing, so the
  metric is undefined, not zero.
- **Precision@k and recall@k are `n/a` out of distribution.** Bamboogle ships
  no supporting titles, and Musique's are not carried into the prepared set
  (its paragraphs are not in the corpus, section 5), so there is no gold to
  score retrieval against. Before #63 precision was scored as 0.0 there.
- **`trained` is lambda=0.05**, the `lambda_retrieval_cost` in
  `configs/base.yaml`, fixed before any training run finished. The other three
  lambdas are section 6's; they are not candidates for this column.
- **The unsupported-claim rate of `no_retrieval` is 1.0 by definition.** A claim
  is supported when a retrieved passage entails it, and that system retrieves
  nothing. Its column is there for accuracy, not faithfulness.
- **Answer tokens is a hack canary**, not a quality measure. Section 6: copying
  passages verbatim farms the faithfulness reward, and the signal is length
  climbing while F1 stays flat.

### Failure breakdown

<!-- generated: the `failures` line of EvalReport.summary(). Shares, not counts. -->

| Reason <!--field:failure_breakdown--> | `no_retrieval` | `vanilla_rag` | `prompted_iterative` | `sft_only` | `trained` |
|---|---|---|---|---|---|
| `correct` <!--reason:correct--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| `wrong_answer` <!--reason:wrong_answer--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| `no_answer` <!--reason:no_answer--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| `turn_limit` <!--reason:turn_limit--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| `empty_retrieval` <!--reason:empty_retrieval--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |

**How the buckets are ordered.** `classify_failure` checks `empty_retrieval`,
then `turn_limit`, then `no_answer`: the buckets are causes, ordered, and running
out is the cause of not answering. `turn_limit` counts every episode that ran out
of searches or turns before answering (decision A11, #43). With
`search_budget: 4` and `max_turns: 6` the search budget always runs out first, so
this is mostly `search_budget_exhausted`; each trajectory still records which.
`no_answer` holds what is left: episodes that stopped on a parse error. Before
#43 the order was the other way round and `turn_limit` was empty by
construction.

For `no_retrieval` every miss is `empty_retrieval` by the same order: it never
retrieves, so retrieving nothing is checked first and always holds. Read that
column as correct against not, nothing finer.

### The headline comparison

<!-- generated: Comparison.summary() for trained vs prompted_iterative. -->

```
{{comparison-summary}}
```

Paired per example, not two independent intervals compared by eye. Two
overlapping marginal intervals can still hide a consistent per-question
difference, and two separated ones can be an artifact of which questions each
system happened to answer.

---

## 5. Out of distribution

Section 2 requires the result to hold on a set never trained on. Same metrics,
same harness, Musique + Bamboogle. A result that holds only in distribution is a
result about HotpotQA's distractor construction.

<!-- generated: EvalReport.summary() per run, OOD context. -->

| Metric | `no_retrieval` | `vanilla_rag` | `prompted_iterative` | `sft_only` | `trained` |
|---|---|---|---|---|---|
| Multi-hop F1 <!--field:f1--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| Exact match <!--field:exact_match--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| Unsupported-claim rate <!--field:unsupported_rate--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| Searches per question <!--field:searches_per_question--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| Retrieval precision@k <!--field:precision_at_k--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| Retrieval recall@k <!--field:recall_at_k--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| Answer tokens <!--field:answer_tokens--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| Duplicate-query episode rate <!--field:duplicate_query_episode_rate--> | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |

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

The retriever fingerprint should match section 2's. The *corpus* is shared; only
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

---

## 6. The lambda frontier

Section 6: lambda is the experiment, not a hyperparameter. Four runs differing
in exactly one float, from `configs/sweep_lambda.yaml`.

### Runs that must exist

A sweep where one point crashed leaves three reports, and three points draw a
curve that looks exactly like a complete one. `load_sweep_results` reads the
manifest, not the directory, and names the missing lambda rather than plotting
what it found.

| lambda | run name | report | W&B |
|---|---|---|---|
| 0 <!--lambda:0--> | `lambda_frontier-lam0` | `{{?}}` | `{{?}}` |
| 0.02 <!--lambda:0.02--> | `lambda_frontier-lam0.02` | `{{?}}` | `{{?}}` |
| 0.05 <!--lambda:0.05--> | `lambda_frontier-lam0.05` | `{{?}}` | `{{?}}` |
| 0.1 <!--lambda:0.1--> | `lambda_frontier-lam0.1` | `{{?}}` | `{{?}}` |

lambda=0 cannot be dropped for budget. Every other point is read relative to the
un-penalised run, and `SweepSpec` refuses a manifest without it. If the GPU
budget will not stretch to four 3B runs, cut from the middle and keep 0 and 0.1.

### Frontier

<!-- generated: `frontier_table()` via `scripts/04_sweep.sh`, which writes results/frontier.md. Paste the file. -->

{{frontier-table}}

![Accuracy versus retrieval-count frontier](../results/figures/frontier.png)

The path is the default `scripts/04_sweep.sh` writes to, so the image resolves
the moment the sweep runs and shows as broken until then. That is the intended
state - a placeholder here would have to be remembered, and a broken image
cannot be overlooked.

Accuracy on the figure is **F1, not EM** — EM on multi-hop answers is a coarse,
noisy axis, and a frontier drawn on it moves in steps. Every point in the sweep
is plotted, including dominated ones, marked. A frontier plot that silently omits
the settings that lost is a figure that cannot be argued with.

### Diagnostics

<!-- generated: `SweepDiagnostics.summary()`, included in the table block above. -->

```
{{sweep-diagnostics}}
```

Read this before the figure. The premise is that charging per search makes the
policy search less; if searches did not fall as lambda rose, there is no
trade-off and the figure is a flat scatter presented as a curve.
`verisearch/cli.py frontier` exits 1 in that case — the table is still written,
because the numbers are the evidence for the verdict, but the exit code stops the
sweep script from handing it to a figure.

**A dominated point with overlapping intervals is reported as `contested`, not
as dominated.** Dominance on point estimates alone is not a conclusion the data
carries.

---

## 7. Reward hacking observed

Section 6 lists the four hacks predicted and the guard against each. What
actually happened is in **[`failure_cases.md`](failure_cases.md)** (Dhrubo's
file — this section links, it does not restate), and section 6's instruction is
to document rather than patch.

| Predicted hack | Metric to watch | Observed? |
|---|---|---|
| Never search, answer from memory | searches per question goes to 0 | `{{?}}` |
| Copy passages verbatim to farm faithfulness | answer length climbs | `{{?}}` |
| Search once, ignore results | faithfulness flat | `{{?}}` |
| Degenerate repetition | completion length climbs | `{{?}}` |

Section 2 requires 3+ documented failure cases. Count so far: `{{n-failure-cases}}`.

---

## 8. Serving

Section 9's serving metrics, P5: the trained policy behind vLLM, measured end to
end at three concurrency levels. One request is one question and one whole
episode - every generate call, every retrieval round trip - because that is the
system this project built. A `/v1/completions` benchmark would time the part
vLLM already benchmarks.

<!-- generated: scripts/05_serve_bench.sh (BenchReport.table) -->

| Concurrency | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Answered | Failed |
|---|---|---|---|---|---|---|
| 1 | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| 8 | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |
| 32 | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` | `{{?}}` |

`{{serve-footer}}`

How to read it:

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
from the policy server's `/health` - the machine that answered, not the one the
script was launched from.

---

## 9. Success criteria

Section 2 is binary — all of these must be true, and this is the audited list,
not a summary of one.

| Criterion | State | Evidence |
|---|---|---|
| Trained checkpoint beats base and vanilla RAG on held-out F1 | not measured | section 4 |
| Unsupported-claim rate strictly below prompted RAG | not measured | section 1 |
| Searches per question at or below the prompted baseline | not measured | section 1 |
| Holds on an OOD set never trained on | not measured | section 5 |
| Every accuracy number carries a 95% bootstrap CI | **met in code** | `bootstrap_ci`, 1000 resamples, and `EvalReport` has no bare float accuracy field |
| 4 baselines on identical eval sets with the identical retriever | **enforced in code**, not yet run | `EvalContext` + `check_comparable` |
| Lambda sweep, 4+ points, plotted as a frontier | not measured | section 6 |
| Jenkins green on `main`, all stages | not yet — `main` is still the P0 scaffold | section 10 of PROJECT.md |
| `mypy --strict` clean, zero ignores outside `pyproject.toml` | **met** | CI typecheck stage |
| Report published with plots, 3+ failure cases, W&B links | this file, unfilled | sections 6, 7, 11 |

Two of these are already true because they are properties of the code rather
than of a result, and they are marked that way rather than left blank: the CI
requirement is structural — there is no code path that reports an accuracy
without an interval — and the identical-retriever requirement is a fingerprint
check that exists and passes its tests.

---

## 10. Threats to validity

Written now, before any number exists, because the list is more honest this way.

**The eval set may be too small to resolve the claim.** Written when the plan
was n=500, where intervals of roughly +/-0.02 F1 would leave a 0.03 F1 gap
undecided. The sets became 4,000 in distribution and 2,542 out of it (section
2), which brings the baselines' intervals to about +/-0.01; a gap smaller than
its paired interval is still reported as unresolved, not as a weaker win. The
frontier tests show the same rule: a 0.03 gap between adjacent lambdas with
overlapping intervals is reported as `contested`.

**Faithfulness is NLI entailment, not truth.** A claim entailed by a retrieved
passage is supported by that passage; if the passage is wrong, the claim scores
as faithful. The metric measures grounding, and this report should say grounding.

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

## 11. W&B runs

Section 2 requires run links. Public project: `{{wandb-project}}`.

| Run | Purpose | Link |
|---|---|---|
| `{{?}}` | base model eval | `{{?}}` |
| `{{?}}` | vanilla RAG eval | `{{?}}` |
| `{{?}}` | prompted iterative eval | `{{?}}` |
| `{{?}}` | SFT-only train + eval | `{{?}}` |
| `{{?}}` | trained policy, final | `{{?}}` |
| `{{?}}` | sweep, lambda=0 | `{{?}}` |
| `{{?}}` | sweep, lambda=0.02 | `{{?}}` |
| `{{?}}` | sweep, lambda=0.05 | `{{?}}` |
| `{{?}}` | sweep, lambda=0.1 | `{{?}}` |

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
PHASE=train scripts/04_sweep.sh          # lambda 0, 0.02, 0.05, 0.1; 1,000 + 1,000 questions

# 7. The trained systems (serve-policy again, now serving every adapter).
for set in test_in_dist_4000 test_ood_2542; do
  $C eval-run --kind sft_only --examples $P/$set.jsonl --context results/raw/$set/context.json \
      --run-name $set-sft_only --out-dir results/raw/$set/sft_only \
      --checkpoint checkpoints/sft --model sft $CFG
done
PHASE=eval EXAMPLES=$P/test_in_dist_4000.jsonl \
    CONTEXT=results/raw/test_in_dist_4000/context.json scripts/04_sweep.sh
ln -s ../sweep_lambda/lambda_frontier-lam0.05 results/raw/test_in_dist_4000/trained
for lam in 0.05 0 0.02 0.1; do      # out of distribution; 0.05 is the `trained` column
  out=results/raw/test_ood_2542/sweep/lambda_frontier-lam$lam
  [ $lam = 0.05 ] && out=results/raw/test_ood_2542/trained
  $C eval-run --kind trained --examples $P/test_ood_2542.jsonl \
      --context results/raw/test_ood_2542/context.json --run-name test_ood_2542-lambda_frontier-lam$lam \
      --out-dir $out --checkpoint checkpoints/lambda_frontier-lam$lam \
      --model lambda_frontier-lam$lam $CFG
done
$C eval-run --kind trained --examples data/regression/hotpotqa_dev_100.jsonl \
    --context results/raw/dev100/context.json --run-name regression-reference \
    --out-dir data/regression/reference \
    --checkpoint checkpoints/lambda_frontier-lam0.05 --model lambda_frontier-lam0.05 $CFG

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

# 9. Serving (serve-policy up): the policy server, then the benchmark.
$C serve-api --model lambda_frontier-lam0.05 --checkpoint checkpoints/lambda_frontier-lam0.05 $CFG
CONFIG="configs/base.yaml configs/gpu_12gb.yaml" scripts/05_serve_bench.sh   # dev questions, 1/8/32
```

Every eval-run writes `results.jsonl`, `report.json`, the trajectories and
`run.json` into its `--out-dir`; the tables above are those reports, pasted.
`results/` and `checkpoints/` are git-ignored, so the numbers live with the
machine that measured them, and the fingerprints are what tie them to this
sequence.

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
and merges: Ayesha. The ownership split is PROJECT.md section 0 and is reported
here because a joint result with an unstated split is not a reportable one.
