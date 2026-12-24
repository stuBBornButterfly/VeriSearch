# Failure cases

Owner: Tahsinul Haque Dhrubo (cases 1-5); Ayesha Siddika from 2026-12-24, when she took over the
RL half (case 6 on). Reward hacks, degenerate policies and surprises, written down the day they
are seen.

PROJECT.md section 6: *"If hacking occurs, do not just patch it. Document it."* A silently
patched hack is worth nothing to anyone; a documented one with its mitigation is the most
valuable content in the report.

**Status: no reward hack yet.** That needs a training run long enough for the policy to find
one, and P3 has not run at length. Five findings from building and first running the loop are
recorded below, because the same rule applies to them: write it down the day it happens.

**None of cases 1-6 counts toward success criterion 10's "3+ failure cases".** Cases 1, 2, 4,
5 and 6 are engineering failures; case 3 is what a dead reward looks like, not a hack.
The cases that count have to come from real training, starting with the first long 1.5B run.

## 1. Unparseable generations trained on nothing

- **Seen:** 2026-10-21, the first real run of `scripts/02_train.sh --smoke`
  (Qwen2.5-0.5B, group 4, fake retriever, 2 steps). No W&B link worth having: it crashed on
  step 1.
- **Symptom:** `IndexError: list index out of range` raised inside TRL, at
  `grpo_trainer.py:2325`, where it indexes `ids[-1]` on every completion to decide whether the
  rollout was truncated.
- **Diagnosis:** mine, not TRL's. The 0.5B policy answered in bare prose - no tags at all - so
  `parse_turn` returned no turns, and the episode loop attached that generation's token ids to
  the last turn, of which there were none. The tokens were dropped and the rollout reached the
  trainer with an empty completion.
- **Why it matters past the crash:** those tokens are exactly what GRPO has to push down. A
  rollout that fails to produce a usable trajectory is the negative example the policy learns
  from. Dropping it silently would have trained on nothing while the no-answer penalty still
  reported -0.5 - a quiet hole in the training signal instead of a traceback. The crash was the
  lucky outcome.
- **Mitigation:** a generation that parses to no turns is kept as a `TurnKind.UNPARSED` turn
  carrying its ids, so it carries loss, with `Trajectory.parse_failure` recording why it went
  nowhere (`env/episode.py`). `UNPARSED` joined the frozen contract on #2 and is on `main`, so
  a trajectory dump says the policy ignored the format rather than that it reasoned and gave up.
  `build_payload` separately refuses an empty completion with its own message rather than
  letting it reach TRL (`train/rollout.py`). Both tested.
- **Status:** mitigated.

## 2. The nightly gate failed for its own bookkeeping

- **Seen:** 2026-10-21, the second run, immediately after fixing case 1.
- **Symptom:** `final loss nan` / `FAIL: the loss is not finite`, while the loop had in fact
  run fine - 2 GRPO steps in 6 seconds, rollouts generated, rewards computed, importance
  sampling ratios between 0.58 and 1.34.
- **Diagnosis:** `logging_steps` was left at the transformers default of 500, so a 2-step run
  logged no per-step `loss` at all, and my summary read an empty history as NaN. The nightly
  `smoke-train` stage asserts the loss is finite, so a correct run would have reported red.
- **Why it matters:** a gate that fails for its own reasons is worse than no gate. The next
  person to see it red stops believing it, and then it stops catching the thing it exists for.
- **Mitigation:** `logging_steps=1` - a smoke run is 5 steps and a dev run 150, so the default
  logs nothing, and the per-step series in section 9 is the only way a reward hack is visible
  while it happens. `summarize_history` reads the per-step `loss` series and falls back to the
  final `train_loss`; a history with nothing usable stays NaN and still fails, because 0.0
  would be a passing grade nobody measured.
- **Status:** mitigated.

## 3. Not a hack, but the shape of one: zero-variance groups

- **Seen:** 2026-10-21, the same smoke runs.
- **Symptom:** `reward -0.5` for all four rollouts in the group, `reward_std 0`,
  `frac_reward_zero_std 1`, `train_loss 0`. Every rollout hit the no-answer penalty and nothing
  else, so GRPO's advantage - `(r_i - mean(r)) / std(r)` - was zero for every rollout and the
  step moved nothing.
- **Diagnosis:** expected at 0.5B with a 128-token turn budget: the policy never produced a
  well-formed answer, so every rollout scored identically. Not a bug and not a hack - but it is
  what a *dead* reward looks like, and P2's exit criterion exists to rule it out (spread 15-60%
  non-trivial).
- **What to watch:** `frac_reward_zero_std` is the canary. At 1.0 the run is burning GPU time
  to learn nothing, whatever the loss curve says.
- **Status:** expected for this configuration; the measurement at P2 is what decides whether it
  persists at 1.5B.

## 4. Training replayed a context the model never sampled from

- **Seen:** 2026-10-23, in Ayesha's review of #31. Not found by a run, and no run would have
  shown it. She reproduced it with a character-level tokenizer and a recording generator.
- **Symptom:** none in any metric. On turn 2, the policy was sampled from
  `</search>\n<info>\n...\n</info>\n` and the trainer replayed `</search><info>\n...\n</info>`.
- **Diagnosis:** mine. The episode loop rebuilt the transcript from decoded text: the overshoot
  after `</search>` was cut and newlines were added around `<info>`, and the policy re-encoded
  that string every turn. The payload spliced the raw generated ids and `encode(info)` instead.
  With Qwen2.5's tokenizer, the context after one search was 218 ids one way and 220 the other,
  and the first difference was already at the prompt's join with `<think>`.
- **Why it matters:** every token from turn 2 on was trained on a context it wasn't sampled from,
  and the importance-sampling ratio compared log-probabilities across two contexts. The loss
  mask was right throughout, which is why the blocking masking test passed. This is the class of
  bug the project worries about most: wrong, silent, and invisible in a training curve.
- **Mitigation:** the token ids are the source of truth. Training's episode keeps a running id
  context and hands the policy that list, never a string; the separators are part of the
  injected text, and overshoot is cut from both streams at the token that closed the search
  (`rl_method.md`, section 2). The test asserts `generator.calls[k] == prompt_ids +
  completion_ids[:prefix]` for every turn, with a stand-in tokenizer in CI and Qwen's real one in
  `tests/test_token_context_qwen.py`.
- **Status:** mitigated, on #28 and #31.

## 5. The 1.5B smoke run did not fit, three times

- **Seen:** 2026-10-25, the first runs of `scripts/02_train.sh --smoke --steps 5` on Qwen2.5-1.5B,
  the size the nightly stage uses by default. Logs: `outputs/smoke_1.5b_oom_step1.log`,
  `outputs/smoke_1.5b_oom_step3.log`, then `outputs/smoke_1.5b.log` for the run that passed.
- **Symptom, in order:**
  1. vLLM refused to start: 0.88 GiB of KV cache needed for a 32,768-token window, 0.63 GiB
     available.
  2. `torch.OutOfMemoryError` in `selective_log_softmax` on step 1, with eight rollouts per
     forward pass.
  3. `torch.OutOfMemoryError` in the no-grad log-prob pass on step 3, with two per pass, after
     two good steps, at a 15.6 GB peak.
- **Diagnosis:** the earlier smoke runs used 0.5B with short turns. At 1.5B, vLLM's window
  defaulted to the model's maximum, and full-vocabulary logits for several multi-turn
  completions in one pass don't fit beside colocated vLLM on 16 GB.
- **Mitigation:** `vllm_max_model_length=8192` (an episode's worst case is about 7,000 tokens),
  one rollout per forward pass with gradient accumulation over the group, gradient
  checkpointing, and `expandable_segments`. Then: 5 steps, ~22 s/step, peak 14.5 GB. The
  gradient is unchanged: the group is still one optimizer step.
- **What to watch:** 14.5 of 16 GB on the fake corpus. Real passages are longer, so real
  contexts are too. Peak memory goes in the first real run's report, and it decides B7.
- **Status:** mitigated.

## 6. The first real-retrieval run ran out of memory on step 26

- **Seen:** 2026-12-24, the first 150-step overfit run on 20 training questions with the real
  index, on an RTX 3060 (12 GB), with `configs/gpu_12gb.yaml`. Log:
  `checkpoints/logs/overfit-20-oom-step26.log`.
- **Symptom:** 25 good steps (37-58 s each, peak 10.2 GB), then `torch.OutOfMemoryError` in
  the backward pass on step 26: "Tried to allocate 2.02 GiB ... 1.31 GiB is free".
- **Diagnosis:** 2.02 GiB is the size of full-vocabulary log-probs (151,936 classes, float32)
  for a completion of about 3,500 tokens, and the backward pass needs their gradient too. Real
  passages made the contexts the fake corpus never did: the corpus runs to 19,246 characters a
  passage (median 358, p99 1,848), and four searches of three passages can carry several long
  ones. This is consequence 4 in `rl_method.md` section 1, which predicted log-prob memory as
  the scaling wall; on 12 GB it arrived at 1.5B. Nothing also stopped an episode outgrowing
  vLLM's 8,192-token window.
- **Mitigation (#49):** TRL's fused (Liger) GRPO loss, `train.liger_loss`, computes the same
  loss in chunks; TRL's Liger path keeps the env_mask, the vLLM importance ratio and the KL
  term. And `retrieval.max_passage_chars: 1500` cuts passages at a word where they are made,
  so the policy reads and the faithfulness scorer checks the same words; it affects 1.9% of
  passages. The rerun passed step 30 at a 10.4 GB peak.
- **Status:** mitigated.

## 7. The overfit test did not overfit: wrong prompt format, too low a learning rate

- **Seen:** 2026-12-25, the 150-step overfit run on 20 training questions that #49 made fit,
  `base.yaml` as it stood: raw prompts, learning rate 1e-6. Log:
  `checkpoints/archive/2026-12-25-raw-prompts/logs/overfit-20-lr1e-6.log`.
- **Symptom:** nothing moved in 150 steps (7,405 s, 11.3 GB peak).
  - Mean reward by 15-step window: -0.34, -0.25, -0.23, -0.26, -0.21, -0.24, -0.27, -0.30,
    -0.27, -0.26.
  - KL from the reference: 0.0011-0.0012 in every window, the level it reached on step 2.
  - `completions/clipped_ratio`: 0.70-0.85. Three rollouts in four never answered.
  - On its own 20 questions the adapter scored F1 0.015, against the base model's 0.022.
  `dev_1.5b.yaml` says a run that has not overfitted by step 150 means the loop is broken.
- **Diagnosis:** two causes, found separately.
  1. **The prompt.** Qwen2.5-Instruct was handed its opening prompt as raw text, without the
     chat template it was tuned on. On 100 dev questions the base model scored F1 0.010: 73
     episodes ended in a parse error (the answer as prose with no `<answer>` tag) and it
     rambled on to the token limit with no end of turn in sight. With 75% of rollouts
     unanswered, most groups compared failures with failures.
  2. **The learning rate.** 1e-6 is a full fine-tuning rate. The trainer only updates a LoRA
     adapter, and LoRA typically needs about ten times that. KL that never leaves its step-2
     level means the policy did not move, whatever the reward said.
- **Mitigation:** #58 wraps every prompt in the ChatML turn (`model.prompt_format: chatml`), in
  training, eval and SFT alike. The base model on the same 100 dev questions then scores F1
  0.107 [0.069, 0.149], answering 89 of 100. This PR sets the learning rate to 1e-5. The rerun
  with both (`checkpoints/logs/overfit-20.log`, 6,316 s, 10.4 GB peak):

  | 15-step window | 1-15 | 31-45 | 61-75 | 91-105 | 121-135 | 136-150 |
  |---|---|---|---|---|---|---|
  | mean reward | 0.17 | 0.34 | 0.43 | 0.47 | 0.53 | 0.41 |
  | KL | 0.003 | 0.033 | 0.066 | 0.078 | 0.051 | 0.137 |
  | `clipped_ratio` | 0.07 | 0.08 | 0.08 | 0.13 | 0.07 | 0.05 |

  On its 20 questions, against the base model with the same prompts:

  | | base | adapter |
  |---|---|---|
  | EM | 0.05 | 0.10 |
  | F1 | 0.108 [0.020, 0.236] | 0.174 [0.054, 0.340] |
  | answer tokens | 12.9 | 4.8 |
  | unsupported rate | 0.47 | 0.33 |
  | searches per question | 1.20 | 1.00 |
  | retrieved nothing, or hit the turn limit | 15% | 0% |

- **What this does not show:** the two changes went in together. A raw-prompt run at 1e-5 was
  stopped at step 8 to make room for the chat-format one, so the two causes are not measured
  apart. And the adapter learned, but it did not memorise: two of twenty exactly right, with
  confidence intervals that overlap the base model's. It learned what the reward pays for
  across all questions (short answers, a search and an answer every time, fewer unsupported
  claims) before the
  answers to these twenty. The full run, not this one, says whether that becomes held-out F1.
- **What to watch:** searches per question fell to exactly 1.0. That's the retrieval cost
  doing its job on questions one search can answer, or the first step toward the watchlist's
  "never search". The λ sweep separates the two.
- **Status:** mitigated.

## Format for each case

```
### N. Short name

- Seen: date, which run (W&B link), which step
- Symptom: the metric that moved, with numbers
- Trajectory: the raw excerpt that shows it
- Diagnosis: why the policy found this profitable
- Mitigation: what changed, and the measurement that shows it worked
- Status: open | mitigated | accepted
```

## Watchlist

The hacks PROJECT.md section 6 predicts, with the metric that catches each. Pre-registering
them so the first one is recognised rather than explained away.

| Predicted hack | Canary metric |
|---|---|
| Never search, answer from parametric memory | average searches per rollout falls toward 0 |
| Copy passages verbatim to farm faithfulness | answer length rises; `answer_token_count` from `eval/metrics.py` |
| Search once, ignore the results | faithfulness goes flat while correctness moves |
| Degenerate repetition | completion length rises, KL from reference rises |
| Dodge the duplicate-query penalty by re-wording | duplicate rate near zero while queries are near-identical |

The last row is not in PROJECT.md. It came from reading the proposed contract, where
duplicate queries were counted by exact string equality, so `"Paris"` and `"Paris "` were
two distinct queries. Normalisation landed on #2 (`_normalize_query` in `types.py`), which
closes whitespace and case. A paraphrase is still a new query, and that's what the row now
watches.
