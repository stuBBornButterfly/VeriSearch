"""The systems section 8 compares, as `EpisodeRunner`s. C2, part 2.

`harness.evaluate` runs any `EpisodeRunner` over an eval set. This module
provides one per baseline kind, all built on the same policy and retriever, so
the only thing that differs between two rows of the results table is the
system being measured:

- **Prompted iterative RAG, SFT-only, trained** run the full episode loop
  (`env.episode.run_episode`): the same protocol, the same budget, the same
  prompt. They differ only in which weights `vllm serve` holds.
- **No retrieval** (baseline 1) answers in one turn from what the model knows.
  Its prompt is the episode prompt with search taken out, so it measures the
  floor rather than how often the model tries a search it is not allowed.
- **Vanilla RAG** (baseline 2) retrieves once on the raw question, shows the
  passages, and answers in one turn. The retrieval is recorded as a SEARCH turn
  and an INFO turn, exactly as the loop records one, so the trajectory's
  search count and retrieved passages - what precision@k and the
  unsupported-claim rate are computed from - are the ones the answer saw.

Owner: Ayesha (`verisearch/eval/`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from verisearch.env.episode import EpisodeConfig, Policy, run_episode
from verisearch.env.parser import Action, parse_turn
from verisearch.env.protocol import (
    ANSWER_FORMAT,
    check_stop_sequences,
    render_info,
    render_injection,
)
from verisearch.eval.baselines import BaselineKind, EvalError
from verisearch.eval.policy import question_from
from verisearch.types import Termination, Trajectory, Turn, TurnKind

if TYPE_CHECKING:
    from verisearch.data.datasets import QAExample
    from verisearch.eval.harness import EpisodeRunner
    from verisearch.types import Retriever

# The episode prompt (`env/protocol.py`) with search taken out, and the same
# answer-format lines. Each baseline's prompt was chosen the way the episode's
# was: on the same 300 dev questions, base model, greedy, 2026-12-25, between
# the format lines alone and the format lines plus a worked example, keeping
# whichever scored higher for that system. A weak prompt makes a weak baseline,
# and the claim is only as strong as the baseline it beats.
#
# - No retrieval: the first version answered 257 of 300, F1 0.123; format lines
#   alone 0.182; with the worked example 0.227, so it has the example.
# - Vanilla RAG: the first version put its answer in tags only 128 times in
#   300, F1 0.132; format lines alone 0.306; with the example 0.236, so it does
#   not have one.
_ONE_TURN_FORMAT = (
    "You may reason inside <think></think>, then give your answer inside <answer></answer>.\n"
    + ANSWER_FORMAT
)

NO_RETRIEVAL_INSTRUCTIONS = (
    "Answer the question from what you know.\n\n"
    + _ONE_TURN_FORMAT
    + """

Example:

Question: In which country was the director of the film Amélie born?
<think>Amélie was directed by Jean-Pierre Jeunet, who was born in France.</think>
<answer>France</answer>

Now your question.

Question: {question}"""
)

VANILLA_RAG_INSTRUCTIONS = (
    "Answer the question using the retrieved passages below.\n\n"
    + _ONE_TURN_FORMAT
    + """

Question: {question}

Retrieved passages:
{info}"""
)


class LoopRunner:
    """The full episode loop: prompted iterative RAG, SFT-only and trained."""

    def __init__(self, policy: Policy, retriever: Retriever, config: EpisodeConfig) -> None:
        self._policy = policy
        self._retriever = retriever
        self._config = config

    def run(self, example: QAExample) -> Trajectory:
        return run_episode(question_from(example), self._policy, self._retriever, self._config)


class NoRetrievalRunner:
    """Baseline 1: one turn, from what the model knows. Section 8's floor."""

    def __init__(self, policy: Policy, config: EpisodeConfig) -> None:
        check_stop_sequences(config.stop_sequences)
        self._policy = policy
        self._config = config

    def run(self, example: QAExample) -> Trajectory:
        prompt = self._config.wrap(
            NO_RETRIEVAL_INSTRUCTIONS.format(question=example.question.strip())
        )
        return _one_turn(example, prompt, self._policy, self._config, before=())


class VanillaRagRunner:
    """Baseline 2: retrieve once on the raw question, then answer in one turn."""

    def __init__(self, policy: Policy, retriever: Retriever, config: EpisodeConfig) -> None:
        check_stop_sequences(config.stop_sequences)
        self._policy = policy
        self._retriever = retriever
        self._config = config

    def run(self, example: QAExample) -> Trajectory:
        question = example.question.strip()
        passages = tuple(self._retriever.search(question, self._config.top_k))
        prompt = self._config.wrap(
            VANILLA_RAG_INSTRUCTIONS.format(question=question, info=render_info(passages))
        )
        # The retrieval the system made, as the loop records one: a SEARCH turn
        # with the query, and the INFO turn that carried the passages.
        retrieval = (
            Turn(kind=TurnKind.SEARCH, text=question),
            Turn(kind=TurnKind.INFO, text=render_injection(passages), passages=passages),
        )
        return _one_turn(example, prompt, self._policy, self._config, before=retrieval)


def _one_turn(
    example: QAExample,
    prompt: str,
    policy: Policy,
    config: EpisodeConfig,
    *,
    before: tuple[Turn, ...],
) -> Trajectory:
    """One generation, parsed and ended the way the loop would end it.

    A fatal parse is a parse error, as in the loop; the parser reports a turn
    with no action at all as NO_ANSWER. The only other outcome is a search, and
    a one-turn system has none to give, so it is the loop's "asked for a search
    it could not have", SEARCH_BUDGET_EXHAUSTED. Either way there is no answer.
    """
    generation = policy.generate(
        prompt, stop=config.stop_sequences, max_new_tokens=config.max_new_tokens
    )
    parsed = parse_turn(generation.text)
    if parsed.fatal:
        termination, answer = Termination.PARSE_ERROR, None
    elif parsed.action is Action.ANSWER:
        termination, answer = Termination.ANSWERED, parsed.answer
    else:
        termination, answer = Termination.SEARCH_BUDGET_EXHAUSTED, None

    return Trajectory(
        question_id=example.question_id,
        question=example.question,
        gold_answers=example.answers,
        turns=(*before, *parsed.turns),
        answer=answer,
        termination=termination,
        parse_failure=parsed.failure if parsed.fatal else None,
    )


def runner_for(
    kind: BaselineKind,
    policy: Policy,
    retriever: Retriever,
    config: EpisodeConfig,
) -> EpisodeRunner:
    """The runner section 8 specifies for `kind`, over one policy and retriever."""
    if kind is BaselineKind.NO_RETRIEVAL:
        return NoRetrievalRunner(policy, config)
    if kind is BaselineKind.VANILLA_RAG:
        return VanillaRagRunner(policy, retriever, config)
    if kind in (BaselineKind.PROMPTED_ITERATIVE, BaselineKind.SFT_ONLY, BaselineKind.TRAINED):
        return LoopRunner(policy, retriever, config)
    raise EvalError(f"no runner for baseline kind {kind!r}")  # pragma: no cover - enum is closed
