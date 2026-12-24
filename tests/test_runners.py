"""The section 8 systems as runners: what each one does, and what it records.

Owner: Ayesha.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from verisearch.data.datasets import Distribution, QAExample, Split
from verisearch.env.episode import EpisodeConfig, Generation
from verisearch.env.protocol import ANSWER_FORMAT, render_prompt
from verisearch.eval.baselines import BaselineKind, context_for
from verisearch.eval.harness import evaluate
from verisearch.eval.runners import (
    LoopRunner,
    NoRetrievalRunner,
    VanillaRagRunner,
    runner_for,
)
from verisearch.testing import FakeRetriever
from verisearch.types import ParseFailure, Termination, TurnKind

if TYPE_CHECKING:
    from collections.abc import Sequence

CONFIG = EpisodeConfig(
    search_budget=4, max_turns=6, max_new_tokens=256, top_k=2, stop_sequences=("</search>",)
)


class ScriptedPolicy:
    """Returns the scripted turns in order and records every prompt."""

    def __init__(self, *turns: str) -> None:
        self._turns = list(turns)
        self.prompts: list[str] = []

    def generate(self, prompt: str, *, stop: Sequence[str], max_new_tokens: int) -> Generation:
        assert tuple(stop) == CONFIG.stop_sequences
        assert max_new_tokens == CONFIG.max_new_tokens
        self.prompts.append(prompt)
        return Generation(text=self._turns.pop(0))


def example(question: str = "Who wrote the notes on the Analytical Engine?") -> QAExample:
    return QAExample(
        question_id="q1",
        question=question,
        answers=("Ada Lovelace",),
        dataset="hotpotqa",
        distribution=Distribution.IN_DISTRIBUTION,
        supporting_titles=("Ada Lovelace",),
        split=Split.DEV,
    )


# ---------------------------------------------------------------------------
# The loop: prompted iterative RAG, SFT-only, trained
# ---------------------------------------------------------------------------


def test_the_loop_runner_runs_the_episode_loop() -> None:
    policy = ScriptedPolicy(
        "<search>Analytical Engine notes</search>", "<answer>Ada Lovelace</answer>"
    )
    trajectory = LoopRunner(policy, FakeRetriever(), CONFIG).run(example())

    assert trajectory.termination is Termination.ANSWERED
    assert trajectory.answer == "Ada Lovelace"
    assert trajectory.search_queries == ("Analytical Engine notes",)
    assert "You may search at most 4 times" in policy.prompts[0]


# ---------------------------------------------------------------------------
# Baseline 1: no retrieval
# ---------------------------------------------------------------------------


def test_no_retrieval_answers_in_one_turn_with_no_search_offered() -> None:
    policy = ScriptedPolicy("<think>I know this.</think><answer>Ada Lovelace</answer>")
    trajectory = NoRetrievalRunner(policy, CONFIG).run(example())

    (prompt,) = policy.prompts
    assert "Who wrote the notes on the Analytical Engine?" in prompt
    assert "search" not in prompt.lower()
    assert trajectory.termination is Termination.ANSWERED
    assert trajectory.answer == "Ada Lovelace"
    assert trajectory.n_searches == 0
    assert trajectory.retrieved_passages == ()


def test_no_retrieval_that_tries_to_search_ran_out_of_searches() -> None:
    """It asked for a search it could not have: the loop's own name for that."""
    trajectory = NoRetrievalRunner(ScriptedPolicy("<search>ada</search>"), CONFIG).run(example())

    assert trajectory.termination is Termination.SEARCH_BUDGET_EXHAUSTED
    assert trajectory.answer is None
    assert trajectory.parse_failure is None


def test_no_retrieval_with_no_action_is_a_parse_error_that_says_which() -> None:
    trajectory = NoRetrievalRunner(ScriptedPolicy("It was Ada."), CONFIG).run(example())

    assert trajectory.termination is Termination.PARSE_ERROR
    assert trajectory.parse_failure is ParseFailure.NO_ANSWER
    assert trajectory.answer is None


# ---------------------------------------------------------------------------
# Baseline 2: vanilla RAG
# ---------------------------------------------------------------------------


def test_vanilla_rag_retrieves_once_on_the_raw_question_and_shows_the_passages() -> None:
    retriever = FakeRetriever()
    policy = ScriptedPolicy("<answer>Ada Lovelace</answer>")
    trajectory = VanillaRagRunner(policy, retriever, CONFIG).run(example())

    question = "Who wrote the notes on the Analytical Engine?"
    assert retriever.calls == [(question, CONFIG.top_k)]
    passages = trajectory.retrieved_passages
    assert len(passages) == CONFIG.top_k
    (prompt,) = policy.prompts
    assert all(passage.text in prompt for passage in passages)
    assert trajectory.answer == "Ada Lovelace"


def test_every_system_is_asked_for_the_same_answer_format() -> None:
    """A baseline asked for "something short" and a policy asked for "a name, a
    date or a number" are not answering the same question."""
    no_retrieval = ScriptedPolicy("<answer>Ada Lovelace</answer>")
    NoRetrievalRunner(no_retrieval, CONFIG).run(example())
    vanilla = ScriptedPolicy("<answer>Ada Lovelace</answer>")
    VanillaRagRunner(vanilla, FakeRetriever(), CONFIG).run(example())
    loop = render_prompt(example().question, search_budget=4, top_k=2)

    for prompt in (*no_retrieval.prompts, *vanilla.prompts, loop):
        assert ANSWER_FORMAT in prompt


def test_the_real_question_is_the_last_one_in_the_no_retrieval_prompt() -> None:
    policy = ScriptedPolicy("<answer>Ada Lovelace</answer>")
    NoRetrievalRunner(policy, CONFIG).run(example())

    (prompt,) = policy.prompts
    assert prompt.endswith("Question: Who wrote the notes on the Analytical Engine?")


def test_vanilla_rag_records_its_retrieval_as_the_loop_would() -> None:
    """Precision@k, the search count and the unsupported-claim rate are read
    off the trajectory, so the retrieval has to be in it."""
    trajectory = VanillaRagRunner(
        ScriptedPolicy("<answer>Ada Lovelace</answer>"), FakeRetriever(), CONFIG
    ).run(example())

    kinds = [turn.kind for turn in trajectory.turns]
    assert kinds[:2] == [TurnKind.SEARCH, TurnKind.INFO]
    assert trajectory.search_queries == ("Who wrote the notes on the Analytical Engine?",)
    assert trajectory.n_searches == 1


def test_vanilla_rag_that_searches_again_ran_out_of_searches() -> None:
    trajectory = VanillaRagRunner(
        ScriptedPolicy("<search>more</search>"), FakeRetriever(), CONFIG
    ).run(example())

    assert trajectory.termination is Termination.SEARCH_BUDGET_EXHAUSTED
    assert trajectory.n_searches == 2
    assert trajectory.answer is None


# ---------------------------------------------------------------------------
# Which runner for which kind, and through the harness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "runner_type"),
    [
        (BaselineKind.NO_RETRIEVAL, NoRetrievalRunner),
        (BaselineKind.VANILLA_RAG, VanillaRagRunner),
        (BaselineKind.PROMPTED_ITERATIVE, LoopRunner),
        (BaselineKind.SFT_ONLY, LoopRunner),
        (BaselineKind.TRAINED, LoopRunner),
    ],
)
def test_every_kind_has_its_runner(kind: BaselineKind, runner_type: type) -> None:
    assert isinstance(runner_for(kind, ScriptedPolicy(), FakeRetriever(), CONFIG), runner_type)


def test_a_baseline_runs_through_the_harness() -> None:
    examples = [example()]
    context = context_for(
        ["q1"], dataset="hotpotqa", split="dev", retriever_fingerprint="fake", k=CONFIG.top_k
    )
    runner = runner_for(
        BaselineKind.VANILLA_RAG,
        ScriptedPolicy("<answer>Ada Lovelace</answer>"),
        FakeRetriever(),
        CONFIG,
    )
    run = evaluate(
        runner,
        examples,
        run_name="vanilla",
        kind=BaselineKind.VANILLA_RAG,
        context=context,
        resamples=50,
    )
    assert run.report.context.n_examples == 1
    assert run.report.searches_per_question.point == 1.0
    assert run.results[0].exact_match == 1.0
    assert run.results[0].n_searches == 1


@pytest.mark.parametrize("kind", [BaselineKind.NO_RETRIEVAL, BaselineKind.VANILLA_RAG])
def test_the_one_turn_baselines_get_the_configured_prompt_format(kind: BaselineKind) -> None:
    from verisearch.config import PromptFormat

    chat = CONFIG.model_copy(
        update={"prompt_format": PromptFormat.CHATML, "system_prompt": "Be brief."}
    )
    policy = ScriptedPolicy("<answer>Ada Lovelace</answer>")
    runner_for(kind, policy, FakeRetriever(), chat).run(example())
    (prompt,) = policy.prompts
    assert prompt.startswith("<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\n")
    assert prompt.endswith("<|im_end|>\n<|im_start|>assistant\n")
