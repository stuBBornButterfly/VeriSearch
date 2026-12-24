"""Baseline 4: what SFT trains on, and which tokens carry loss.

Owner: Ayesha.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from verisearch.config import load_config
from verisearch.data.datasets import Distribution, QAExample, Split
from verisearch.env.episode import EpisodeConfig, Generation
from verisearch.eval.baselines import BaselineKind, context_for
from verisearch.eval.execute import RunIdentity, run_and_write
from verisearch.eval.policy import Sampling
from verisearch.eval.runners import runner_for
from verisearch.testing import FakeRetriever
from verisearch.train.sft import (
    IGNORED,
    SftError,
    build_dataset,
    build_example,
    main,
    segments,
    successful,
)
from verisearch.types import Passage, Termination, Trajectory, Turn, TurnKind

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

EOS = 0


class CharTokenizer:
    """One id per character, offset so 0 stays free for EOS."""

    def encode(self, text: str) -> list[int]:
        return [ord(c) + 1 for c in text]

    def decode(self, token_ids: Sequence[int]) -> str:
        return "".join(chr(i - 1) for i in token_ids)


def trajectory(answer: str | None = "Ada Lovelace") -> Trajectory:
    info = "\n<info>\n[1] Ada Lovelace: wrote the notes.\n</info>\n"
    turns = [
        Turn(kind=TurnKind.THINK, text="Who wrote them?"),
        Turn(kind=TurnKind.SEARCH, text="Analytical Engine notes"),
        Turn(
            kind=TurnKind.INFO,
            text=info,
            passages=(Passage(doc_id="d1", title="Ada Lovelace", text="wrote the notes."),),
        ),
    ]
    if answer is not None:
        turns.append(Turn(kind=TurnKind.ANSWER, text=answer))
    return Trajectory(
        question_id="q1",
        question="Who wrote the notes?",
        gold_answers=("Ada Lovelace",),
        turns=tuple(turns),
        answer=answer,
        termination=Termination.ANSWERED if answer else Termination.SEARCH_BUDGET_EXHAUSTED,
    )


# ---------------------------------------------------------------------------
# The text
# ---------------------------------------------------------------------------


def test_a_trajectory_renders_back_in_the_protocols_tags() -> None:
    assert segments(trajectory()) == [
        ("<think>Who wrote them?</think>\n<search>Analytical Engine notes</search>", True),
        ("\n<info>\n[1] Ada Lovelace: wrote the notes.\n</info>\n", False),
        ("<answer>Ada Lovelace</answer>", True),
    ]


def test_an_unparsed_turn_is_its_text_as_written() -> None:
    raw = trajectory().model_copy(update={"turns": (Turn(kind=TurnKind.UNPARSED, text="hmm"),)})
    assert segments(raw) == [("hmm", True)]


# ---------------------------------------------------------------------------
# The loss mask - the SFT twin of tests/test_masking.py
# ---------------------------------------------------------------------------


def test_the_prompt_and_every_info_block_carry_no_loss() -> None:
    tokenizer = CharTokenizer()
    example = build_example(trajectory(), "PROMPT", tokenizer, eos_id=EOS, max_length=10_000)
    assert example is not None
    text = tokenizer.decode(
        [
            i
            for i, label in zip(example.input_ids, example.labels, strict=True)
            if label != IGNORED and i != EOS
        ]
    )
    assert "PROMPT" not in text
    assert "<info>" not in text
    assert "wrote the notes" not in text
    assert (
        text
        == "<think>Who wrote them?</think>\n<search>Analytical Engine notes</search><answer>Ada Lovelace</answer>"
    )


def test_every_trained_label_is_the_token_itself_and_eos_ends_it() -> None:
    example = build_example(trajectory(), "P", CharTokenizer(), eos_id=EOS, max_length=10_000)
    assert example is not None
    assert len(example.input_ids) == len(example.labels)
    assert all(
        label in (IGNORED, token)
        for token, label in zip(example.input_ids, example.labels, strict=True)
    )
    assert example.input_ids[-1] == EOS
    assert example.labels[-1] == EOS


def test_a_trajectory_too_long_is_skipped_not_cut() -> None:
    assert build_example(trajectory(), "P", CharTokenizer(), eos_id=EOS, max_length=50) is None


# ---------------------------------------------------------------------------
# Which trajectories
# ---------------------------------------------------------------------------


class Answers:
    """Answers by question: right for even-numbered ids, wrong for odd."""

    def generate(self, prompt: str, *, stop: Sequence[str], max_new_tokens: int) -> Generation:
        right = any(f"Question {i}?" in prompt for i in range(0, 10, 2))
        return Generation(
            text="<answer>Ada Lovelace</answer>" if right else "<answer>Babbage</answer>"
        )


def examples(n: int) -> list[QAExample]:
    return [
        QAExample(
            question_id=f"q{i}",
            question=f"Question {i}?",
            answers=("Ada Lovelace",),
            dataset="hotpotqa",
            distribution=Distribution.IN_DISTRIBUTION,
            split=Split.TRAIN,
        )
        for i in range(n)
    ]


def baseline_three_run(tmp_path: Path, n: int = 6) -> Path:
    """A real run directory, as eval-run writes one, for baseline 3."""
    items = examples(n)
    config = EpisodeConfig(
        search_budget=4, max_turns=6, max_new_tokens=64, top_k=2, stop_sequences=("</search>",)
    )
    out = tmp_path / "prompted"
    run_and_write(
        runner_for(BaselineKind.PROMPTED_ITERATIVE, Answers(), FakeRetriever(), config),
        items,
        identity=RunIdentity(
            run_name="prompted",
            kind=BaselineKind.PROMPTED_ITERATIVE,
            policy_model="base",
            sampling=Sampling(),
            retriever_fingerprint="fake",
            config_fingerprint="cfg",
            workers=1,
            started_at="2026-12-25T00:00:00+00:00",
        ),
        context=context_for(
            [e.question_id for e in items],
            dataset="hotpotqa",
            split="train",
            retriever_fingerprint="fake",
            k=2,
        ),
        out_dir=out,
        scorer=None,
        resamples=20,
        seed=1,
    )
    return out


def test_only_exactly_right_answered_trajectories_are_kept() -> None:
    right = trajectory()
    unanswered = trajectory(answer=None).model_copy(update={"question_id": "q2"})
    from verisearch.eval.harness import score_example

    item = examples(1)[0].model_copy(update={"question_id": "q1"})
    results = [score_example(item, right)]
    assert successful(results, [right, unanswered]) == [right]


def test_the_dataset_is_baseline_threes_wins_with_the_episode_prompt(tmp_path: Path) -> None:
    run = baseline_three_run(tmp_path)
    data, skipped = build_dataset(run, load_config(), CharTokenizer(), eos_id=EOS)
    assert [e.question_id for e in data] == ["q0", "q2", "q4"]
    assert skipped == 0
    prompt = CharTokenizer().decode([i for i in data[0].input_ids if i != EOS])
    # The prompt the episode loop builds, in base.yaml's chat format.
    assert prompt.startswith("<|im_start|>system\nYou are Qwen")
    assert "<|im_start|>user\nAnswer the question using evidence you retrieve." in prompt
    assert "You may search at most 4 times" in prompt
    assert "<|im_end|>\n<|im_start|>assistant\n" in prompt


def test_a_run_with_no_wins_is_refused(tmp_path: Path) -> None:
    run = baseline_three_run(tmp_path, n=1)
    (run / "results.jsonl").write_text(
        (run / "results.jsonl")
        .read_text("utf-8")
        .replace('"exact_match":1.0', '"exact_match":0.0'),
        "utf-8",
    )
    with pytest.raises(SftError, match="no exactly-right"):
        build_dataset(run, load_config(), CharTokenizer(), eos_id=EOS)


def test_the_plan_names_the_source_and_its_wins(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = baseline_three_run(tmp_path)
    assert main(["--run", str(run), "--out", str(tmp_path / "sft"), "--plan"]) == 0
    out = capsys.readouterr().out
    assert "(6 questions, 3 exactly right)" in out
    assert "loss         standard" in out
    assert not (tmp_path / "sft").exists()


def test_a_missing_run_says_so(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--run", str(tmp_path / "absent"), "--out", str(tmp_path / "x"), "--plan"]) == 2
    assert "error:" in capsys.readouterr().out


def test_info_with_no_generation_before_or_after_is_its_own_segment() -> None:
    """Vanilla RAG opens on its retrieval; a budget-exhausted episode can end on one."""
    info = Turn(kind=TurnKind.INFO, text="\n<info>\n[1] x\n</info>\n")
    answer = Turn(kind=TurnKind.ANSWER, text="Ada")
    opens = trajectory().model_copy(update={"turns": (info, answer)})
    ends = trajectory().model_copy(update={"turns": (answer, info)})
    assert segments(opens) == [(info.text, False), ("<answer>Ada</answer>", True)]
    assert segments(ends) == [("<answer>Ada</answer>", True), (info.text, False)]


def test_trained_tokens_counts_only_what_carries_loss() -> None:
    example = build_example(trajectory(), "P", CharTokenizer(), eos_id=EOS, max_length=10_000)
    assert example is not None
    assert example.trained_tokens == sum(1 for label in example.labels if label != IGNORED)
    assert 0 < example.trained_tokens < len(example.labels)


def test_successes_too_long_are_counted_as_skipped(tmp_path: Path) -> None:
    run = baseline_three_run(tmp_path)
    config = load_config()
    tight = config.model_copy(update={"sft": config.sft.model_copy(update={"max_length": 64})})
    data, skipped = build_dataset(run, tight, CharTokenizer(), eos_id=EOS)
    assert data == []
    assert skipped == 3


def test_a_run_without_trajectories_is_refused(tmp_path: Path) -> None:
    run = baseline_three_run(tmp_path)
    (run / "trajectories.jsonl").unlink()
    with pytest.raises(SftError, match="no trajectories at"):
        build_dataset(run, load_config(), CharTokenizer(), eos_id=EOS)


def test_without_plan_it_trains(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import verisearch.train.sft as sft

    seen: list[Path] = []

    def fake_train(config: object, run_dir: Path, out: Path) -> int:
        seen.append(out)
        return 0

    monkeypatch.setattr(sft, "_train", fake_train)
    run = baseline_three_run(tmp_path)
    assert main(["--run", str(run), "--out", str(tmp_path / "sft")]) == 0
    assert seen == [tmp_path / "sft"]
