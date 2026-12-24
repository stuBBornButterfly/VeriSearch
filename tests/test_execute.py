"""Running a system over an eval set and writing its run directory.

Owner: Ayesha.
"""

from __future__ import annotations

import json
import random
import time
from typing import TYPE_CHECKING

import numpy as np
import pytest

from verisearch.data.datasets import Distribution, QAExample, Split
from verisearch.env.episode import EpisodeConfig, Generation
from verisearch.eval.baselines import BaselineKind, EvalContext, EvalError, context_for
from verisearch.eval.execute import (
    RUN_JSON,
    TRAJECTORIES_JSONL,
    RecordingRunner,
    RunIdentity,
    check_serving,
    run_and_write,
)
from verisearch.eval.harness import REPORT_JSON, RESULTS_JSONL, evaluate, read_results
from verisearch.eval.policy import Sampling
from verisearch.eval.runners import runner_for
from verisearch.retrieval.embedder import EmbedderSpec, l2_normalize
from verisearch.retrieval.index import BruteForceIndex
from verisearch.retrieval.service import handle_health
from verisearch.testing import FakeRetriever
from verisearch.types import Trajectory

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from verisearch.eval.harness import EpisodeRunner
    from verisearch.retrieval.index import IndexMeta
    from verisearch.retrieval.service import HealthResponse

CONFIG = EpisodeConfig(
    search_budget=4, max_turns=6, max_new_tokens=64, top_k=2, stop_sequences=("</search>",)
)


class AnswersPolicy:
    """Answers "Ada Lovelace" to everything, after a random short delay, so
    threaded episodes finish out of order."""

    def generate(self, prompt: str, *, stop: Sequence[str], max_new_tokens: int) -> Generation:
        time.sleep(random.uniform(0.0, 0.003))
        return Generation(text="<answer>Ada Lovelace</answer>")


def examples(n: int = 12) -> list[QAExample]:
    return [
        QAExample(
            question_id=f"q{i}",
            question=f"Who wrote note {i}?",
            answers=("Ada Lovelace",) if i % 2 == 0 else ("Charles Babbage",),
            dataset="hotpotqa",
            distribution=Distribution.IN_DISTRIBUTION,
            split=Split.DEV,
        )
        for i in range(n)
    ]


def context(items: Sequence[QAExample], fingerprint: str = "embedder-corpus") -> EvalContext:
    return context_for(
        [e.question_id for e in items],
        dataset="hotpotqa",
        split="dev",
        retriever_fingerprint=fingerprint,
        k=CONFIG.top_k,
    )


def identity(**update: object) -> RunIdentity:
    base = RunIdentity(
        run_name="vanilla",
        kind=BaselineKind.VANILLA_RAG,
        policy_model="Qwen/Qwen2.5-1.5B-Instruct",
        sampling=Sampling(),
        retriever_fingerprint="embedder-corpus",
        config_fingerprint="cfg",
        workers=4,
        started_at="2026-12-24T00:00:00+00:00",
    )
    return base.model_copy(update=update)


def runner() -> EpisodeRunner:
    return runner_for(BaselineKind.VANILLA_RAG, AnswersPolicy(), FakeRetriever(), CONFIG)


# ---------------------------------------------------------------------------
# The run directory
# ---------------------------------------------------------------------------


def test_a_run_writes_results_report_trajectories_and_what_produced_them(tmp_path: Path) -> None:
    items = examples()
    run = run_and_write(
        runner(),
        items,
        identity=identity(),
        context=context(items),
        out_dir=tmp_path / "run",
        scorer=None,
        resamples=50,
        seed=1,
    )

    out = tmp_path / "run"
    assert [r.question_id for r in read_results(out / RESULTS_JSONL)] == [
        e.question_id for e in items
    ]
    lines = (out / TRAJECTORIES_JSONL).read_text(encoding="utf-8").splitlines()
    trajectories = [Trajectory.model_validate_json(line) for line in lines]
    assert [t.question_id for t in trajectories] == [e.question_id for e in items]
    assert all(t.n_searches == 1 for t in trajectories)
    recorded = json.loads((out / RUN_JSON).read_text(encoding="utf-8"))
    assert recorded["policy_model"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert recorded["finished_at"] is not None
    assert (out / REPORT_JSON).is_file()
    assert run.report.exact_match.point == pytest.approx(0.5)


def test_a_trained_run_records_its_lambda_in_the_report(tmp_path: Path) -> None:
    items = examples(4)
    run = run_and_write(
        runner(),
        items,
        identity=identity(kind=BaselineKind.TRAINED, trained_lambda=0.05),
        context=context(items),
        out_dir=tmp_path / "run",
        scorer=None,
        resamples=50,
        seed=1,
    )
    assert run.report.trained_lambda == 0.05
    assert json.loads((tmp_path / "run" / REPORT_JSON).read_text("utf-8"))["trained_lambda"] == 0.05


def test_a_finished_run_is_never_overwritten(tmp_path: Path) -> None:
    out = tmp_path / "run"
    out.mkdir()
    (out / REPORT_JSON).write_text("{}", encoding="utf-8")
    items = examples(2)
    with pytest.raises(EvalError, match="already holds a finished run"):
        run_and_write(
            runner(),
            items,
            identity=identity(),
            context=context(items),
            out_dir=out,
            scorer=None,
            resamples=50,
            seed=1,
        )
    assert (out / REPORT_JSON).read_text(encoding="utf-8") == "{}"


# ---------------------------------------------------------------------------
# Threads: order and progress
# ---------------------------------------------------------------------------


def test_threaded_results_match_one_at_a_time() -> None:
    items = examples(24)
    serial = evaluate(
        runner(),
        items,
        run_name="r",
        kind=BaselineKind.VANILLA_RAG,
        context=context(items),
        resamples=50,
        seed=3,
    )
    threaded = evaluate(
        runner(),
        items,
        run_name="r",
        kind=BaselineKind.VANILLA_RAG,
        context=context(items),
        resamples=50,
        seed=3,
        workers=8,
    )
    assert threaded.results == serial.results
    assert threaded.report == serial.report


def test_workers_below_one_is_refused() -> None:
    items = examples(2)
    with pytest.raises(EvalError, match="workers must be at least 1"):
        evaluate(
            runner(),
            items,
            run_name="r",
            kind=BaselineKind.VANILLA_RAG,
            context=context(items),
            workers=0,
        )


def test_the_recording_runner_keeps_order_and_reports_progress() -> None:
    messages: list[str] = []
    items = examples(10)
    recording = RecordingRunner(runner(), total=len(items), every=4, report=messages.append)
    for item in reversed(items):
        recording.run(item)
    assert [t.question_id for t in recording.trajectories_for(items)] == [
        e.question_id for e in items
    ]
    assert messages == ["4/10 episodes", "8/10 episodes", "10/10 episodes"]


# ---------------------------------------------------------------------------
# The live retriever is the one the context names
# ---------------------------------------------------------------------------


def _health() -> tuple[HealthResponse, IndexMeta]:
    spec = EmbedderSpec(model_name="execute-test", dim=4, normalize=True)
    index = BruteForceIndex.build(
        l2_normalize(np.eye(4, dtype=np.float32)[:3]), ["a", "b", "c"], spec
    )
    return handle_health(index.meta, n_docs=3), index.meta


def test_the_health_report_names_the_retriever_as_the_index_does() -> None:
    health, meta = _health()
    assert health.retriever_fingerprint == meta.retriever_fingerprint


def test_a_service_serving_the_named_index_passes() -> None:
    health, meta = _health()
    check_serving(health, context(examples(2), meta.retriever_fingerprint))


def test_a_service_serving_another_index_is_refused() -> None:
    health, _ = _health()
    with pytest.raises(EvalError, match="was built for embedder-corpus"):
        check_serving(health, context(examples(2)))


def test_a_service_searching_at_another_depth_is_refused() -> None:
    """The same index searched shallower is a different retriever."""
    health, meta = _health()
    shallow = health.model_copy(update={"ef_search": 64})
    with pytest.raises(EvalError, match="efSearch=64, this config 1024"):
        check_serving(shallow, context(examples(2), meta.retriever_fingerprint), ef_search=1024)


def test_a_service_at_the_configured_depth_passes() -> None:
    health, meta = _health()
    deep = health.model_copy(update={"ef_search": 1024})
    check_serving(deep, context(examples(2), meta.retriever_fingerprint), ef_search=1024)


def test_a_service_cutting_passages_differently_is_refused() -> None:
    """The cap changes what the policy reads, so it is part of the retriever."""
    health, meta = _health()
    whole = health.model_copy(update={"ef_search": 1024})
    with pytest.raises(EvalError, match="cuts passages at None characters"):
        check_serving(
            whole,
            context(examples(2), meta.retriever_fingerprint),
            ef_search=1024,
            max_passage_chars=1500,
        )


def test_a_service_matching_the_config_has_no_mismatch() -> None:
    from verisearch.eval.execute import retrieval_mismatch

    health, _ = _health()
    deep = health.model_copy(update={"ef_search": 1024, "max_passage_chars": 1500})
    assert retrieval_mismatch(deep, ef_search=1024, max_passage_chars=1500) is None
    assert retrieval_mismatch(deep, ef_search=None, max_passage_chars=1500) is None
    assert "cuts passages at 1500" in str(
        retrieval_mismatch(deep, ef_search=1024, max_passage_chars=None)
    )
