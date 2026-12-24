"""Run one system over an eval set, and write down everything the run produced.

`eval-run` is a thin command over this module: it checks its inputs, builds the
real policy, retriever and scorer, and calls `run_and_write`. Everything here
works on any `EpisodeRunner` and `FaithfulnessScorer`, so it is tested with
fakes.

A run directory holds four files:

- `results.jsonl` - one scored row per example (`harness.write_results`)
- `report.json` - section 9's table, every number with a 95% CI
- `trajectories.jsonl` - the episodes themselves, to read by eye. Section 15,
  rule 7: metrics hide behaviour.
- `run.json` - what produced them: the system, the served model, the
  checkpoint, the sampling, the retriever, the config.

Owner: Ayesha (`verisearch/eval/`).
"""

from __future__ import annotations

import sys
import threading
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from verisearch.eval.baselines import BaselineKind, EvalContext, EvalError
from verisearch.eval.harness import (
    REPORT_JSON,
    RESULTS_JSONL,
    EvalRun,
    evaluate,
    write_report,
    write_results,
)
from verisearch.eval.policy import Sampling

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from verisearch.data.datasets import QAExample
    from verisearch.eval.harness import EpisodeRunner
    from verisearch.retrieval.service import HealthResponse
    from verisearch.types import FaithfulnessScorer, Trajectory

TRAJECTORIES_JSONL = "trajectories.jsonl"
RUN_JSON = "run.json"

#: How often progress is reported, in finished episodes.
PROGRESS_EVERY = 500


class RunIdentity(BaseModel):
    """What produced a run's numbers. Two runs that differ here are not the same
    measurement, whatever their reports say."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_name: str = Field(min_length=1)
    kind: BaselineKind
    policy_model: str = Field(min_length=1)
    checkpoint: str | None = None
    trained_lambda: float | None = None
    sampling: Sampling
    retriever_fingerprint: str = Field(min_length=1)
    ef_search: int | None = None
    max_passage_chars: int | None = None
    config_fingerprint: str = Field(min_length=1)
    nli_model: str | None = None
    workers: int = Field(ge=1)
    started_at: str
    finished_at: str | None = None


def check_serving(
    health: HealthResponse,
    context: EvalContext,
    *,
    ef_search: int | None = None,
    max_passage_chars: int | None = None,
) -> None:
    """Refuse a service that is not serving the index the context names.

    The context's retriever fingerprint came from the index's own meta.json at
    `eval-context` time; this compares it with what the live service reports,
    embedder and corpus both. A mismatch is the "identical retriever" of
    section 8 failing, and nothing downstream would notice. `ef_search`, when
    the config sets one, must be the depth the service searches with: the same
    index searched shallower is a different retriever too. The passage cap is
    compared the same way, since it changes what the policy reads.
    """
    mismatch = retrieval_mismatch(health, ef_search=ef_search, max_passage_chars=max_passage_chars)
    if mismatch is not None:
        raise EvalError(f"{mismatch}. Restart serve-retrieval with this config.")
    if health.retriever_fingerprint != context.retriever_fingerprint:
        raise EvalError(
            f"the retrieval service is serving {health.retriever_fingerprint} "
            f"({health.embedder_model}, {health.n_vectors} vectors), but the eval context "
            f"was built for {context.retriever_fingerprint}. Serve that index, or rebuild "
            f"the context with eval-context."
        )


def retrieval_mismatch(
    health: HealthResponse, *, ef_search: int | None, max_passage_chars: int | None
) -> str | None:
    """Why the live retrieval service is not the one this config describes, or None.

    The two settings that change what the policy reads without changing the
    index's fingerprint: the search depth and the passage cap.
    """
    if health.max_passage_chars != max_passage_chars:
        return (
            f"the retrieval service cuts passages at {health.max_passage_chars} characters, "
            f"this config at {max_passage_chars}"
        )
    if ef_search is not None and health.ef_search != ef_search:
        return f"the retrieval service searches with efSearch={health.ef_search}, this config {ef_search}"
    return None


def now() -> str:
    """UTC, to the second: when a run started and finished."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def _to_stderr(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class RecordingRunner:
    """Keeps every trajectory, and reports progress, while another runner runs.

    Safe across the worker threads `evaluate` runs it on: the store and the
    count are guarded by one lock.
    """

    def __init__(
        self,
        inner: EpisodeRunner,
        *,
        total: int,
        every: int = PROGRESS_EVERY,
        report: Callable[[str], None] = _to_stderr,
    ) -> None:
        self._inner = inner
        self._total = total
        self._every = every
        self._report = report
        self._lock = threading.Lock()
        self._by_id: dict[str, Trajectory] = {}

    def run(self, example: QAExample) -> Trajectory:
        trajectory = self._inner.run(example)
        with self._lock:
            self._by_id[example.question_id] = trajectory
            done = len(self._by_id)
            if done % self._every == 0 or done == self._total:
                self._report(f"{done}/{self._total} episodes")
        return trajectory

    def trajectories_for(self, examples: Sequence[QAExample]) -> list[Trajectory]:
        """In the examples' order, whatever order they finished in."""
        return [self._by_id[example.question_id] for example in examples]


def run_and_write(
    runner: EpisodeRunner,
    examples: Sequence[QAExample],
    *,
    identity: RunIdentity,
    context: EvalContext,
    out_dir: Path,
    scorer: FaithfulnessScorer | None,
    resamples: int,
    seed: int,
) -> EvalRun:
    """Evaluate, then write the run directory. Refuses to overwrite a finished run.

    A finished run is one with a report. Overwriting it would silently replace
    numbers that a frontier or a comparison may already cite.
    """
    if (out_dir / REPORT_JSON).exists():
        raise EvalError(
            f"{out_dir} already holds a finished run ({REPORT_JSON}); write a new run "
            f"directory rather than replacing numbers something may already cite"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    recording = RecordingRunner(runner, total=len(examples))
    run = evaluate(
        recording,
        examples,
        run_name=identity.run_name,
        kind=identity.kind,
        context=context,
        scorer=scorer,
        resamples=resamples,
        seed=seed,
        workers=identity.workers,
    )
    report = run.report.model_copy(update={"trained_lambda": identity.trained_lambda})

    write_results(run.results, out_dir / RESULTS_JSONL)
    with (out_dir / TRAJECTORIES_JSONL).open("w", encoding="utf-8") as handle:
        for trajectory in recording.trajectories_for(examples):
            handle.write(trajectory.model_dump_json() + "\n")
    finished = identity.model_copy(update={"finished_at": now()})
    (out_dir / RUN_JSON).write_text(finished.model_dump_json(indent=2) + "\n", encoding="utf-8")
    # Last, so a report on disk always means the other three files are complete.
    write_report(report, out_dir / REPORT_JSON)
    return EvalRun(report=report, results=run.results)
