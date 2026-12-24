"""The C1 retrieval checks: every function that decides one of their numbers.

Owner: Ayesha.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from verisearch.data.datasets import Distribution, QAExample, Split
from verisearch.retrieval.checks import (
    BGE_QUERY_INSTRUCTION,
    CheckError,
    EfPoint,
    InstructionPoint,
    PrefixedQueries,
    RetrievalCheckReport,
    distinct_page_rate,
    gold_page_recall,
    sample_examples,
)
from verisearch.retrieval.embedder import EmbedderSpec
from verisearch.types import Passage

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


def example(i: int, titles: tuple[str, ...] = ("Ada Lovelace", "Analytical Engine")) -> QAExample:
    return QAExample(
        question_id=f"q{i}",
        question=f"Question {i}?",
        answers=("x",),
        dataset="hotpotqa",
        distribution=Distribution.IN_DISTRIBUTION,
        supporting_titles=titles,
        split=Split.DEV,
    )


def passages(*titles: str) -> list[Passage]:
    return [Passage(doc_id=f"d{i}", title=t, text="text") for i, t in enumerate(titles)]


# ---------------------------------------------------------------------------
# Which questions
# ---------------------------------------------------------------------------


def test_the_sample_is_seeded_sized_and_in_file_order() -> None:
    pool = [example(i) for i in range(50)]
    first = sample_examples(pool, 10, seed=7)
    assert first == sample_examples(pool, 10, seed=7)
    assert len(first) == 10
    ids = [int(e.question_id[1:]) for e in first]
    assert ids == sorted(ids)
    assert first != sample_examples(pool, 10, seed=8)


def test_questions_without_gold_pages_are_left_out_not_counted_as_misses() -> None:
    pool = [example(0), example(1, titles=()), example(2)]
    assert [e.question_id for e in sample_examples(pool, 2, seed=0)] == ["q0", "q2"]


@pytest.mark.parametrize(("n", "message"), [(0, "at least 1"), (4, "found 3")])
def test_an_impossible_sample_is_refused(n: int, message: str) -> None:
    with pytest.raises(CheckError, match=message):
        sample_examples([example(i) for i in range(3)], n, seed=0)


# ---------------------------------------------------------------------------
# Gold-page recall and distinct pages
# ---------------------------------------------------------------------------


def test_gold_page_recall_averages_the_fraction_of_each_questions_pages_found() -> None:
    results = [passages("Ada Lovelace", "Analytical Engine"), passages("Ada Lovelace", "Paris")]
    assert gold_page_recall(results, [example(0), example(1)]) == pytest.approx((1.0 + 0.5) / 2)


def test_a_page_spelled_with_underscores_is_the_same_page() -> None:
    """The rule one-passage-per-page uses to decide two results are one page."""
    assert gold_page_recall([passages("Ada_Lovelace")], [example(0, ("Ada Lovelace",))]) == 1.0


def test_recall_needs_one_result_list_per_question() -> None:
    with pytest.raises(CheckError, match="1 result lists for 2 questions"):
        gold_page_recall([passages("Ada Lovelace")], [example(0), example(1)])


def test_distinct_page_rate_counts_searches_returning_k_pages() -> None:
    results = [passages("A", "B", "C"), passages("A", "A_", "C"), passages("A", "B", "C")]
    # "A" and "A_" are one page, so the second search returned two.
    assert distinct_page_rate(results, 3) == pytest.approx(2 / 3)


def test_distinct_page_rate_of_no_searches_is_refused() -> None:
    with pytest.raises(CheckError, match="no searches"):
        distinct_page_rate([], 3)


# ---------------------------------------------------------------------------
# The instruction, measured without rebuilding
# ---------------------------------------------------------------------------


class Recorder:
    spec = EmbedderSpec(model_name="m", dim=2, normalize=True)

    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode_queries(self, queries: Sequence[str]) -> NDArray[np.float32]:
        self.seen.extend(queries)
        return np.zeros((len(queries), 2), dtype=np.float32)


def test_prefixed_queries_add_the_instruction_and_keep_the_index_spec() -> None:
    inner = Recorder()
    prefixed = PrefixedQueries(inner, BGE_QUERY_INSTRUCTION)
    prefixed.encode_queries(["who wrote it"])
    assert inner.seen == [f"{BGE_QUERY_INSTRUCTION}who wrote it"]
    assert prefixed.spec is inner.spec


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------


def test_the_table_marks_the_configured_ef_and_names_both_instructions() -> None:
    report = RetrievalCheckReport(
        retriever_fingerprint="emb-corpus",
        examples="dev.jsonl",
        n_queries=100,
        seed=42,
        k=3,
        one_per_page_depth=12,
        configured_ef_search=64,
        ef=(
            EfPoint(ef_search=16, depth=3, recall_vs_exact=0.9, ms_per_query=0.1),
            EfPoint(ef_search=64, depth=3, recall_vs_exact=0.99, ms_per_query=0.3),
        ),
        instruction=(
            InstructionPoint(query_instruction=None, gold_page_recall=0.6),
            InstructionPoint(query_instruction=BGE_QUERY_INSTRUCTION, gold_page_recall=0.62),
        ),
        distinct_page_rate=1.0,
    )
    table = report.table()
    assert "| 64 (configured) | 3 | 0.9900 | 0.30 |" in table
    assert "| 16 | 3 | 0.9000 | 0.10 |" in table
    assert "| none | 0.6000 |" in table
    assert f"`{BGE_QUERY_INSTRUCTION}`" in table
    assert "fetches depth 12 to return 3" in table
