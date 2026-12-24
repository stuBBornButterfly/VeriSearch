"""Checks on a built index, before any result depends on it. C1 on the checklist.

Four questions, each answered by measurement on the real index rather than by
the defaults in `index.py`:

1. **How approximate is HNSW?** Recall of the HNSW top-k against exact search
   on the same vectors, and the time per query, at several `efSearch` values.
   `efSearch` buys recall with time; the right value is a property of the
   corpus.
2. **What does one-passage-per-page cost?** `LocalRetriever` asks the index for
   k times the most versions any page has, so k results are k pages. The same
   numbers at that depth say what the guarantee costs.
3. **Does the BGE query instruction help?** It is off by default because it
   was never measured. Gold-page recall with and without it says whether to
   turn it on.
4. **Are three results three pages?** The fraction of searches that return k
   distinct pages, which `LocalRetriever` promises by construction.

`cli retrieval-check` runs them and writes a `RetrievalCheckReport`. Everything
here that decides a number is a pure function and is tested; the loading and
the timing are in the CLI.

Owner: Ayesha (`verisearch/retrieval/`).
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from verisearch.retrieval.client import page_key

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    from numpy.typing import NDArray

    from verisearch.data.datasets import QAExample
    from verisearch.retrieval.client import QueryEmbedder
    from verisearch.retrieval.embedder import EmbedderSpec
    from verisearch.types import Passage

# What BAAI publish as the bge-small-en-v1.5 query instruction for retrieval.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class CheckError(Exception):
    """Raised when a check cannot be run as asked. Section 3: fail loud."""


class EfPoint(BaseModel):
    """HNSW at one `efSearch` and one depth: recall against exact, and speed."""

    model_config = _FROZEN

    ef_search: int = Field(ge=1)
    depth: int = Field(ge=1)
    recall_vs_exact: float = Field(ge=0.0, le=1.0)
    ms_per_query: float = Field(ge=0.0)


class InstructionPoint(BaseModel):
    """Gold-page recall@k with one query instruction, or none."""

    model_config = _FROZEN

    query_instruction: str | None
    gold_page_recall: float = Field(ge=0.0, le=1.0)


class RetrievalCheckReport(BaseModel):
    """Every C1 number, with what it was measured on."""

    model_config = _FROZEN

    retriever_fingerprint: str = Field(min_length=1)
    examples: str = Field(min_length=1)
    n_queries: int = Field(ge=1)
    seed: int
    k: int = Field(ge=1)
    one_per_page_depth: int = Field(ge=1)
    configured_ef_search: int = Field(ge=1)
    ef: tuple[EfPoint, ...] = Field(min_length=1)
    instruction: tuple[InstructionPoint, ...] = Field(min_length=1)
    distinct_page_rate: float = Field(ge=0.0, le=1.0)

    def table(self) -> str:
        """Markdown, for `results/tables/` and the report."""
        lines = [
            f"Retrieval checks on {self.retriever_fingerprint}: {self.n_queries} questions "
            f"from {self.examples} (seed {self.seed}), k={self.k}.",
            "",
            "| efSearch | depth | recall vs exact | ms / query |",
            "|---:|---:|---:|---:|",
        ]
        for point in self.ef:
            mark = " (configured)" if point.ef_search == self.configured_ef_search else ""
            lines.append(
                f"| {point.ef_search}{mark} | {point.depth} | {point.recall_vs_exact:.4f} "
                f"| {point.ms_per_query:.2f} |"
            )
        lines += ["", "| query instruction | gold-page recall@k |", "|---|---:|"]
        for item in self.instruction:
            name = "none" if item.query_instruction is None else f"`{item.query_instruction}`"
            lines.append(f"| {name} | {item.gold_page_recall:.4f} |")
        lines += [
            "",
            f"Searches returning {self.k} distinct pages: {self.distinct_page_rate:.4f}. "
            f"One-passage-per-page fetches depth {self.one_per_page_depth} to return {self.k}.",
        ]
        return "\n".join(lines)


def sample_examples(examples: Sequence[QAExample], n: int, seed: int) -> list[QAExample]:
    """A seeded sample, in file order, of examples that name their gold pages.

    Gold-page recall is undefined for an example with no supporting titles, so
    those are left out rather than counted as misses.
    """
    if n < 1:
        raise CheckError(f"n must be at least 1, got {n}")
    usable = [example for example in examples if example.supporting_titles]
    if len(usable) < n:
        raise CheckError(f"asked for {n} questions with gold pages, found {len(usable)}; lower --n")
    chosen = set(random.Random(seed).sample(range(len(usable)), n))
    return [example for index, example in enumerate(usable) if index in chosen]


def gold_page_recall(results: Sequence[Sequence[Passage]], examples: Sequence[QAExample]) -> float:
    """Mean fraction of each question's gold pages found in its results.

    Pages are compared by `page_key`, the rule one-passage-per-page uses, so a
    result naming the page with different spacing still counts as found.
    """
    if len(results) != len(examples) or not examples:
        raise CheckError(f"{len(results)} result lists for {len(examples)} questions")
    total = 0.0
    for passages, example in zip(results, examples, strict=True):
        found = {page_key(passage.title) for passage in passages}
        gold = {page_key(title) for title in example.supporting_titles}
        total += len(found & gold) / len(gold)
    return total / len(examples)


def distinct_page_rate(results: Sequence[Sequence[Passage]], k: int) -> float:
    """Fraction of searches whose results are k different pages."""
    if not results:
        raise CheckError("no searches to check")
    full = sum(1 for passages in results if len({page_key(p.title) for p in passages}) == k)
    return full / len(results)


class PrefixedQueries:
    """A query embedder that adds an instruction to every query. Measurement only.

    The instruction changes how queries are embedded, never passages, so its
    effect can be measured on an index built without it. `spec` is the inner
    embedder's, which is what lets `LocalRetriever` accept it; that is exactly
    why this class must never be used outside a check like this one.
    """

    def __init__(self, inner: QueryEmbedder, instruction: str) -> None:
        self._inner = inner
        self._instruction = instruction

    @property
    def spec(self) -> EmbedderSpec:
        return self._inner.spec

    def encode_queries(self, queries: Sequence[str]) -> NDArray[np.float32]:
        return self._inner.encode_queries([f"{self._instruction}{q}" for q in queries])
