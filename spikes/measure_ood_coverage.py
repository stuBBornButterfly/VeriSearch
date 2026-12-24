"""How much of MuSiQue's evidence the HotpotQA + 2WikiMultihopQA corpus holds.

The OOD sets are scored against the in-distribution corpus, not their own
paragraphs, so part of what an OOD number measures is whether the evidence is
there to find at all. MuSiQue marks its supporting paragraphs; this counts how
many of them the corpus has, by page title and by paragraph text. Bamboogle
ships no evidence, so it can't be measured this way.

A paragraph counts as present when a corpus passage under the same title
(`normalize_title`) contains its first 120 characters, case and whitespace
folded. That's strict: the same fact in a differently worded revision of the
page counts as missing.

    python spikes/measure_ood_coverage.py data/processed/corpus.jsonl

Needs the `datasets` package and MuSiQue in the Hugging Face cache.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from datasets import load_dataset

from verisearch.eval.metrics import normalize_title

PREFIX = 120


def folded(text: str) -> str:
    return " ".join(text.split()).lower()


def main(corpus_path: Path) -> None:
    pages: dict[str, list[str]] = {}
    with corpus_path.open(encoding="utf-8") as handle:
        for line in handle:
            doc = json.loads(line)
            pages.setdefault(normalize_title(doc["title"]), []).append(folded(doc["text"]))
    print(f"corpus pages {len(pages)}")

    questions = every_title = some_title = every_text = 0
    paragraphs = with_title = with_text = 0
    for row in load_dataset("dgslibisey/MuSiQue", split="validation"):
        support = [p for p in row["paragraphs"] if p["is_supporting"]]
        titled = [normalize_title(p["title"]) in pages for p in support]
        texted = [
            any(
                folded(p["paragraph_text"])[:PREFIX] in text
                for text in pages.get(normalize_title(p["title"]), [])
            )
            for p in support
        ]
        questions += 1
        paragraphs += len(support)
        with_title += sum(titled)
        with_text += sum(texted)
        every_title += all(titled)
        some_title += any(titled)
        every_text += all(texted)

    print(f"musique questions {questions}, supporting paragraphs {paragraphs}")
    print(f"paragraphs whose page is in the corpus     {with_title / paragraphs:.3f}")
    print(f"paragraphs whose text is in the corpus     {with_text / paragraphs:.3f}")
    print(
        f"questions with every supporting page       {every_title / questions:.3f} ({every_title})"
    )
    print(
        f"questions with at least one supporting page {some_title / questions:.3f} ({some_title})"
    )
    print(f"questions with every supporting paragraph  {every_text / questions:.3f} ({every_text})")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
