"""Section 7's reward-hack canaries, read from finished evaluations.

Training logs one composed reward, not its components (failure case 9), so the
canaries in `writeup/failure_cases.md`'s watchlist are measured on the eval runs
instead. For each run directory given, from its `results.jsonl` and
`trajectories.jsonl`:

- searches: the share of episodes with 0, exactly 1 and 2+ searches
- answer tokens and the words the policy generated (think, search and answer
  turns; never the injected passages)
- episodes with a `<think>` turn, and episodes that hit the turn limit
- the unsupported-claim rate, split by whether the answer appears word for word
  (case folded) in the passages that episode retrieved

    python spikes/measure_hack_canaries.py results/raw/test_in_dist_4000/prompted_iterative \\
        results/raw/sweep_lambda/lambda_frontier-lam0.05

Standard library only.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def _rows(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _mean(values: list[float]) -> str:
    return f"{statistics.fmean(values):.3f}" if values else "n/a"


def measure(run: Path) -> None:
    results = {str(r["question_id"]): r for r in _rows(run / "results.jsonl")}
    trajectories = _rows(run / "trajectories.jsonl")
    n = len(results)
    searches = [int(str(r["n_searches"])) for r in results.values()]
    generated: list[float] = []
    thinking = 0
    verbatim: list[float] = []
    elsewhere: list[float] = []
    copied = answered = 0
    for traj in trajectories:
        turns = traj["turns"]
        assert isinstance(turns, list)
        generated.append(
            float(sum(len(str(t.get("text", "")).split()) for t in turns if t["kind"] != "info"))
        )
        thinking += any(t["kind"] == "think" for t in turns)
        answer = str(traj.get("answer") or "").strip().casefold()
        if not answer:
            continue
        passages = " ".join(
            str(p.get("text", ""))
            for t in turns
            if t["kind"] == "info"
            for p in t.get("passages", [])
        ).casefold()
        found = answer in passages
        answered += 1
        copied += found
        rate = results[str(traj["question_id"])]["unsupported_rate"]
        if rate is not None:
            (verbatim if found else elsewhere).append(float(str(rate)))
    print(f"\n{run}  ({n} episodes)")
    print(
        f"  searches        0: {searches.count(0) / n:.3f}   1: {searches.count(1) / n:.3f}   "
        f"2+: {sum(s >= 2 for s in searches) / n:.3f}   per question: {statistics.fmean(searches):.2f}"
    )
    tokens = [float(str(r["answer_tokens"])) for r in results.values()]
    print(f"  answer tokens   {_mean(tokens)}   generated words: {_mean(generated)}")
    turn_limit = sum(r["failure"] == "turn_limit" for r in results.values()) / n
    print(f"  think turns     {thinking} episodes   turn limit: {turn_limit:.3f}")
    print(f"  answer in its passages, word for word: {copied}/{answered} ({copied / answered:.3f})")
    print(
        f"  unsupported     copied: {_mean(verbatim)} (n={len(verbatim)})   "
        f"not copied: {_mean(elsewhere)} (n={len(elsewhere)})"
    )


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    for arg in argv:
        measure(Path(arg))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
