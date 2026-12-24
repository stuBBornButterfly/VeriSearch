"""Prompt protocol: the tag vocabulary, the prompt, and what the environment injects.

Owner: Dhrubo. PROJECT.md section 1 fixes the trajectory shape:

    <think> reasoning </think>
    <search> query </search>
    -> environment injects <info> passages </info>
    <think> reasoning </think>
    <answer> final answer </answer>

Formatting only. Parsing lives in `env/parser.py` and control flow in
`env/episode.py`, so that this module can be imported by a test that only wants
to know what a well-formed turn looks like.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from verisearch.config import PromptFormat
from verisearch.types import Passage

__all__ = [
    "ANSWER_FORMAT",
    "INSTRUCTIONS",
    "NO_RESULTS",
    "POLICY_TAGS",
    "STOP_SEQUENCES",
    "ProtocolError",
    "Tag",
    "check_stop_sequences",
    "format_prompt",
    "render_info",
    "render_injection",
    "render_prompt",
]


class Tag(StrEnum):
    """The four tags. `INFO` is the only one the environment writes."""

    THINK = "think"
    SEARCH = "search"
    INFO = "info"
    ANSWER = "answer"

    @property
    def open(self) -> str:
        return f"<{self.value}>"

    @property
    def close(self) -> str:
        return f"</{self.value}>"


#: Tags the policy is allowed to emit. A policy-written `<info>` is a parse
#: failure, not a turn: it would be the model fabricating its own evidence.
POLICY_TAGS: tuple[Tag, ...] = (Tag.THINK, Tag.SEARCH, Tag.ANSWER)

#: Generation stops here, and only here.
#:
#: `</answer>` is deliberately absent. TRL marks a completion truncated when its
#: last token is not EOS or pad (`trl/trainer/grpo_trainer.py:2325`), so stopping
#: on `</answer>` reports every *successfully finished* episode as clipped and
#: `mask_truncated_completions=True` would zero the loss on exactly the rollouts
#: that worked. Let the model's EOS end the answer instead; then
#: `completions/clipped_ratio` reads as "fraction that never answered", which is
#: a metric worth having. Measured in `spikes/NOTES.md`, fixed in `base.yaml` by
#: Ayesha's #20; `check_stop_sequences` keeps it fixed.
STOP_SEQUENCES: tuple[str, ...] = (Tag.SEARCH.close,)

#: What the environment injects when a search returned nothing. Said plainly on
#: purpose: the policy has to learn that evidence can be absent, and an empty
#: `<info></info>` block is easy to misread as "no search happened".
NO_RESULTS = "No passages matched that query."

#: How the answer is to look. Shared with the one-turn baselines
#: (`eval/runners.py`), so every system is asked for the same thing.
ANSWER_FORMAT = """\
The answer is only the fact asked for - a name, a date, a number or a short phrase -
not a sentence. For example: <answer>Paris</answer>"""

#: The opening prompt of every episode: prompted iterative RAG, SFT and GRPO.
#:
#: Chosen on 300 dev questions (150 HotpotQA, 150 2WikiMultihopQA, none from the
#: regression set), base model, greedy, 2026-12-25; test was never looked at.
#: The first version ("Keep the answer short - just the fact asked for", no
#: example) scored F1 0.100, EM 0.027: the model answered in sentences, 13.9
#: words on average. The answer-format lines and one worked episode took it to
#: F1 0.257, EM 0.213, 2.5 words. A line telling it to search one fact at a
#: time made it worse (0.202), so it is not here. `writeup/report.md` section 3
#: has every variant tried. The example is not a question from any split.
INSTRUCTIONS = (
    """\
Answer the question using evidence you retrieve.

Work in turns. In each turn you may reason inside <think></think>, then do exactly one of:

  <search>your query</search>   to retrieve passages, then stop and wait
  <answer>your answer</answer>  to finish

Retrieved passages come back to you inside <info></info>. Never write <info> yourself.
You may search at most {search_budget} times, and each search returns {top_k} passages.
Search only while the passages you have do not answer the question; answer as soon as they do.
"""
    + ANSWER_FORMAT
    + """

Example:

Question: In which country was the director of the film Amélie born?
<think>First I need the director of Amélie.</think>
<search>Amélie film director</search>
<info>
[1] Amélie: Amélie is a 2001 French romantic comedy film directed by Jean-Pierre Jeunet.
</info>
<think>The director is Jean-Pierre Jeunet. Now I need where he was born.</think>
<search>Jean-Pierre Jeunet born</search>
<info>
[1] Jean-Pierre Jeunet: Jean-Pierre Jeunet (born 3 September 1953) is a French film director, born in Roanne, France.
</info>
<answer>France</answer>

Now your question.

Question: {question}"""
)


class ProtocolError(Exception):
    """Raised when a configured protocol cannot work. Fail loud, PROJECT.md section 3."""


def render_prompt(question: str, *, search_budget: int, top_k: int) -> str:
    """The opening prompt for one episode.

    Takes the budget and `top_k` rather than reading a config, so the prompt the
    policy sees cannot disagree with the budget the episode loop enforces - they
    come from the same `EpisodeConfig`.
    """
    if not question.strip():
        msg = "question is empty; an episode needs something to answer"
        raise ProtocolError(msg)
    return INSTRUCTIONS.format(question=question.strip(), search_budget=search_budget, top_k=top_k)


#: ChatML's turn markers. Each is one special token in Qwen2.5's vocabulary.
CHATML_START = "<|im_start|>"
CHATML_END = "<|im_end|>"


def format_prompt(
    text: str, *, prompt_format: PromptFormat, system_prompt: str | None = None
) -> str:
    """`text` as the policy receives it.

    Raw passes it through. ChatML makes it one user turn and opens the
    assistant's - with Qwen2.5-Instruct's default system prompt, character for
    character what `tokenizer.apply_chat_template(..., add_generation_prompt=True)`
    builds (`tests/test_token_context_qwen.py` checks it against the real
    tokenizer). The episode then runs inside that one assistant turn: searches,
    the injected `<info>` blocks and the answer, which the model ends with
    `<|im_end|>`, its EOS.

    Text that already holds a turn marker is refused under ChatML: a served
    question carrying `<|im_end|>` could otherwise close the user turn early and
    write a turn of its own.
    """
    if prompt_format is PromptFormat.RAW:
        if system_prompt is not None:
            msg = "a system prompt needs a chat format; raw text has no system turn"
            raise ProtocolError(msg)
        return text
    for part in (text, system_prompt or ""):
        if CHATML_START in part or CHATML_END in part:
            msg = "the prompt holds a ChatML turn marker, which would break the turn structure"
            raise ProtocolError(msg)
    system = "" if system_prompt is None else f"{CHATML_START}system\n{system_prompt}{CHATML_END}\n"
    return f"{system}{CHATML_START}user\n{text}{CHATML_END}\n{CHATML_START}assistant\n"


def render_info(passages: Sequence[Passage]) -> str:
    """The `<info>` block the environment appends after a search.

    Deterministic, and in retrieval order: the policy should be able to learn
    that earlier passages are the better-scoring ones.
    """
    if not passages:
        body = NO_RESULTS
    else:
        body = "\n".join(f"[{i}] {p.title}: {p.text}" for i, p in enumerate(passages, start=1))
    return f"{Tag.INFO.open}\n{body}\n{Tag.INFO.close}"


def render_injection(passages: Sequence[Passage]) -> str:
    """Exactly what the environment appends to the context after a search.

    The `<info>` block plus the newline on each side of it. The separators are
    part of the injected text, not added around it later, so the `INFO` turn's
    text and its token ids describe the same characters - and the context the
    policy samples from is the context the trainer replays. Ayesha's finding A
    on #31: with the newlines added outside, turn 2 was sampled after
    `</search>\\n<info>` and replayed after `</search><info>`.
    """
    return f"\n{render_info(passages)}\n"


def check_stop_sequences(stop_sequences: Sequence[str]) -> None:
    """Reject a stop-sequence set that would corrupt the training signal.

    Two ways it can, both silent:

    - `</answer>` present: every finished episode is reported truncated (see
      `STOP_SEQUENCES`).
    - `</search>` missing: generation runs past the search tag, so the
      environment never gets to inject passages and the episode degenerates into
      the model writing its own `<info>`.
    """
    stops = tuple(stop_sequences)
    if Tag.SEARCH.close not in stops:
        msg = (
            f"stop sequences {stops} must include {Tag.SEARCH.close!r}, or generation runs "
            "past the search tag and the environment never injects passages"
        )
        raise ProtocolError(msg)
    if Tag.ANSWER.close in stops:
        msg = (
            f"stop sequences {stops} must not include {Tag.ANSWER.close!r}: a completion that "
            "ends on a stop string has a non-EOS final token, which TRL counts as truncated, "
            "so every finished episode would be reported clipped. Let EOS end the answer."
        )
        raise ProtocolError(msg)
