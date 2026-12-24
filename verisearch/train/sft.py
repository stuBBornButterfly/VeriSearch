"""Baseline 4: supervised fine-tuning on baseline 3's successful trajectories.

PROJECT.md section 8: SFT-only "separates RL helped from training helped". It
is the same base model with the same LoRA, trained on the trajectories that
prompted iterative RAG (baseline 3) answered exactly right, on the same
training questions GRPO trains on, and evaluated by the same harness
(`eval-run --kind sft_only`).

**What is trained.** Each example is the episode prompt followed by what the
policy wrote and what the environment injected, in order. Only the policy's
tokens carry loss: the prompt and every `<info>` block are masked, the same
rule `train/masking.py` enforces for GRPO, and for the same reason - a model
trained to predict its retrieval results learns nothing useful.

**How a trajectory becomes text.** Turns are stored without their tags, so the
completion is rendered back in the protocol's own form: `<think>`, `<search>`
and `<answer>` around each generated turn, one generation's turns joined by a
newline, and each `INFO` turn's text exactly as it was injected.

Owner: Ayesha (decision B5, 2026-12-24).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from verisearch.config import Config, load_config
from verisearch.env.protocol import render_prompt
from verisearch.eval.baselines import EvalError
from verisearch.eval.execute import TRAJECTORIES_JSONL
from verisearch.eval.harness import RESULTS_JSONL, read_results
from verisearch.types import Termination, Trajectory, TurnKind

if TYPE_CHECKING:
    from collections.abc import Sequence

    from verisearch.env.episode import Tokenizer
    from verisearch.eval.harness import ExampleResult

#: Label for a token that carries no loss: the prompt and injected blocks.
IGNORED = -100

_TAGS = {TurnKind.THINK: "think", TurnKind.SEARCH: "search", TurnKind.ANSWER: "answer"}


class SftError(Exception):
    """Raised when SFT cannot proceed as asked. Section 3: fail loud."""


class SftExample(BaseModel):
    """One training sequence: token ids and their labels, IGNORED where masked."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question_id: str
    input_ids: tuple[int, ...] = Field(min_length=1)
    labels: tuple[int, ...] = Field(min_length=1)

    @property
    def trained_tokens(self) -> int:
        return sum(1 for label in self.labels if label != IGNORED)


def successful(
    results: Sequence[ExampleResult], trajectories: Sequence[Trajectory]
) -> list[Trajectory]:
    """The trajectories baseline 3 answered exactly right, in run order.

    Exact match, not F1 above a threshold: an SFT target should be an answer
    the grader would call right, not one that is partly right.
    """
    right = {result.question_id for result in results if result.exact_match == 1.0}
    return [
        trajectory
        for trajectory in trajectories
        if trajectory.question_id in right and trajectory.termination is Termination.ANSWERED
    ]


def segments(trajectory: Trajectory) -> list[tuple[str, bool]]:
    """What followed the prompt, as (text, carries loss) in order.

    Consecutive generated turns are one generation, joined by a newline. Each
    INFO turn is its own segment and never carries loss.
    """
    out: list[tuple[str, bool]] = []
    generated: list[str] = []
    for turn in trajectory.turns:
        if turn.kind is TurnKind.INFO:
            if generated:
                out.append(("\n".join(generated), True))
                generated = []
            out.append((turn.text, False))
            continue
        tag = _TAGS.get(turn.kind)
        generated.append(f"<{tag}>{turn.text}</{tag}>" if tag is not None else turn.text)
    if generated:
        out.append(("\n".join(generated), True))
    return out


def build_example(
    trajectory: Trajectory,
    prompt: str,
    tokenizer: Tokenizer,
    *,
    eos_id: int,
    max_length: int,
) -> SftExample | None:
    """Token ids and labels for one trajectory, or None if it is too long.

    Each segment is encoded on its own and spliced, the way the token-path
    episode builds its context, and EOS ends the answer so the model learns to
    stop there. Too long means skipped, never cut.
    """
    ids = list(tokenizer.encode(prompt))
    labels = [IGNORED] * len(ids)
    for text, trained in segments(trajectory):
        piece = tokenizer.encode(text)
        ids.extend(piece)
        labels.extend(piece if trained else [IGNORED] * len(piece))
    ids.append(eos_id)
    labels.append(eos_id)
    if len(ids) > max_length:
        return None
    return SftExample(
        question_id=trajectory.question_id, input_ids=tuple(ids), labels=tuple(labels)
    )


def read_trajectories(path: Path) -> list[Trajectory]:
    """A run directory's trajectories, in run order."""
    if not path.is_file():
        raise SftError(f"no trajectories at {path}")
    return [
        Trajectory.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_dataset(
    run_dir: Path, config: Config, tokenizer: Tokenizer, *, eos_id: int
) -> tuple[list[SftExample], int]:
    """Every successful baseline-3 trajectory in `run_dir`, as examples.

    Returns the examples and how many successes were skipped as too long. The
    prompt is the episode prompt at this config's budget and `top_k`, so SFT
    trains on exactly what baseline 3 was shown.
    """
    results = read_results(run_dir / RESULTS_JSONL)
    wins = successful(results, read_trajectories(run_dir / TRAJECTORIES_JSONL))
    if not wins:
        raise SftError(f"{run_dir} has no exactly-right answered trajectories to train on")
    examples: list[SftExample] = []
    skipped = 0
    for trajectory in wins:
        prompt = render_prompt(
            trajectory.question,
            search_budget=config.env.search_budget,
            top_k=config.retrieval.top_k,
        )
        example = build_example(
            trajectory, prompt, tokenizer, eos_id=eos_id, max_length=config.sft.max_length
        )
        if example is None:
            skipped += 1
        else:
            examples.append(example)
    return examples, skipped


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m verisearch.train.sft --run RUN_DIR --out OUT`."""
    parser = argparse.ArgumentParser(description="Baseline 4: SFT on baseline 3's successes.")
    parser.add_argument("--run", required=True, help="baseline 3's eval-run directory")
    parser.add_argument("--out", required=True, help="where the adapter and config go")
    parser.add_argument("--config", action="append", default=[], help="YAML config, layered")
    parser.add_argument("--plan", action="store_true", help="print the plan and change nothing")
    args = parser.parse_args(argv)

    config = load_config(*args.config)
    run_dir = Path(args.run)
    try:
        results = read_results(run_dir / RESULTS_JSONL)
        wins = successful(results, read_trajectories(run_dir / TRAJECTORIES_JSONL))
    except (EvalError, OSError, SftError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    print(f"source       {run_dir} ({len(results)} questions, {len(wins)} exactly right)")
    print(f"policy       {config.model.policy_repo}, LoRA r={config.lora.r}")
    print(f"epochs       {config.sft.epochs}, lr {config.sft.learning_rate:g}")
    print(f"loss         {'fused (liger)' if config.train.liger_loss else 'standard'}")
    print(f"output       {args.out}")
    if args.plan:
        print("--plan given, stopping before training")
        return 0
    return _train(config, run_dir, Path(args.out))


def _train(config: Config, run_dir: Path, out: Path) -> int:  # pragma: no cover - needs a GPU
    """Fine-tune with LoRA and save the adapter beside the resolved config."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    from verisearch.train.grpo import ADAPTER_DIRNAME, write_resolved_config

    write_resolved_config(config, out)
    hf_tokenizer = AutoTokenizer.from_pretrained(config.model.policy_repo)
    examples, skipped = build_dataset(
        run_dir, config, hf_tokenizer, eos_id=int(hf_tokenizer.eos_token_id)
    )
    print(f"examples     {len(examples)} ({skipped} skipped as longer than max_length)")
    tokens = sum(example.trained_tokens for example in examples)
    print(f"trained on   {tokens} policy tokens")

    model = AutoModelForCausalLM.from_pretrained(
        config.model.policy_repo, dtype=getattr(torch, config.model.dtype)
    )
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=config.lora.r,
            lora_alpha=config.lora.alpha,
            lora_dropout=config.lora.dropout,
            target_modules=list(config.lora.target_modules),
            task_type="CAUSAL_LM",
        ),
    )

    rows = [{"input_ids": list(e.input_ids), "labels": list(e.labels)} for e in examples]

    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        # One sequence per pass (examples_per_step comes from accumulation), so
        # nothing is padded.
        (row,) = batch
        return {
            "input_ids": torch.tensor([row["input_ids"]]),
            "labels": torch.tensor([row["labels"]]),
            "attention_mask": torch.ones(1, len(row["input_ids"]), dtype=torch.long),
        }

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out),
            num_train_epochs=config.sft.epochs,
            learning_rate=config.sft.learning_rate,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=config.sft.examples_per_step,
            bf16=config.model.dtype == "bfloat16",
            logging_steps=1,
            save_strategy="no",
            report_to="wandb" if config.logging.wandb_project else "none",
            run_name="sft-baseline-3",
            seed=config.seed,
            remove_unused_columns=False,
            # The same memory fix as GRPO on 12 GB (`train.liger_loss`): Liger's
            # fused cross-entropy never holds full-vocabulary logits for a
            # 6,000-token example, which the standard loss does.
            use_liger_kernel=config.train.liger_loss,
        ),
        train_dataset=rows,
        data_collator=collate,
    )
    trainer.train()
    model.save_pretrained(str(out / ADAPTER_DIRNAME))
    summary = {"examples": len(examples), "skipped_too_long": skipped, "trained_tokens": tokens}
    (out / "sft_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote        {out / ADAPTER_DIRNAME}")
    return 0


if __name__ == "__main__":  # pragma: no cover - `python -m` entry, which main() is
    raise SystemExit(main())
