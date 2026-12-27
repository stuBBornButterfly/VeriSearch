"""Training curves from the trainer's own logs, in place of the W&B links.

Section 11 of the report asks for W&B run links. The runs were logged offline and
could not be synced, so this file publishes the same per-step numbers a different
way: from what the trainer saved on disk. For the four GRPO runs that is the
`log_history` in each run's last `trainer_state.json` (one entry per step, 1,000
steps). For SFT it is the loss lines in its console log, which is all it kept.

Two steps, because the checkpoints are git-ignored and the CSVs are not:

    python spikes/training_curves.py export --checkpoints checkpoints \\
        --out results/tables/training
    python spikes/training_curves.py plot --data results/tables/training \\
        --figure results/figures/training_curves.png --table results/tables/training.md

`export` needs the training machine's checkpoints. `plot` needs only the CSVs
`export` wrote, which are committed, so anyone can redraw the figure. The figure
needs matplotlib (the `[plot]` extra); the table does not.

lambda=0's history is two runs joined: its last checkpoint was trained from
step 500 of the run that was cut at step 716 (failure case 10), so steps 1-500
come from the cut run and 501-1,000 from the resumed one. Steps 501-716 of the
cut run are not in it; that run's console log has them.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections.abc import Sequence
from pathlib import Path

RUNS = (
    "lambda_frontier-lam0",
    "lambda_frontier-lam0.02",
    "lambda_frontier-lam0.05",
    "lambda_frontier-lam0.1",
)

# CSV column -> key in TRL's log_history. Only what the figure and table use,
# plus loss, grad norm and step time, so the CSVs stay small enough to commit.
GRPO_COLUMNS = {
    "reward": "reward",
    "reward_std": "reward_std",
    "frac_reward_zero_std": "frac_reward_zero_std",
    "kl": "kl",
    "completion_mean_length": "completions/mean_length",
    "logp_diff_mean": "sampling/sampling_logp_difference/mean",
    "logp_diff_max": "sampling/sampling_logp_difference/max",
    "loss": "loss",
    "grad_norm": "grad_norm",
    "step_time": "step_time",
}

_SFT_STEP = re.compile(
    r"\{'loss': '([^']+)', 'grad_norm': '([^']+)', 'learning_rate': '([^']+)', "
    r"'epoch': '([^']+)'\}"
)

WINDOW = 50
# One hue, light to dark, because lambda is ordered: a darker line is a larger
# penalty. Steps 300/450/600/700 of the reference blue ramp. Neighbouring
# shades are close, so the one run that behaves differently, lambda=0.02, is
# also labelled on the line in the panels where it stands apart.
LAMBDA_COLOURS = ("#6aabf1", "#257de0", "#1757ac", "#0e3d7e")
TEXT = "#1f1f1f"
MUTED = "#6b6b6b"


def _lambda(run: str) -> str:
    return run.rsplit("lam", 1)[1]


def _last_checkpoint(run_dir: Path) -> Path:
    checkpoints = [p for p in run_dir.glob("checkpoint-*") if p.name.split("-")[1].isdigit()]
    if not checkpoints:
        raise SystemExit(f"no checkpoint-N directory under {run_dir}")
    return max(checkpoints, key=lambda p: int(p.name.split("-")[1]))


def export(checkpoints: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for run in RUNS:
        state_path = _last_checkpoint(checkpoints / run) / "trainer_state.json"
        history = json.loads(state_path.read_text(encoding="utf-8"))["log_history"]
        steps = [entry for entry in history if "reward" in entry]
        numbers = [entry["step"] for entry in steps]
        if numbers != list(range(1, len(numbers) + 1)):
            raise SystemExit(f"{state_path}: steps are not 1..N without gaps")
        with (out / f"{run}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["step", *GRPO_COLUMNS])
            for entry in steps:
                # Six significant figures: the logs carry float32 noise past that,
                # and full precision doubles the size of files that are committed.
                writer.writerow(
                    [entry["step"], *(f"{entry[key]:.6g}" for key in GRPO_COLUMNS.values())]
                )
        print(f"{run}: {len(steps)} steps from {state_path}")

    log = (checkpoints / "logs" / "sft.log").read_text(encoding="utf-8", errors="replace")
    # tqdm redraws its bar, so a step's dict can appear more than once; the
    # epoch is unique per step.
    seen: dict[str, tuple[str, str, str]] = {}
    for loss, grad_norm, learning_rate, epoch in _SFT_STEP.findall(log):
        seen.setdefault(epoch, (loss, grad_norm, learning_rate))
    with (out / "sft.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["step", "loss", "grad_norm", "learning_rate", "epoch"])
        for step, (epoch, row) in enumerate(seen.items(), start=1):
            writer.writerow([step, *row, epoch])
    print(f"sft: {len(seen)} steps from {checkpoints / 'logs' / 'sft.log'}")


def _read(path: Path) -> dict[str, list[float]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {column: [float(row[column]) for row in rows] for column in rows[0]}


def _rolling(values: Sequence[float], *, median: bool = False) -> list[float]:
    """Trailing window: the value at step s summarises steps s-49..s."""
    summary = statistics.median if median else statistics.fmean
    return [summary(values[i - WINDOW + 1 : i + 1]) for i in range(WINDOW - 1, len(values))]


def _span(values: Sequence[float], first: int, last: int) -> float:
    return statistics.fmean(values[first - 1 : last])


def table(data: Path) -> str:
    lines = [
        "# Training, per run",
        "",
        "Written by `spikes/training_curves.py plot` from the CSVs beside this file, which",
        "`export` took from each run's last `trainer_state.json`. One GRPO step is one",
        "question and its group of 8 episodes, so a single step is noisy: the table",
        "averages steps 1-100 against steps 901-1,000.",
        "",
        "The reward includes the search penalty, `-lambda * searches / 4`, so its level is",
        "not comparable across lambda. Zero-variance steps are steps whose 8 episodes all",
        "got the same reward, which leaves GRPO nothing to learn from (failure case 9).",
        "",
        "| lambda | reward, 1-100 | reward, 901-1,000 | completion tokens, 1-100 | "
        "completion tokens, 901-1,000 | zero-variance steps | KL median, 901-1,000 | "
        "KL max (step) | steps with KL > 1 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for run in RUNS:
        curves = _read(data / f"{run}.csv")
        kl = curves["kl"]
        worst = max(range(len(kl)), key=kl.__getitem__)
        zero = sum(1 for value in curves["frac_reward_zero_std"] if value >= 1.0)
        lines.append(
            f"| {_lambda(run)} "
            f"| {_span(curves['reward'], 1, 100):.3f} "
            f"| {_span(curves['reward'], 901, 1000):.3f} "
            f"| {_span(curves['completion_mean_length'], 1, 100):.1f} "
            f"| {_span(curves['completion_mean_length'], 901, 1000):.1f} "
            f"| {zero} "
            f"| {statistics.median(kl[900:1000]):.3f} "
            f"| {kl[worst]:,.1f} ({int(curves['step'][worst])}) "
            f"| {sum(1 for value in kl if value > 1)} |"
        )
    sft = _read(data / "sft.csv")
    lines += [
        "",
        "lambda=0: steps 1-500 are from the run cut at step 716, steps 501-1,000 from the",
        "run resumed at step 500 (failure case 10).",
        "",
        f"SFT: {len(sft['loss'])} steps, loss {sft['loss'][0]:.4f} at step 1, "
        f"{_span(sft['loss'], len(sft['loss']) - 9, len(sft['loss'])):.4f} averaged over "
        "the last 10.",
        "",
    ]
    return "\n".join(lines)


def plot(data: Path, figure_path: Path) -> None:  # pragma: no cover - needs matplotlib
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {run: _read(data / f"{run}.csv") for run in RUNS}
    # column, rolling median?, title, y scale, and where the lambda=0.02 label
    # goes (data coordinates, picked by eye for clear space) or None
    panels = (
        ("reward", False, "Reward (includes the search penalty)", None, None),
        (
            "completion_mean_length",
            False,
            "Completion length, tokens (failure case 11)",
            None,
            (300, 66),
        ),
        (
            "frac_reward_zero_std",
            False,
            "Share of zero-variance steps (failure case 9)",
            None,
            (700, 0.07),
        ),
        ("kl", True, "KL to the reference, rolling median (failure case 8)", "log", None),
        ("logp_diff_mean", False, "vLLM vs trainer log-prob gap, mean", None, (880, 0.0185)),
    )
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
        }
    )
    figure, grid = plt.subplots(2, 3, figsize=(13.0, 7.2), constrained_layout=True)
    axes = grid.flatten()
    for ax, (column, median, title, scale, label_at) in zip(axes, panels, strict=False):
        for (run, curves), colour in zip(runs.items(), LAMBDA_COLOURS, strict=True):
            steps = curves["step"][WINDOW - 1 :]
            values = _rolling(curves[column], median=median)
            ax.plot(steps, values, color=colour, linewidth=2, label=f"λ = {_lambda(run)}")
            if label_at and _lambda(run) == "0.02":
                ax.text(*label_at, f"λ = {_lambda(run)}", ha="center", fontsize=9, color=TEXT)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_xlabel("training step")
        if scale:
            ax.set_yscale(scale)
        ax.grid(color="#e6e6e6", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)

    sft = _read(data / "sft.csv")
    sft_ax = axes[5]
    sft_ax.plot(sft["step"], sft["loss"], color=LAMBDA_COLOURS[1], linewidth=2)
    sft_ax.set_title("SFT loss, per step (before GRPO)", loc="left", fontsize=9.5)
    sft_ax.set_xlabel("SFT step")
    sft_ax.grid(color="#e6e6e6", linewidth=0.8)
    sft_ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    figure.suptitle(
        f"GRPO training, four lambda runs: {WINDOW}-step trailing means "
        "(KL: trailing median), from the trainer's own logs",
        x=0.01,
        ha="left",
        fontsize=10.5,
    )
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=150)
    print(f"wrote {figure_path}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    export_parser = commands.add_parser("export", help="checkpoints -> CSVs")
    export_parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    export_parser.add_argument("--out", type=Path, default=Path("results/tables/training"))
    plot_parser = commands.add_parser("plot", help="CSVs -> figure and table")
    plot_parser.add_argument("--data", type=Path, default=Path("results/tables/training"))
    plot_parser.add_argument(
        "--figure", type=Path, default=Path("results/figures/training_curves.png")
    )
    plot_parser.add_argument("--table", type=Path, default=Path("results/tables/training.md"))
    args = parser.parse_args(argv)
    if args.command == "export":
        export(args.checkpoints, args.out)
    else:
        args.table.write_text(table(args.data), encoding="utf-8")
        print(f"wrote {args.table}")
        plot(args.data, args.figure)


if __name__ == "__main__":
    main()
