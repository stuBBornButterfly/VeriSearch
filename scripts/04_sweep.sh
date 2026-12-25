#!/usr/bin/env bash
#
# The lambda sweep. PROJECT.md section 2: "Lambda sweep of at least 4 points,
# plotted as an accuracy vs retrieval-count frontier."
#
# Three phases, one per PHASE. Every point's run name and directory come from
# `cli sweep-points`, the function the frontier reads, so the phases cannot
# disagree about where a run lives. Train and eval skip points already done, so
# a phase interrupted overnight resumes where it stopped.
#
#   1. train  - one run per lambda, via scripts/02_train.sh, into
#               CHECKPOINTS/<run name>. Needs the GPU, Python 3.12 and the
#               retrieval service (cli serve-retrieval).
#   2. eval   - one eval-run per lambda, all against the SAME context.json,
#               into the manifest's output_dir. Needs `vllm serve` on :8001
#               with each point's adapter served under its run name:
#                 vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8001 --enable-lora \
#                   --max-loras 4 --lora-modules NAME=checkpoints/NAME/adapter ...
#   3. frontier - read every run's report, check the sweep is complete and that
#               its points were measured the same way, emit the table and the
#               figure.
#
# The manifest is the source of truth for which runs must exist. A sweep where
# one point crashed leaves three reports, and three points draw a curve that
# looks exactly like a complete one - so phase 3 refuses a partial sweep and
# names the missing lambda rather than plotting what it found.
#
# Exit 1 when the sweep measured no trade-off: searches per question have to
# fall as lambda rises, or there is no frontier and the retrieval penalty is not
# reaching the policy.
#
# The figure needs the [plot] extra:  uv pip install -e '.[plot]'
#
# Usage:
#   PHASE=train scripts/04_sweep.sh           # all four points, about 10 h each
#   PHASE=train scripts/04_sweep.sh --resume  # a point cut off mid-run continues
#   PHASE=eval EXAMPLES=data/processed/hotpotqa_test.jsonl \
#       CONTEXT=results/raw/hotpotqa_test/context.json scripts/04_sweep.sh
#   scripts/04_sweep.sh                       # phase 3, the default
#   PHASE=frontier scripts/04_sweep.sh --plan
#   MANIFEST=configs/sweep_lambda.yaml FIGURE=results/figures/frontier.png \
#       scripts/04_sweep.sh
#
# Owner: Ayesha.
set -euo pipefail

# Which interpreter runs the CLI: see _python.sh.
# shellcheck source=scripts/_python.sh
source "$(dirname "${BASH_SOURCE[0]}")/_python.sh"

MANIFEST="${MANIFEST:-configs/sweep_lambda.yaml}"
OUT="${OUT:-results/frontier.md}"
FIGURE="${FIGURE:-}"
PHASE="${PHASE:-frontier}"
CHECKPOINTS="${CHECKPOINTS:-checkpoints}"
# The training set decided 2026-12-24: 1,000 questions from each dataset, seeded.
QUESTIONS="${QUESTIONS:-data/processed/hotpotqa_train.jsonl data/processed/2wikimultihopqa_train.jsonl}"
PER_FILE="${PER_FILE:-1000}"

PLAN=()
ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--plan" ]]; then
    PLAN=(--plan)
  else
    ARGS+=("$arg")
  fi
done

if [[ "${PHASE}" == "train" || "${PHASE}" == "eval" ]]; then
  CONFIG_LIST=$("${PYTHON}" -m verisearch.cli sweep-points --manifest "${MANIFEST}" --configs)
  mapfile -t POINTS < <("${PYTHON}" -m verisearch.cli sweep-points --manifest "${MANIFEST}")
  if [[ ${#POINTS[@]} -eq 0 ]]; then
    echo "error: ${MANIFEST} lists no sweep points" >&2
    exit 2
  fi
  for point in "${POINTS[@]}"; do
    IFS=$'\t' read -r RUN LAMBDA_VALUE RUN_DIR <<< "${point}"
    if [[ "${PHASE}" == "train" ]]; then
      if [[ -d "${CHECKPOINTS}/${RUN}/adapter" ]]; then
        echo "skip  ${RUN}: ${CHECKPOINTS}/${RUN}/adapter exists"
        continue
      fi
      CONFIGS="${CONFIG_LIST}" LAMBDA="${LAMBDA_VALUE}" OUT="${CHECKPOINTS}/${RUN}" \
        QUESTIONS="${QUESTIONS}" PER_FILE="${PER_FILE}" \
        bash "$(dirname "${BASH_SOURCE[0]}")/02_train.sh" \
        ${PLAN[@]+"${PLAN[@]}"} ${ARGS[@]+"${ARGS[@]}"}
    else
      : "${EXAMPLES:?PHASE=eval needs EXAMPLES, the eval set}"
      : "${CONTEXT:?PHASE=eval needs CONTEXT, the context.json from eval-context}"
      if [[ -f "${RUN_DIR}/report.json" ]]; then
        echo "skip  ${RUN}: ${RUN_DIR}/report.json exists"
        continue
      fi
      # CONFIG_LIST is unquoted on purpose: one --config value per file.
      # shellcheck disable=SC2086
      "${PYTHON}" -m verisearch.cli ${PLAN[@]+"${PLAN[@]}"} eval-run --kind trained \
        --examples "${EXAMPLES}" --context "${CONTEXT}" \
        --run-name "${RUN}" --out-dir "${RUN_DIR}" \
        --checkpoint "${CHECKPOINTS}/${RUN}" --model "${RUN}" \
        --config ${CONFIG_LIST} ${ARGS[@]+"${ARGS[@]}"}
    fi
  done
  exit 0
fi

if [[ "${PHASE}" != "frontier" ]]; then
  echo "error: PHASE must be train, eval or frontier, got '${PHASE}'" >&2
  exit 2
fi

FIGURE_ARGS=()
if [[ -n "${FIGURE}" ]]; then
  FIGURE_ARGS=(--figure "${FIGURE}")
fi

"${PYTHON}" -m verisearch.cli "${PLAN[@]}" frontier \
  --manifest "${MANIFEST}" \
  --out "${OUT}" \
  ${FIGURE_ARGS[@]+"${FIGURE_ARGS[@]}"} \
  ${ARGS[@]+"${ARGS[@]}"}
