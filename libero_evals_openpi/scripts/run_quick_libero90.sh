#!/usr/bin/env bash
# Quick LIBERO-90 check on tasks 13, 31, 35, 52.
# Separate from the broader paper sweeps in EXPERIMENTS.md.
#
# Usage:
#   bash libero_evals_openpi/scripts/run_quick_libero90.sh base
#   bash libero_evals_openpi/scripts/run_quick_libero90.sh gemini
#   bash libero_evals_openpi/scripts/run_quick_libero90.sh cosmos   # example local harness
#
# Optional:
#   DEBUG=1          # 3 trials per task
#   NUM_TRIALS=N     # override trials per task (default 50)
#   FRS_HARNESS=...  # gemini_paper | cosmos_reason2_8b | or a factory name
set -euo pipefail

MODE="${1:-}"
if [[ "${MODE}" != "base" && "${MODE}" != "gemini" && "${MODE}" != "cosmos" ]]; then
  echo "Usage: $0 <base|gemini|cosmos>" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=eval_env.sh
source "${REPO_ROOT}/libero_evals_openpi/scripts/eval_env.sh"
cd "${REPO_ROOT}"

EXTRA=()
if [[ "${DEBUG:-0}" == "1" ]]; then
  EXTRA+=(--override debug=true)
  EXTRA+=(--override num_trials_per_task=3)
  echo "DEBUG=1: 3 trials per task"
elif [[ -n "${NUM_TRIALS:-}" ]]; then
  EXTRA+=(--override "num_trials_per_task=${NUM_TRIALS}")
  echo "NUM_TRIALS=${NUM_TRIALS}"
fi

echo "Quick LIBERO-90 tasks: 13, 31, 35, 52  mode=${MODE}"

if [[ "${MODE}" == "base" ]]; then
  "${EVAL_PYTHON}" -u libero_evals_openpi/launcher/run_eval.py \
    --conf libero_evals_openpi/conf/base/quick_libero90_4.yaml \
    ${EXTRA[@]+"${EXTRA[@]}"}
  exit 0
fi

if [[ "${MODE}" == "gemini" ]]; then
  if [[ -z "${GEMINI_API_KEY:-}" ]]; then
    echo "GEMINI_API_KEY must be set for Gemini ER 2 steering." >&2
    exit 1
  fi
  export FRS_HARNESS="${FRS_HARNESS:-gemini_paper}"
  "${EVAL_PYTHON}" -u libero_evals_openpi/launcher/run_eval.py \
    --conf libero_evals_openpi/conf/vlm/quick_libero90_4.yaml \
    ${EXTRA[@]+"${EXTRA[@]}"}
  exit 0
fi

# Example local harness. Serve vLLM first:
#   bash libero_evals_openpi/scripts/serve_vlm_vllm.sh cosmos_reason2_8b
export FRS_HARNESS="${FRS_HARNESS:-cosmos_reason2_8b}"
echo "Using FRS_HARNESS=${FRS_HARNESS}; expecting vLLM at http://127.0.0.1:8000/v1"
"${EVAL_PYTHON}" -u libero_evals_openpi/launcher/run_eval.py \
  --conf libero_evals_openpi/conf/vlm/quick_libero90_4_cosmos.yaml \
  ${EXTRA[@]+"${EXTRA[@]}"}
