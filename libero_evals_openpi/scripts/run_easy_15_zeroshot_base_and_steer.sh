#!/usr/bin/env bash
# One-off: zero-shot base Ï€â‚€.â‚… or VLM+FRS steering on paper easy 15 LIBERO-90 tasks.
#
# Tasks: 13, 31, 35, 41, 43, 44, 49, 52, 69, 73, 74, 75, 78, 79, 81
#
# Usage:
#   bash .../run_easy_15_zeroshot_base_and_steer.sh base
#   VLM_BACKEND=cosmos3 bash .../run_easy_15_zeroshot_base_and_steer.sh steer
#
# Parallel task sharding (3â€“5 workers on one policy GPU is typical):
#   PARALLEL_PROCESSES=4 bash .../run_easy_15_zeroshot_base_and_steer.sh base
#   PARALLEL_PROCESSES=4 VLM_BACKEND=cosmos3 bash .../run_easy_15_zeroshot_base_and_steer.sh steer
#
# === 2-GPU layout (steer with Cosmos3 / Cosmos-Reason2 / Qwen) ===
#   GPU 1 â€” vLLM server (default in serve_vlm_vllm.sh)
#   GPU 0 â€” Ï€â‚€.â‚… policy + MuJoCo workers (this script)
#
# Terminal A (Cosmos3-Nano Reasoner):
#   export OPENPI_ROOT=/path/to/flow-reversal-steering
#   bash libero_evals_openpi/scripts/serve_vlm_vllm.sh cosmos3
#
# Terminal B:
#   export OPENPI_ROOT=/path/to/flow-reversal-steering
#   export CUDA_VISIBLE_DEVICES=0
#   PARALLEL_PROCESSES=4 VLM_BACKEND=cosmos3 \
#     bash libero_evals_openpi/scripts/run_easy_15_zeroshot_base_and_steer.sh steer
#
# Optional env:
#   DEBUG=1                 # 3 trials per task instead of 20
#   NUM_TRIALS=N            # override trials per task (default from conf: 20)
#   PARALLEL_PROCESSES=N    # shard tasks across N processes (default: 1)
#   XLA_PYTHON_CLIENT_MEM_FRACTION  # auto ~0.85/N when PARALLEL>1 unless already set
#   VLM_BACKEND=gemini|cosmos3|cosmos|qwen   # for steer only; default: gemini
set -euo pipefail

MODE="${1:-}"
if [[ "${MODE}" != "base" && "${MODE}" != "steer" ]]; then
  echo "Usage: $0 <base|steer>" >&2
  echo "  base   â€” Ï€â‚€.â‚… zero-shot, no VLM" >&2
  echo "  steer  â€” Ï€â‚€.â‚… + VLM/FRS (set VLM_BACKEND=cosmos3|cosmos|qwen|gemini)" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export OPENPI_ROOT="${OPENPI_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"

PARALLEL_PROCESSES="${PARALLEL_PROCESSES:-1}"
if ! [[ "${PARALLEL_PROCESSES}" =~ ^[1-9][0-9]*$ ]]; then
  echo "PARALLEL_PROCESSES must be a positive integer, got '${PARALLEL_PROCESSES}'" >&2
  exit 1
fi

export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/libero_evals_openpi/src:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
# Policy GPU only â€” keep Cosmos on a different physical GPU via VLLM_GPU=1.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES}"
export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES}"

# Pack N policy workers on one GPU: shrink JAX fraction unless the user set it.
if [[ -z "${XLA_PYTHON_CLIENT_MEM_FRACTION+x}" ]]; then
  if [[ "${PARALLEL_PROCESSES}" -gt 1 ]]; then
    # ~0.85/N, capped at 0.55 (bash only â€” IRIS nodes often lack bare `python`)
    export XLA_PYTHON_CLIENT_MEM_FRACTION="$(
      awk -v n="${PARALLEL_PROCESSES}" 'BEGIN { v = 0.85 / n; if (v > 0.55) v = 0.55; printf "%.2f", v }'
    )"
    echo "Auto XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION} for PARALLEL_PROCESSES=${PARALLEL_PROCESSES}"
  else
    export XLA_PYTHON_CLIENT_MEM_FRACTION=0.55
  fi
else
  export XLA_PYTHON_CLIENT_MEM_FRACTION
  echo "Using XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION}"
fi

EXTRA=()
if [[ "${DEBUG:-0}" == "1" ]]; then
  EXTRA+=(--override debug=true)
  EXTRA+=(--override num_trials_per_task=3)
  echo "DEBUG=1: 3 trials per task"
elif [[ -n "${NUM_TRIALS:-}" ]]; then
  if ! [[ "${NUM_TRIALS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "NUM_TRIALS must be a positive integer, got '${NUM_TRIALS}'" >&2
    exit 1
  fi
  EXTRA+=(--override "num_trials_per_task=${NUM_TRIALS}")
  echo "NUM_TRIALS=${NUM_TRIALS}"
fi
if [[ "${PARALLEL_PROCESSES}" -gt 1 ]]; then
  EXTRA+=(--override "parallel_processes=${PARALLEL_PROCESSES}")
fi

echo "=== Easy 15 zero-shot mode=${MODE} policy_gpu=${CUDA_VISIBLE_DEVICES} parallel=${PARALLEL_PROCESSES} ==="
echo "Tasks: 13, 31, 35, 41, 43, 44, 49, 52, 69, 73, 74, 75, 78, 79, 81"

if [[ "${MODE}" == "base" ]]; then
  echo ""
  echo "=== Base Ï€â‚€.â‚… (no steering) ==="
  uv run python -u libero_evals_openpi/launcher/run_eval.py \
    --conf libero_evals_openpi/conf/base/easy_15_zero_shot.yaml \
    ${EXTRA[@]+"${EXTRA[@]}"}
  echo ""
  echo "Done. Rollouts under outputs/rollouts/  logs under outputs/logs/"
  exit 0
fi

# MODE=steer
VLM_BACKEND="${VLM_BACKEND:-gemini}"
EXTRA_STEER=()
case "${VLM_BACKEND}" in
  gemini|gemini_er2)
    STEER_CONF=libero_evals_openpi/conf/vlm/easy_15_zero_shot.yaml
    STEER_LABEL="Gemini ER 2"
    ;;
  cosmos3|cosmos3_nano|cosmos3_nano_reasoner)
    STEER_CONF=libero_evals_openpi/conf/vlm/easy_15_zero_shot_cosmos3.yaml
    STEER_LABEL="Cosmos3-Nano Reasoner (vLLM @ :8000)"
    ;;
  cosmos|cosmos_reason2_8b)
    STEER_CONF=libero_evals_openpi/conf/vlm/easy_15_zero_shot_cosmos.yaml
    STEER_LABEL="Cosmos Reason 2 8B (vLLM @ :8000)"
    ;;
  qwen|qwen3_vl_8b)
    STEER_CONF=libero_evals_openpi/conf/vlm/easy_15_zero_shot_cosmos.yaml
    STEER_LABEL="Qwen3-VL-8B (vLLM @ :8000)"
    EXTRA_STEER+=(--override vlm.model_preset=qwen3_vl_8b)
    EXTRA_STEER+=(--override prefix=pi05_easy15_vlm_steer_qwen)
    ;;
  *)
    echo "Unknown VLM_BACKEND='${VLM_BACKEND}'. Use: gemini | cosmos3 | cosmos | qwen" >&2
    exit 1
    ;;
esac

if [[ "${VLM_BACKEND}" == gemini || "${VLM_BACKEND}" == gemini_er2 ]]; then
  if [[ -z "${GEMINI_API_KEY:-}" ]]; then
    echo "GEMINI_API_KEY must be set for Gemini VLM steering." >&2
    exit 1
  fi
else
  echo "Expecting OpenAI-compatible VLM at http://127.0.0.1:8000/v1"
  echo "2-GPU: vLLM on GPU 1 (serve_vlm_vllm.sh), policy on CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
fi

echo "VLM_BACKEND=${VLM_BACKEND}"
echo ""
echo "=== Ï€â‚€.â‚… + VLM/FRS steering (${STEER_LABEL}) ==="
uv run python -u libero_evals_openpi/launcher/run_eval.py \
  --conf "${STEER_CONF}" \
  ${EXTRA[@]+"${EXTRA[@]}"} \
  ${EXTRA_STEER[@]+"${EXTRA_STEER[@]}"}

echo ""
echo "Done. Rollouts under outputs/rollouts/  logs under outputs/logs/"
