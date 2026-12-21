#!/usr/bin/env bash
# Prompt-debug any libero_90 task with OpenCV/Xserv live view + prompt dumps.
#
# Usage:
#   export OPENPI_ROOT=/path/to/flow-reversal-steering
#   export DISPLAY=:0                    # Xserv / local X11
#   bash libero_evals_openpi/scripts/run_prompt_debug_task58.sh gemini
#   bash libero_evals_openpi/scripts/run_prompt_debug_task58.sh gemini 13
#   bash libero_evals_openpi/scripts/run_prompt_debug_task58.sh qwen 58
#   bash libero_evals_openpi/scripts/run_prompt_debug_task58.sh cosmos 1
#   bash libero_evals_openpi/scripts/run_prompt_debug_task58.sh cosmos3 58
#
# Args:  <backend> [task_id]
#   backend: gemini | qwen | cosmos | cosmos3  (default: gemini)
#   task_id: libero_90 task index    (default: 58, or $TASK_ID)
#
# For qwen/cosmos/cosmos3, start the VLM server first (GPU 1):
#   bash libero_evals_openpi/scripts/serve_vlm_vllm.sh cosmos3
#
# Optional: HEADLESS=1 to disable the OpenCV window (still dumps prompts to disk).
set -euo pipefail

BACKEND="${1:-gemini}"
TASK_ID="${2:-${TASK_ID:-58}}"
OPENPI_ROOT="${OPENPI_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$OPENPI_ROOT"

if ! [[ "${TASK_ID}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: task_id must be a non-negative integer, got '${TASK_ID}'" >&2
  exit 1
fi

export DISPLAY="${DISPLAY:-:0}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.55}"

case "${BACKEND}" in
  gemini|gemini_er2)
    CONF=libero_evals_openpi/conf/vlm/prompt_debug_task58.yaml
    if [[ -z "${GEMINI_API_KEY:-}" ]]; then
      echo "ERROR: GEMINI_API_KEY required for gemini backend" >&2
      exit 1
    fi
    ;;
  qwen|qwen3_vl_8b)
    CONF=libero_evals_openpi/conf/vlm/prompt_debug_task58_qwen.yaml
    ;;
  cosmos|cosmos_reason2_8b)
    CONF=libero_evals_openpi/conf/vlm/prompt_debug_task58_cosmos.yaml
    ;;
  cosmos3|cosmos3_nano|cosmos3_nano_reasoner)
    CONF=libero_evals_openpi/conf/vlm/prompt_debug_task58_cosmos3.yaml
    ;;
  *)
    echo "Unknown backend '${BACKEND}'. Use: gemini | qwen | cosmos | cosmos3" >&2
    echo "Usage: $0 <backend> [task_id]" >&2
    exit 1
    ;;
esac

OVERRIDES=(
  --override
  "task_conf.libero_90.task_ids=[${TASK_ID}]"
  "prefix=vlm_prompt_debug_t${TASK_ID}_${BACKEND}"
)
if [[ "${HEADLESS:-0}" == "1" ]]; then
  OVERRIDES+=("headless=true")
  echo "HEADLESS=1: OpenCV/Xserv window disabled; prompts still dumped to disk."
else
  echo "Interactive view: DISPLAY=${DISPLAY}  (set HEADLESS=1 to disable)"
fi

echo "Conf: ${CONF}"
echo "Task: libero_90 id=${TASK_ID}"
echo "Policy GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
exec uv run python libero_evals_openpi/launcher/run_eval.py --conf "${CONF}" "${OVERRIDES[@]}"
