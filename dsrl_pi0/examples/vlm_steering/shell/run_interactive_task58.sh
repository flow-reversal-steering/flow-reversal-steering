#!/usr/bin/env bash
# Start vLLM (unless Gemini or SKIP_VLLM_START=1), then ``python -m examples.vlm_steering.run script=interactive ...``.
# Defaults (task 58 + verb_coords_one_stage + plumb overlay) are provided below; override with **Hydra** arguments:
#   ./run_interactive_task58.sh environment.task_id=14
#   ./run_interactive_task58.sh prompt=planar script.depth_plumb_layers=[]
#   ./run_interactive_task58.sh script.no_steer_action_mode=base_policy script.checkpoint_dir=/path/to/ckpt
#
# vLLM / GPU env only:  VLM_MODEL  VLM_PORT (when starting vLLM: unset → random free 8000–10000;
#   when SKIP_VLLM_START=1: unset → 8000 for client)  VLLM_GPU …
#   SKIP_VLLM_START=1  OPENPI_ROOT
# vLLM log: unique path under logs/ (see vlm_model_common.sh); ``echo "$VLLM_LOG"`` or ``tail -f "$VLLM_LOG"``.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=vlm_model_common.sh
source "${SCRIPT_DIR}/vlm_model_common.sh"
# shellcheck source=policy_server_common.sh
source "${SCRIPT_DIR}/policy_server_common.sh"

export OPENPI_ROOT="${OPENPI_ROOT:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
# ``examples.vlm_steering`` lives under dsrl_pi0/, so add both to PYTHONPATH.
export PYTHONPATH="${OPENPI_ROOT}/dsrl_pi0:${OPENPI_ROOT}:${PYTHONPATH}"
cd "$OPENPI_ROOT" || exit 1

VLM_MODEL="${VLM_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
if [[ "${SKIP_VLLM_START:-0}" == "1" ]]; then
  VLM_PORT="${VLM_PORT:-8000}"
  export VLM_PORT
else
  vlm_steering_maybe_assign_random_port || exit 1
fi
VLLM_GPU="${VLLM_GPU:-0}"
INTERACTIVE_GPU="${INTERACTIVE_GPU:-1}"
SKIP_VLLM_START="${SKIP_VLLM_START:-0}"
vlm_steering_detect_backend

VLLM_PID=""
_cleanup() {
  vlm_steering_stop_policy_server
  if [[ -n "$VLLM_PID" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "Stopping vLLM (PID $VLLM_PID)..."
    kill "$VLLM_PID" 2>/dev/null || true
  fi
}
trap _cleanup EXIT

vlm_steering_require_envs
vlm_steering_start_policy_server "pi05_libero" "gs://openpi-assets/checkpoints/pi05_libero" "$@"

if [[ "$USE_GEMINI" -eq 1 ]]; then
  echo "[1/2] Gemini — skipping vLLM."
elif [[ "$SKIP_VLLM_START" != "1" ]]; then
  echo "[1/2] Starting vLLM: model=$VLM_MODEL  port=$VLM_PORT  VLLM_GPU=$VLLM_GPU"
  vlm_steering_start_vllm_and_wait "${OPENPI_ROOT}/logs/vllm_interactive.log" || exit 1
else
  echo "[1/2] SKIP_VLLM_START=1 — using localhost:$VLM_PORT"
fi

export DISPLAY="${DISPLAY:-:0}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

# Minimal Hydra defaults for interactive task58. Any ``$@`` args override these.
run_base=(
  script=interactive
  environment.benchmark_name=libero_90
  environment.task_id=1
  prompt=verb_coords_one_stage
  "script.depth_plumb_layers=[crosshair,green_dot,red_dot]"
  script.no_steer_action_mode=hold
  "script.policy_host=localhost"
  "script.policy_port=${POLICY_PORT_EFFECTIVE}"
)
if [[ "$USE_GEMINI" -eq 1 ]]; then
  run_base+=(client=gemini "client.model=$VLM_MODEL")
else
  run_base+=(
    client=openai_compatible
    client.host=localhost
    "client.port=$VLM_PORT"
    "client.model=$VLM_MODEL"
  )
fi

echo "[2/2] python -m examples.vlm_steering.run  ${run_base[*]}  $@"
CUDA_VISIBLE_DEVICES="$INTERACTIVE_GPU" "$LIBERO_PY" -m examples.vlm_steering.run \
  "${run_base[@]}" "$@"
