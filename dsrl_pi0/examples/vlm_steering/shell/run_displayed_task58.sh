#!/usr/bin/env bash
# Start vLLM (unless using Gemini or SKIP_VLLM_START=1), then ``python -m examples.vlm_steering.run script=displayed ...``.
# Defaults (task 58, benchmark, checkpoint, etc.) come from ``vlm_steering/conf/``; override with **Hydra** on the
# command line. Every argument is appended to Hydra, e.g.:
#   ./run_displayed_task58.sh environment.benchmark_name=libero_10
#   ./run_displayed_task58.sh client.model=google/gemini-2.5-flash  # "gemini" in id → no vLLM, use Vertex/API
#   ./run_displayed_task58.sh script.num_runs=3 prompt=two_axis noise=coord_opt
#
# vLLM / GPU (not Hydra) — only this small set of env vars:
#   VLM_MODEL    HF / served model (default: Qwen/Qwen3-VL-8B-Instruct). Use a name containing
#                 ``gemini`` to use ``client=gemini`` and skip vLLM.
#   VLM_PORT     when starting vLLM: unset → random free 8000–10000; SKIP_VLLM_START=1 → default 8000
#   VLLM_GPU     default 0
#   DISPLAYED_GPU  GPU for LIBERO+Pi0 (default 1)
#   MUJOCO_EGL_DEVICE_ID  default: same as VLLM_GPU (see commented rationale in run_interactive)
#   SKIP_VLLM_START=1  assume vLLM already on VLM_PORT
#   OPENPI_ROOT  openpi repo root (auto)
# vLLM log path is unique per run unless VLLM_LOG_UNIQUE=0; see ``echo "$VLLM_LOG"``.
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
DISPLAYED_GPU="${DISPLAYED_GPU:-1}"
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
  echo "[1/2] Gemini — skipping vLLM (credentials via env: GEMINI_API_KEY / Vertex / etc.)."
elif [[ "$SKIP_VLLM_START" != "1" ]]; then
  echo "[1/2] Starting vLLM: model=$VLM_MODEL  port=$VLM_PORT  VLLM_GPU=$VLLM_GPU"
  vlm_steering_start_vllm_and_wait "${OPENPI_ROOT}/logs/vllm_displayed.log" || exit 1
else
  echo "[1/2] SKIP_VLLM_START=1 — using localhost:$VLM_PORT (no vLLM started here)."
fi

export DISPLAY="${DISPLAY:-:0}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

# Minimal Hydra: script + client wiring + model id for ``vllm serve``/Gemini. Your ``$@`` overrides these.
run_base=(
  script=displayed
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
CUDA_VISIBLE_DEVICES="$DISPLAYED_GPU" "$LIBERO_PY" -m examples.vlm_steering.run \
  "${run_base[@]}" "$@"
