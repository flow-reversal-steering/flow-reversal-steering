#!/bin/bash
# One DSRL + FRS VLM cold-start run (libero_evals_openpi), then online RL via dsrl_pi0.
#
# Usage (from openpi repo root):
#   export OPENPI_ROOT=/path/to/flow-reversal-steering
#   export GEMINI_API_KEY=...
#   TASK_ID=1 bash libero_evals_openpi/scripts/run_dsrl_vlm_steering_single.sh
#
# Optional:
#   DSRL_CONF=libero_evals_openpi/conf/dsrl/libero_90_vlm_lift.yaml
#   PREFIX=dsrl_libero90_vlm_lift_t1
#   WANDB_PROJECT=dsrl_libero90_vlm_lift

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export OPENPI_ROOT="${OPENPI_ROOT:-${REPO_ROOT}}"

BENCHMARK_NAME="${BENCHMARK_NAME:-libero_90}"
TASK_ID="${TASK_ID:?Set TASK_ID}"
DSRL_CONF="${DSRL_CONF:-libero_evals_openpi/conf/dsrl/libero_90_vlm_lift.yaml}"
PREFIX="${PREFIX:-dsrl_libero90_vlm_lift_t${TASK_ID}}"
WANDB_PROJECT="${WANDB_PROJECT:-dsrl_libero90_vlm_lift}"
SEED="${SEED:-42}"

if [[ -z "${GEMINI_API_KEY:-}" ]]; then
  echo "GEMINI_API_KEY must be set for FRS VLM steering." >&2
  exit 1
fi

export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/libero_evals_openpi/src:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
# Pi0 + DSRL SAC share one GPU. Default tuned for IRIS A6000 / L40S (~48 GB).
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.55}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES}"
export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES}"

cd "${REPO_ROOT}"

echo "DSRL + VLM steering cold-start:"
echo "  benchmark=${BENCHMARK_NAME} task_id=${TASK_ID}"
echo "  conf=${DSRL_CONF}"
echo "  prefix=${PREFIX} wandb_project=${WANDB_PROJECT} seed=${SEED}"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

exec uv run python -u libero_evals_openpi/launcher/run_dsrl_vlm_steering.py \
  --conf "${DSRL_CONF}" \
  --override \
    "prefix=${PREFIX}" \
    "seed=${SEED}" \
    "dsrl.wandb_project=${WANDB_PROJECT}" \
    "task_conf.${BENCHMARK_NAME}.task_ids=[${TASK_ID}]"
