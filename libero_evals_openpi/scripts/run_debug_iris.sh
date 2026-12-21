#!/bin/bash
# IRIS smoke test: 2 tasks from each paper section (A6000 / L40S).
#
# Sections covered:
#   1) VLM zero-shot: Spatial / Object / Goal / libero_90 hard subset (2 each)
#   2) DSRL easy (paper 15-task split): tasks 13, 31
#   3) DSRL hard (paper 10-task split): tasks 1, 3
#
# Usage (from openpi repo root on an IRIS GPU node):
#   export OPENPI_ROOT=/path/to/flow-reversal-steering
#   export GEMINI_API_KEY=...
#   # optional: CUDA_VISIBLE_DEVICES=0
#   bash libero_evals_openpi/scripts/run_debug_iris.sh
#
# Skip stages with SKIP_VLM=1 / SKIP_DSRL_EASY=1 / SKIP_DSRL_HARD=1.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export OPENPI_ROOT="${OPENPI_ROOT:-${REPO_ROOT}}"

if [[ -z "${GEMINI_API_KEY:-}" ]]; then
  echo "GEMINI_API_KEY must be set." >&2
  exit 1
fi

export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/libero_evals_openpi/src:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
# A6000 / L40S (~48 GB): leave headroom for MuJoCo + SAC on one GPU.
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.55}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES}"
export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES}"

cd "${REPO_ROOT}"

echo "=== IRIS debug (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}, mem_fraction=${XLA_PYTHON_CLIENT_MEM_FRACTION}) ==="

if [[ "${SKIP_VLM:-0}" != "1" ]]; then
  echo ""
  echo "=== [1/3] VLM zero-shot debug (2 tasks x Spatial/Object/Goal/libero_90) ==="
  uv run python -u libero_evals_openpi/launcher/run_eval.py \
    --conf libero_evals_openpi/conf/vlm/debug.yaml
fi

if [[ "${SKIP_DSRL_EASY:-0}" != "1" ]]; then
  echo ""
  echo "=== [2/3] DSRL easy debug (tasks 13, 31) ==="
  uv run python -u libero_evals_openpi/launcher/run_dsrl_vlm_steering.py \
    --conf libero_evals_openpi/conf/dsrl/easy_debug.yaml
fi

if [[ "${SKIP_DSRL_HARD:-0}" != "1" ]]; then
  echo ""
  echo "=== [3/3] DSRL hard debug (tasks 1, 3) ==="
  uv run python -u libero_evals_openpi/launcher/run_dsrl_vlm_steering.py \
    --conf libero_evals_openpi/conf/dsrl/hard_debug.yaml
fi

echo ""
echo "=== IRIS debug finished ==="
