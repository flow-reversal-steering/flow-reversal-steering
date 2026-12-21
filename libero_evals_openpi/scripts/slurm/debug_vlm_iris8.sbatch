#!/bin/bash
#SBATCH --job-name=frs_debug_vlm
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/frs_debug_vlm_%j.out
#SBATCH --error=logs/frs_debug_vlm_%j.err
#
# VLM zero-shot debug: 2 tasks each from Spatial / Object / Goal / libero_90.
# Hardware: IRIS iris8 (A4500).
#
# Submit from openpi repo root:
#   export GEMINI_API_KEY=...
#   mkdir -p logs
#   sbatch libero_evals_openpi/scripts/slurm/debug_vlm_iris8.sbatch

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${REPO_ROOT}"
mkdir -p logs

export OPENPI_ROOT="${OPENPI_ROOT:-${REPO_ROOT}}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/libero_evals_openpi/src:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# A4500 (~20 GB): keep headroom for MuJoCo + policy.
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.45}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES}"
export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES}"

if [[ -z "${GEMINI_API_KEY:-}" ]]; then
  echo "GEMINI_API_KEY must be set in the submit environment (sbatch inherits it)." >&2
  exit 1
fi

echo "host=$(hostname) gpu=$(nvidia-smi -L 2>/dev/null | head -1 || true)"
echo "OPENPI_ROOT=${OPENPI_ROOT} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

uv run python -u libero_evals_openpi/launcher/run_eval.py \
  --conf libero_evals_openpi/conf/vlm/debug.yaml
