#!/usr/bin/env bash
# Shared environment for LIBERO eval and paper-baseline launchers.
# Source this file; do not execute it.
#
# Sets OPENPI_ROOT, PYTHONPATH, EGL, a repo-local LIBERO config, and EVAL_PYTHON.
# Existing LIBERO_CONFIG_PATH, OPENPI_DATA_HOME, CUDA_VISIBLE_DEVICES, and WANDB_MODE are kept.

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "Source this file: source libero_evals_openpi/scripts/eval_env.sh" >&2
  exit 1
fi

_EVAL_ENV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export OPENPI_ROOT="${OPENPI_ROOT:-${_EVAL_ENV_ROOT}}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${OPENPI_ROOT}:${OPENPI_ROOT}/src:${OPENPI_ROOT}/libero_evals_openpi/src:${OPENPI_ROOT}/third_party/libero:${OPENPI_ROOT}/dsrl_pi0:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export EGL_DEVICE_ID="${EGL_DEVICE_ID:-${CUDA_VISIBLE_DEVICES%%,*}}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-${EGL_DEVICE_ID}}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.55}"
export WANDB_MODE="${WANDB_MODE:-offline}"

if [[ -z "${LIBERO_CONFIG_PATH:-}" ]]; then
  export LIBERO_CONFIG_PATH="${OPENPI_ROOT}/.libero_eval"
  mkdir -p "${LIBERO_CONFIG_PATH}"
  _LIBERO_ROOT="${OPENPI_ROOT}/third_party/libero/libero/libero"
  cat > "${LIBERO_CONFIG_PATH}/config.yaml" <<EOF
benchmark_root: ${_LIBERO_ROOT}
bddl_files: ${_LIBERO_ROOT}/bddl_files
init_states: ${_LIBERO_ROOT}/init_files
datasets: ${_LIBERO_ROOT}/../datasets
assets: ${_LIBERO_ROOT}/assets
EOF
  unset _LIBERO_ROOT
fi

if [[ -x "${OPENPI_ROOT}/.venv/bin/python" ]]; then
  EVAL_PYTHON="${OPENPI_ROOT}/.venv/bin/python"
else
  EVAL_PYTHON="${EVAL_PYTHON:-python}"
fi
export EVAL_PYTHON

unset _EVAL_ENV_ROOT _LIBERO_ROOT
