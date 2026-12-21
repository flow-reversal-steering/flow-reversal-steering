#!/bin/bash
# Vanilla online DSRL (no VLM steering) via dsrl_pi0 launch_train_sim_variable.
#
# Uses vendored dsrl_pi0/. First time: cd dsrl_pi0 && uv sync
# Hardware: one NVIDIA A6000 or L40S (IRIS).
#
# Usage (from openpi repo root):
#   export OPENPI_ROOT=/path/to/flow-reversal-steering
#   TASK_ID=13 BENCHMARK_NAME=libero_90 \
#   OPENPI_CONFIG=pi05_libero \
#   CHECKPOINT_DIR=gs://openpi-assets/checkpoints/pi05_libero \
#   PREFIX=dsrl_vanilla_libero90_t13 \
#   bash libero_evals_openpi/scripts/run_dsrl_vanilla.sh
#
# Terminal-eval only (eval at step 600k) via yaml conf:
#   uv run python libero_evals_openpi/launcher/run_dsrl_vanilla.py \
#     --conf libero_evals_openpi/conf/dsrl/libero_90_vanilla_terminal_eval.yaml \
#     --override "task_conf.libero_90.task_ids=[${TASK_ID}]"

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -z "${OPENPI_ROOT:-}" ]]; then
  export OPENPI_ROOT="${REPO_ROOT}"
fi

TASK_ID="${TASK_ID:?Set TASK_ID}"
BENCHMARK_NAME="${BENCHMARK_NAME:?Set BENCHMARK_NAME}"
OPENPI_CONFIG="${OPENPI_CONFIG:?Set OPENPI_CONFIG}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:?Set CHECKPOINT_DIR}"
PREFIX="${PREFIX:-dsrl_vanilla_${BENCHMARK_NAME}_t${TASK_ID}}"
WANDB_PROJECT="${WANDB_PROJECT:-dsrl_vanilla_libero}"
SEED="${SEED:-42}"
EXP_DIR="${EXP_DIR:-logs_dsrl_vanilla}"

# If checkpoint exists under OPENPI_ROOT/checkpoints/{config}/{name}, use it instead of gs://
if [[ "${CHECKPOINT_DIR}" == gs://* ]]; then
  CHECKPOINT_DIR="$(cd "${REPO_ROOT}" && uv run python -c "
import sys
sys.path.insert(0, '${REPO_ROOT}/libero_evals_openpi/src')
sys.path.insert(0, '${REPO_ROOT}')
from steerable_rl.eval.checkpoint_resolver import resolve_checkpoint_path
print(resolve_checkpoint_path('${CHECKPOINT_DIR}', '${OPENPI_CONFIG}'))
")"
fi

DSRL_ROOT="${OPENPI_ROOT}/dsrl_pi0"
if [[ ! -f "${DSRL_ROOT}/examples/launch_train_sim_variable.py" ]]; then
  echo "Missing ${DSRL_ROOT}/examples/launch_train_sim_variable.py" >&2
  exit 1
fi

export PYTHONUNBUFFERED=1
export PYTHONPATH="${OPENPI_ROOT}:${DSRL_ROOT}:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
# Default tuned for IRIS A6000 / L40S (~48 GB).
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.55}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

cd "${OPENPI_ROOT}"

echo "Vanilla DSRL:"
echo "  task_id=${TASK_ID} benchmark=${BENCHMARK_NAME}"
echo "  openpi_config=${OPENPI_CONFIG}"
echo "  checkpoint_dir=${CHECKPOINT_DIR}"
echo "  prefix=${PREFIX} wandb_project=${WANDB_PROJECT}"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

exec uv run python -u -m examples.launch_train_sim_variable \
  --task_id "${TASK_ID}" \
  --benchmark_name "${BENCHMARK_NAME}" \
  --openpi_config "${OPENPI_CONFIG}" \
  --checkpoint_dir "${CHECKPOINT_DIR}" \
  --seed "${SEED}" \
  --prefix "${PREFIX}" \
  --exp_dir "${EXP_DIR}" \
  --wandb_project "${WANDB_PROJECT}" \
  --batch_size 16 \
  --max_steps 600000 \
  --resize_image 84 \
  --query_freq 10 \
  --delay 10 \
  --start_online_updates 1000 \
  --multi_grad_step 10 \
  --log_interval 500 \
  --eval_interval "${EVAL_INTERVAL:-50000}" \
  --checkpoint_interval "${CHECKPOINT_INTERVAL:-50000}" \
  --use_eval_interval_schedule "${USE_EVAL_INTERVAL_SCHEDULE:-0}" \
  --exploration_outcome_window "${EXPLORATION_OUTCOME_WINDOW:-50}" \
  --eval_episodes 15 \
  --add_states 1 \
  --beta 0.005 \
  --tanh_distribution 1 \
  --std_init_scale 0.01 \
  --use_entropy 0 \
  --vlm_steering_port 0 \
  --probe 0
