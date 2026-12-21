#!/usr/bin/env bash
# 4-phase pipeline (VLM noise_inversion -> DSBC -> RL with combined-loss BC penalty), Qwen vLLM.
# Single-weight runner: launches the pipeline for **one** ``BC_WEIGHT``. Use
# ``slurm_run_inversion_qwen_dsbc_bcw_sweep.sh`` to sweep across weights via Slurm (one sbatch
# job per weight).
#
# Phase 1: vLLM-served Qwen drives ``noise_inversion`` (``vlm_inversion_num_steps=90``) until
#          ``STEERING_SUCCESSES`` successful trajectories land in the success buffer.
# Phase 2: ``DSBC_STEPS`` of NLL on the success buffer (the noise actor "switches over" to
#          imitate the inverted noise from those successes -- the base policy then drives
#          rollouts from Phase 4 onwards, no VLM in the loop).
# Phase 3: skipped by default (``CRITIC_WARMUP_STEPS=0``).
# Phase 4: SAC + ``bc_weight * NLL`` actor step, TD3+BC-style (single combined optimiser step;
#          see ``train_utils_with_vlm_steering._sac_with_bc_update_jit``).
#
# Usage:
#   BC_WEIGHT=0.5 ./run_inversion_qwen_dsbc.sh
#   BC_WEIGHT=2.5 CHECKPOINT_DIR=gs://openpi-assets/checkpoints/pi05_libero DSBC_STEPS=2000 ./run_inversion_qwen_dsbc.sh
#   RENDER_PHASE1=1 ./run_inversion_qwen_dsbc.sh   # log VLM-steered Phase-1 rollouts to W&B
#                                                  # AND show a live cv2 preview during the
#                                                  # rollout (X11 window if available, else a
#                                                  # rolling PNG at <outputdir>/phase1_live_preview.png).
#   RENDER_PHASE1=1 DSRL_PHASE1_PREVIEW_PNG=1 ./run_inversion_qwen_dsbc.sh
#                                                  # force the PNG fallback (useful on headless
#                                                  # SLURM nodes where cv2 imports cleanly but
#                                                  # has no display).

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=vlm_model_common.sh
source "${SCRIPT_DIR}/vlm_model_common.sh"

export OPENPI_ROOT="${OPENPI_ROOT:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
export PYTHONPATH="${OPENPI_ROOT}/dsrl_pi0:${OPENPI_ROOT}:${PYTHONPATH}"
cd "$OPENPI_ROOT" || exit 1

# ---------- VLM (Qwen via vLLM) ----------
VLM_MODEL="${VLM_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
if [[ "${SKIP_VLLM_START:-0}" == "1" ]]; then
  VLM_PORT="${VLM_PORT:-8000}"
  export VLM_PORT
else
  vlm_steering_maybe_assign_random_port || exit 1
fi
VLLM_GPU="${VLLM_GPU:-0}"
DSRL_GPU="${DSRL_GPU:-1}"
SKIP_VLLM_START="${SKIP_VLLM_START:-0}"

vlm_steering_detect_backend
if [[ "$USE_GEMINI" -eq 1 ]]; then
    echo "ERROR: training pipeline only supports vLLM-served VLMs (got VLM_MODEL=$VLM_MODEL)." >&2
    exit 1
fi

# ---------- Phase knobs ----------
INVERSION_NUM_STEPS="${INVERSION_NUM_STEPS:-90}"
# 1.0 matches ``conf/noise/noise_inversion.yaml`` (action_scale: 1.0) used by the
# ``displayed_steering`` runner. Lower values shrink the synthetic delta per step
# (chunk[:, :3] = unit_dir * scale) so the inverted noise carries a weaker steering
# signal -- training previously defaulted to 0.05, which is why the gripper barely
# moved compared to displayed. Override here if you want to deliberately weaken
# inversion strength while keeping displayed at 1.0.
INVERSION_ACTION_SCALE="${INVERSION_ACTION_SCALE:-1.0}"
STEERING_SUCCESSES="${STEERING_SUCCESSES:-2}"
STEERING_MAX_TRAJS="${STEERING_MAX_TRAJS:-0}"
DSBC_STEPS="${DSBC_STEPS:-2000}"
CRITIC_WARMUP_STEPS="${CRITIC_WARMUP_STEPS:-0}"
BC_MODE="${BC_MODE:-success}"
BC_WEIGHT="${BC_WEIGHT:-0.0}"
# Render every VLM-steered Phase-1 rollout to W&B (off by default).
RENDER_PHASE1="${RENDER_PHASE1:-0}"
# ---------- Eval cadence ----------
# Phase 4 (RL) eval interval -- gradient steps between full perform_control_eval rollouts.
# Default 10k matches the launcher default; override here for cheap/expensive eval sweeps.
EVAL_INTERVAL="${EVAL_INTERVAL:-10000}"
# Phase 2 (DSBC) eval interval -- DSBC gradient steps between perform_control_eval rollouts.
# Logs to W&B under ``phase2_eval/success_rate`` plus the standard ``evaluation/*`` keys
# written by ``perform_control_eval``. Set to 0 to disable Phase-2 eval entirely.
PHASE12_EVAL_INTERVAL="${PHASE12_EVAL_INTERVAL:-500}"

# ---------- Common training knobs ----------
TASK_ID="${TASK_ID:-1}"
SEED="${SEED:-7}"
BENCHMARK="${BENCHMARK:-libero_90}"
OPENPI_CONFIG="${OPENPI_CONFIG:-pi05_libero}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-gs://openpi-assets/checkpoints/pi05_libero}"
EXP_DIR="${EXP_DIR:-${OPENPI_ROOT}/logs}"
WANDB_PROJECT="${WANDB_PROJECT:-DSRL_pi05_vlm_inv_qwen_dsbc}"
MAX_STEPS="${MAX_STEPS:-200000}"

VLLM_PID=""
_cleanup() {
    if [[ -n "$VLLM_PID" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "Stopping vLLM (PID $VLLM_PID)..."
        kill "$VLLM_PID" 2>/dev/null || true
    fi
}
trap _cleanup EXIT

echo "=================================================================="
echo "VLM-steered DSRL: Phase 1 (Qwen, inv=$INVERSION_NUM_STEPS, $STEERING_SUCCESSES successes)"
echo "                   Phase 2 (DSBC, $DSBC_STEPS steps, NLL on success buffer)"
echo "                   Phase 4 (SAC + bc_weight*NLL combined step, TD3+BC)"
echo "  task=$TASK_ID  benchmark=$BENCHMARK  vlm_model=$VLM_MODEL  port=$VLM_PORT"
echo "  bc_mode=$BC_MODE  bc_weight=$BC_WEIGHT"
echo "  vLLM GPU=$VLLM_GPU  DSRL GPU=$DSRL_GPU  root=$OPENPI_ROOT"
echo "=================================================================="

if [[ "$SKIP_VLLM_START" != "1" ]]; then
    echo "[1/2] Starting vLLM ($VLM_MODEL) on GPU $VLLM_GPU, port $VLM_PORT..."
    VLLM_LOG="${OPENPI_ROOT}/logs/vllm_qwen_inv_dsbc_bcw${BC_WEIGHT}.log"
    vlm_steering_start_vllm_and_wait "$VLLM_LOG" || exit 1
else
    echo "[1/2] SKIP_VLLM_START=1 -- assuming vLLM already serving on localhost:$VLM_PORT"
fi

export DISPLAY="${DISPLAY:-:0}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

cd "${OPENPI_ROOT}/dsrl_pi0"

echo "[2/2] Training: bc_weight=$BC_WEIGHT  bc_mode=$BC_MODE  dsbc_steps=$DSBC_STEPS"

base_args=(
    --task_id "$TASK_ID" --seed "$SEED"
    --benchmark_name "$BENCHMARK" --openpi_config "$OPENPI_CONFIG"
    --batch_size 256 --max_steps "$MAX_STEPS"
    --eval_interval "$EVAL_INTERVAL" --log_interval 500 --eval_episodes 15
    --phase12_eval_interval "$PHASE12_EVAL_INTERVAL"
    --multi_grad_step 10 --start_online_updates 500
    --resize_image 64 --query_freq 5 --hidden_dims 128
    --beta 0.005 --tanh_distribution 1 --std_init_scale 0.01
    --exp_dir "$EXP_DIR" --wandb_project "$WANDB_PROJECT"
    --prefix "inv${INVERSION_NUM_STEPS}_qwen_succ${STEERING_SUCCESSES}_dsbc${DSBC_STEPS}_${BC_MODE}_bcw${BC_WEIGHT}"
    --vlm_steering_host localhost --vlm_steering_port "$VLM_PORT"
    --vlm_steering_model "$VLM_MODEL"
    --vlm_inversion_num_steps "$INVERSION_NUM_STEPS"
    --vlm_inversion_action_scale "$INVERSION_ACTION_SCALE"
    --steering_target_successes "$STEERING_SUCCESSES"
    --steering_max_trajs "$STEERING_MAX_TRAJS"
    --dsbc_steps "$DSBC_STEPS"
    --critic_warmup_steps "$CRITIC_WARMUP_STEPS"
    --bc_mode "$BC_MODE" --bc_weight "$BC_WEIGHT"
    --render_phase1 "$RENDER_PHASE1"
)
if [[ -n "$CHECKPOINT_DIR" ]]; then
    base_args+=( --checkpoint_dir "$CHECKPOINT_DIR" )
fi

CUDA_VISIBLE_DEVICES="$DSRL_GPU" python -m examples.vlm_steering.training.launch_train_with_vlm_steering \
    "${base_args[@]}" "$@"

echo ""
echo "Run complete (bc_weight=$BC_WEIGHT). Logs in: $EXP_DIR"
