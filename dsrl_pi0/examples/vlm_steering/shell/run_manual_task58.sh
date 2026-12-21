#!/usr/bin/env bash
# Manual steering (no VLM): type the same steering text as ``verb_coords`` at stdin; same parse path
# as ``interactive_steering_libero``. OpenCV ``openpi_vlm_preview``: q=quit, r=reset episode, d=discard run from step 0.
#
#   bash dsrl_pi0/examples/vlm_steering/shell/run_manual_task58.sh
#   bash .../run_manual_task58.sh environment.task_id=14 prompt=verb_coords_one_stage
#
# GPU: MANUAL_GPU (default 1). No vLLM / client port required.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export OPENPI_ROOT="${OPENPI_ROOT:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
export PYTHONPATH="${OPENPI_ROOT}/dsrl_pi0:${OPENPI_ROOT}:${PYTHONPATH}"
# shellcheck source=policy_server_common.sh
source "${SCRIPT_DIR}/policy_server_common.sh"
cd "$OPENPI_ROOT" || exit 1

export DISPLAY="${DISPLAY:-:0}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

MANUAL_GPU="${MANUAL_GPU:-1}"
vlm_steering_require_envs
vlm_steering_start_policy_server "pi05_libero" "gs://openpi-assets/checkpoints/pi05_libero" "$@"
trap 'vlm_steering_stop_policy_server' EXIT

run_base=(
  script=manual
  environment.benchmark_name=libero_90
  environment.task_id=1
  prompt=verb_coords_one_stage
  "script.depth_plumb_layers=[crosshair,green_dot,red_dot]"
  script.no_steer_action_mode=hold
  "script.policy_host=localhost"
  "script.policy_port=${POLICY_PORT_EFFECTIVE}"
)

echo "python -m examples.vlm_steering.run  ${run_base[*]}  $@"
CUDA_VISIBLE_DEVICES="$MANUAL_GPU" "$LIBERO_PY" -m examples.vlm_steering.run \
  "${run_base[@]}" "$@"
