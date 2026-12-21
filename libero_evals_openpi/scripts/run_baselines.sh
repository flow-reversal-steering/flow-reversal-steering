#!/usr/bin/env bash
# Launch paper baselines for the quick 4-task check or a full paper split.
# This script only starts the requested method; it does not run the whole matrix.
#
# Usage:
#   bash libero_evals_openpi/scripts/run_baselines.sh quick <method>
#   bash libero_evals_openpi/scripts/run_baselines.sh full <method> [split]
#
# Methods:
#   base | frs | direct | partial_noise | sample_and_rank
#   dsbc | standard_bc | dsrl_frs | dsrl_vanilla | residual | robometer
#
# Full splits:
#   hard62   zero-shot chart (default for base/frs/direct/partial_noise/sample_and_rank)
#   easy15   DSBC chart and easy RL chart (default for dsbc/standard_bc/dsrl_*/residual)
#   hard10   hard RL chart (default for robometer)
#   spatial | object | goal   zero-shot suites; need the LIBERO-90-only checkpoint
#
# Optional:
#   DEBUG=1                 short run (3 eval trials, or 1000 RL steps)
#   NUM_TRIALS=N
#   PARALLEL_PROCESSES=N    shard zero-shot eval tasks across N workers
#   CHECK=1                 validate the launch path and exit
#   GEMINI_API_KEY          required for VLM methods
#   ROBOMETER_SERVER_URL    required for robometer
#   OPENPI_CHECKPOINT_OVERRIDE_LIBERO_90_ONLY_EXPERT
#   OPENPI_DATA_HOME        checkpoint cache; defaults to ~/.cache/openpi
set -euo pipefail

SCOPE="${1:-}"
METHOD="${2:-}"
SPLIT="${3:-}"

usage() {
  sed -n '2,26p' "$0" | sed 's/^# \?//'
  exit 1
}

if [[ "${SCOPE}" != "quick" && "${SCOPE}" != "full" ]]; then
  usage
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=eval_env.sh
source "${REPO_ROOT}/libero_evals_openpi/scripts/eval_env.sh"
cd "${REPO_ROOT}"

need_gemini() {
  if [[ "${CHECK:-0}" == "1" ]]; then
    export FRS_HARNESS="${FRS_HARNESS:-gemini_paper}"
    return
  fi
  if [[ -z "${GEMINI_API_KEY:-}" ]]; then
    echo "GEMINI_API_KEY must be set for ${METHOD}." >&2
    exit 1
  fi
  export FRS_HARNESS="${FRS_HARNESS:-gemini_paper}"
}

CONF=""
OVERRIDES=()

if [[ "${SCOPE}" == "quick" ]]; then
  case "${METHOD}" in
    base) CONF="libero_evals_openpi/conf/base/quick_libero90_4.yaml" ;;
    frs|direct|partial_noise|sample_and_rank)
      CONF="libero_evals_openpi/conf/baselines/quick_vlm.yaml"
      need_gemini
      ;;
    dsbc) CONF="libero_evals_openpi/conf/baselines/quick_dsbc.yaml"; need_gemini ;;
    standard_bc) CONF="libero_evals_openpi/conf/baselines/quick_standard_bc.yaml"; need_gemini ;;
    dsrl_frs) CONF="libero_evals_openpi/conf/baselines/quick_dsrl_frs.yaml"; need_gemini ;;
    dsrl_vanilla) CONF="libero_evals_openpi/conf/baselines/quick_dsrl_vanilla.yaml" ;;
    residual) CONF="libero_evals_openpi/conf/baselines/quick_residual.yaml" ;;
    robometer) CONF="libero_evals_openpi/conf/baselines/quick_robometer.yaml" ;;
    *) usage ;;
  esac
else
  if [[ -z "${SPLIT}" ]]; then
    case "${METHOD}" in
      base|frs|direct|partial_noise|sample_and_rank) SPLIT="hard62" ;;
      dsbc|standard_bc|dsrl_frs|dsrl_vanilla|residual) SPLIT="easy15" ;;
      robometer) SPLIT="hard10" ;;
      *) usage ;;
    esac
  fi
  case "${SPLIT}" in
    hard62)
      case "${METHOD}" in
        base) CONF="libero_evals_openpi/conf/baselines/full_hard62_base.yaml" ;;
        frs|direct|partial_noise|sample_and_rank)
          CONF="libero_evals_openpi/conf/baselines/full_hard62_vlm.yaml"; need_gemini ;;
        *) echo "Split hard62 supports zero-shot methods only." >&2; exit 1 ;;
      esac
      ;;
    easy15)
      case "${METHOD}" in
        base) CONF="libero_evals_openpi/conf/baselines/full_easy15_base.yaml" ;;
        frs|direct|partial_noise|sample_and_rank)
          CONF="libero_evals_openpi/conf/baselines/full_easy15_vlm.yaml"; need_gemini ;;
        dsbc) CONF="libero_evals_openpi/conf/baselines/full_easy_dsbc.yaml"; need_gemini ;;
        standard_bc) CONF="libero_evals_openpi/conf/baselines/full_easy_standard_bc.yaml"; need_gemini ;;
        dsrl_frs) CONF="libero_evals_openpi/conf/baselines/full_easy_dsrl_frs.yaml"; need_gemini ;;
        dsrl_vanilla) CONF="libero_evals_openpi/conf/baselines/full_easy_dsrl_vanilla.yaml" ;;
        residual) CONF="libero_evals_openpi/conf/baselines/full_easy_residual.yaml" ;;
        *) echo "Split easy15 does not include ${METHOD}." >&2; exit 1 ;;
      esac
      ;;
    hard10)
      case "${METHOD}" in
        dsrl_frs) CONF="libero_evals_openpi/conf/baselines/full_hard_dsrl_frs.yaml"; need_gemini ;;
        dsrl_vanilla) CONF="libero_evals_openpi/conf/baselines/full_hard_dsrl_vanilla.yaml" ;;
        residual) CONF="libero_evals_openpi/conf/baselines/full_hard_residual.yaml" ;;
        robometer) CONF="libero_evals_openpi/conf/baselines/full_hard_robometer.yaml" ;;
        *) echo "Split hard10 supports RL methods only." >&2; exit 1 ;;
      esac
      ;;
    spatial|object|goal)
      if [[ -z "${OPENPI_CHECKPOINT_OVERRIDE_LIBERO_90_ONLY_EXPERT:-}" ]]; then
        _default_90="${OPENPI_ROOT}/checkpoints/pi05_libero/libero_90_only"
        if [[ -d "${_default_90}/params" ]]; then
          export OPENPI_CHECKPOINT_OVERRIDE_LIBERO_90_ONLY_EXPERT="${_default_90}"
        else
          echo "Set OPENPI_CHECKPOINT_OVERRIDE_LIBERO_90_ONLY_EXPERT to the π₀.₅ checkpoint trained only on LIBERO-90." >&2
          echo "The public pi05_libero weights were not trained only on LIBERO-90, so they are not used for Spatial, Object, or Goal." >&2
          exit 1
        fi
      fi
      case "${METHOD}" in
        base) CONF="libero_evals_openpi/conf/baselines/full_${SPLIT}_base.yaml" ;;
        frs|direct|partial_noise|sample_and_rank)
          CONF="libero_evals_openpi/conf/baselines/full_${SPLIT}_vlm.yaml"; need_gemini ;;
        *) echo "Spatial/Object/Goal support zero-shot methods only." >&2; exit 1 ;;
      esac
      ;;
    *) usage ;;
  esac
fi

case "${METHOD}" in
  direct) OVERRIDES+=(--override "vlm.execute_steering_actions=true") ;;
  partial_noise) OVERRIDES+=(--override "vlm.steering_method=partial_noise") ;;
  sample_and_rank) OVERRIDES+=(--override "vlm.steering_method=sample_and_rank") ;;
  robometer)
    if [[ "${CHECK:-0}" != "1" && -z "${ROBOMETER_SERVER_URL:-}" ]]; then
      echo "ROBOMETER_SERVER_URL must be set for the RoboMeter baseline." >&2
      exit 1
    fi
    if [[ -n "${ROBOMETER_SERVER_URL:-}" ]]; then
      OVERRIDES+=(--override "dsrl.robometer_server_url=${ROBOMETER_SERVER_URL}")
    fi
    ;;
esac

if [[ "${DEBUG:-0}" == "1" ]]; then
  OVERRIDES+=(--override "debug=true")
  OVERRIDES+=(--override "num_trials_per_task=3")
  OVERRIDES+=(--override "dsrl.max_steps=1000")
  OVERRIDES+=(--override "dsrl.dsbc_steps=20")
  OVERRIDES+=(--override "dsrl.bc_max_steps=20")
  OVERRIDES+=(--override "dsrl.eval_episodes=2")
  OVERRIDES+=(--override "dsrl.steering_min_trials=2")
  OVERRIDES+=(--override "dsrl.steering_max_trials=2")
  echo "DEBUG=1: short baseline run"
elif [[ -n "${NUM_TRIALS:-}" ]]; then
  OVERRIDES+=(--override "num_trials_per_task=${NUM_TRIALS}")
fi

if [[ -n "${PARALLEL_PROCESSES:-}" ]]; then
  OVERRIDES+=(--override "parallel_processes=${PARALLEL_PROCESSES}")
fi

echo "Baseline scope=${SCOPE} method=${METHOD} split=${SPLIT:-quick} conf=${CONF}"

if [[ "${CHECK:-0}" == "1" ]]; then
  "${EVAL_PYTHON}" -u libero_evals_openpi/scripts/check_baseline_launch.py \
    --conf "${CONF}" \
    --method "${METHOD}" \
    ${OVERRIDES[@]+"${OVERRIDES[@]}"}
  exit 0
fi

"${EVAL_PYTHON}" -u libero_evals_openpi/launcher/run_experiment.py \
  --conf "${CONF}" \
  ${OVERRIDES[@]+"${OVERRIDES[@]}"}
