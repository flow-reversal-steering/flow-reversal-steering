#!/usr/bin/env bash
# Sequential easy-15 VLM steer sweep: Cosmos-Reason2 â†’ Qwen3-VL â†’ Cosmos3 Reasoner.
#
# Layout (2 GPUs):
#   GPU 1 â€” vLLM server (one backend at a time)
#   GPU 0 â€” Ï€â‚€.â‚… with PARALLEL_PROCESSES=5 (20 trials/task)
#
# Usage (from repo root on a 2-GPU node):
#   export OPENPI_ROOT=/path/to/flow-reversal-steering
#   bash libero_evals_openpi/scripts/run_easy_15_steer_vlm_backends.sh
#
# Optional:
#   MODES="cosmos qwen cosmos3"   # default; subset/reorder as needed
#   PARALLEL_PROCESSES=5          # policy workers on GPU 0
#   NUM_TRIALS=20
#   POLICY_GPU=0  VLLM_GPU=1  VLM_PORT=8000
#   VLLM_READY_TIMEOUT_SEC=1800   # wait for server (first HF download can be slow)
#   SKIP_SERVE=1                  # assume something already listening on VLM_PORT
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export OPENPI_ROOT="${OPENPI_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"

MODES="${MODES:-cosmos qwen cosmos3}"
PARALLEL_PROCESSES="${PARALLEL_PROCESSES:-5}"
NUM_TRIALS="${NUM_TRIALS:-20}"
POLICY_GPU="${POLICY_GPU:-0}"
VLLM_GPU="${VLLM_GPU:-1}"
VLM_PORT="${VLM_PORT:-8000}"
VLLM_READY_TIMEOUT_SEC="${VLLM_READY_TIMEOUT_SEC:-1800}"
SKIP_SERVE="${SKIP_SERVE:-0}"

SERVE_SH="${REPO_ROOT}/libero_evals_openpi/scripts/serve_vlm_vllm.sh"
EVAL_SH="${REPO_ROOT}/libero_evals_openpi/scripts/run_easy_15_zeroshot_base_and_steer.sh"
LOG_DIR="${OPENPI_ROOT}/libero_evals_openpi/outputs/logs/vlm_serve"
mkdir -p "${LOG_DIR}"

VLLM_PID=""

cleanup_vllm() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "Stopping vLLM pid=${VLLM_PID}..."
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
  VLLM_PID=""
  # Best-effort: anything still bound to the port from a prior failed run.
  if command -v fuser >/dev/null 2>&1; then
    fuser -k "${VLM_PORT}/tcp" 2>/dev/null || true
  fi
}

trap cleanup_vllm EXIT

wait_for_vllm() {
  local url="http://127.0.0.1:${VLM_PORT}/v1/models"
  local start
  start="$(date +%s)"
  echo "Waiting for VLM at ${url} (timeout ${VLLM_READY_TIMEOUT_SEC}s)..."
  while true; do
    if curl -fsS "${url}" >/dev/null 2>&1; then
      echo "VLM ready."
      return 0
    fi
    if [[ -n "${VLLM_PID}" ]] && ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "ERROR: vLLM process exited before becoming ready. See ${LOG_DIR}/" >&2
      return 1
    fi
    local now
    now="$(date +%s)"
    if (( now - start >= VLLM_READY_TIMEOUT_SEC )); then
      echo "ERROR: timed out waiting for VLM on port ${VLM_PORT}" >&2
      return 1
    fi
    sleep 5
  done
}

serve_preset_for_mode() {
  case "$1" in
    cosmos|cosmos_reason2_8b) echo "cosmos_reason2_8b" ;;
    qwen|qwen3_vl_8b) echo "qwen3_vl_8b" ;;
    cosmos3|cosmos3_nano|cosmos3_nano_reasoner) echo "cosmos3" ;;
    *)
      echo "Unknown mode '$1' (use cosmos | qwen | cosmos3)" >&2
      return 1
      ;;
  esac
}

eval_backend_for_mode() {
  case "$1" in
    cosmos|cosmos_reason2_8b) echo "cosmos" ;;
    qwen|qwen3_vl_8b) echo "qwen" ;;
    cosmos3|cosmos3_nano|cosmos3_nano_reasoner) echo "cosmos3" ;;
    *)
      echo "Unknown mode '$1'" >&2
      return 1
      ;;
  esac
}

echo "=== Easy-15 steer backend sweep ==="
echo "  modes=${MODES}"
echo "  policy_gpu=${POLICY_GPU} parallel=${PARALLEL_PROCESSES} trials=${NUM_TRIALS}"
echo "  vllm_gpu=${VLLM_GPU} port=${VLM_PORT}"
echo ""

for mode in ${MODES}; do
  SERVE_PRESET="$(serve_preset_for_mode "${mode}")"
  EVAL_BACKEND="$(eval_backend_for_mode "${mode}")"
  STAMP="$(date +%Y%m%d_%H%M%S)"
  SERVE_LOG="${LOG_DIR}/serve_${EVAL_BACKEND}_${STAMP}.log"

  echo ""
  echo "##############################################"
  echo "# mode=${mode}  serve=${SERVE_PRESET}  eval=${EVAL_BACKEND}"
  echo "##############################################"

  cleanup_vllm
  sleep 2

  if [[ "${SKIP_SERVE}" != "1" ]]; then
    echo "Starting vLLM (${SERVE_PRESET}) on GPU ${VLLM_GPU} â†’ ${SERVE_LOG}"
    (
      export OPENPI_ROOT VLLM_GPU VLM_PORT
      # Dedicated GPU for the server; leave headroom defaults from serve script.
      bash "${SERVE_SH}" "${SERVE_PRESET}"
    ) >"${SERVE_LOG}" 2>&1 &
    VLLM_PID=$!
    echo "vLLM pid=${VLLM_PID}"
    wait_for_vllm
  else
    echo "SKIP_SERVE=1 â€” expecting existing server on :${VLM_PORT}"
    wait_for_vllm
  fi

  echo "Running easy-15 steer (backend=${EVAL_BACKEND})..."
  CUDA_VISIBLE_DEVICES="${POLICY_GPU}" \
    PARALLEL_PROCESSES="${PARALLEL_PROCESSES}" \
    NUM_TRIALS="${NUM_TRIALS}" \
    VLM_BACKEND="${EVAL_BACKEND}" \
    bash "${EVAL_SH}" steer

  echo "Finished mode=${mode}"
  if [[ "${SKIP_SERVE}" != "1" ]]; then
    cleanup_vllm
    sleep 3
  fi
done

echo ""
echo "=== All modes done: ${MODES} ==="
echo "Rollouts/logs: ${OPENPI_ROOT}/libero_evals_openpi/outputs/"
echo "vLLM serve logs: ${LOG_DIR}/"
