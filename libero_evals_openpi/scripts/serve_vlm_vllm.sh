#!/usr/bin/env bash
# Serve a local OpenAI-compatible VLM on one GPU (default GPU 1) for FRS steering.
#
# Usage:
#   bash libero_evals_openpi/scripts/serve_vlm_vllm.sh qwen3_vl_8b
#   bash libero_evals_openpi/scripts/serve_vlm_vllm.sh cosmos_reason2_8b
#   bash libero_evals_openpi/scripts/serve_vlm_vllm.sh cosmos3
#   VLLM_GPU=1 VLM_PORT=8000 bash libero_evals_openpi/scripts/serve_vlm_vllm.sh cosmos3
#
# cosmos3 serves the Reasoner tower of nvidia/Cosmos3-Nano only (not the full
# omni generator). Needs in ${OPENPI_ROOT}/uv_vllm:
#   - vllm>=0.23.0 (native Cosmos3 Reasoner), and
#   - transformers>=5.11.0  (recognizes model_type cosmos3_omni)
# Upgrade Transformers even if vLLM is already new:
#   cd ${OPENPI_ROOT}/uv_vllm && uv pip install -U "transformers>=5.11.0"
# Older recipe (pre-0.23):
#   uv pip install "vllm==0.21.0" \
#     "vllm-cosmos3 @ git+https://github.com/NVIDIA/cosmos-framework.git#subdirectory=packages/vllm-cosmos3"
#   COSMOS3_HF_ARCH=Cosmos3ReasonerForConditionalGeneration bash ... serve_vlm_vllm.sh cosmos3
#
# Expects a uv project with vLLM at ${OPENPI_ROOT}/uv_vllm (same as dsrl_pi0 helpers).
# If missing, install vLLM in that env, or override with: VLLM_CMD="vllm serve ..."
set -euo pipefail

PRESET="${1:-qwen3_vl_8b}"
OPENPI_ROOT="${OPENPI_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
VLLM_GPU="${VLLM_GPU:-1}"
VLM_PORT="${VLM_PORT:-8000}"
# Optional user override; per-preset defaults applied below.
USER_MAX_MODEL_LEN="${MAX_MODEL_LEN:-}"
# Fraction of *free* device memory vLLM may claim. Lower if the GPU is shared
# (e.g. policy already resident): GPU_MEMORY_UTILIZATION=0.40
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"

# Extra vLLM CLI args filled per preset.
EXTRA_ARGS=()

case "${PRESET}" in
  qwen3_vl_8b|qwen)
    VLM_MODEL="${VLM_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
    MAX_MODEL_LEN="${USER_MAX_MODEL_LEN:-8192}"
    EXTRA_ARGS+=(--limit-mm-per-prompt '{"image":2,"video":0}')
    ;;
  cosmos_reason2_8b|cosmos)
    VLM_MODEL="${VLM_MODEL:-nvidia/Cosmos-Reason2-8B}"
    MAX_MODEL_LEN="${USER_MAX_MODEL_LEN:-8192}"
    EXTRA_ARGS+=(--limit-mm-per-prompt '{"image":2,"video":0}')
    ;;
  cosmos3|cosmos3_nano|cosmos3_nano_reasoner)
    # Reasoner-only (~16–17 GB). Needs transformers>=5.11.0 in uv_vllm
    # (cosmos3_omni). vLLM>=0.23 has native Cosmos3 Reasoner support; older
    # recipes used Cosmos3ReasonerForConditionalGeneration + vllm-cosmos3.
    VLM_MODEL="${VLM_MODEL:-nvidia/Cosmos3-Nano}"
    MAX_MODEL_LEN="${USER_MAX_MODEL_LEN:-16384}"
    # Override arch if set; empty COSMOS3_HF_ARCH skips --hf-overrides (vLLM 0.23+).
    COSMOS3_HF_ARCH="${COSMOS3_HF_ARCH:-Cosmos3ForConditionalGeneration}"
    EXTRA_ARGS+=(
      --tensor-parallel-size 1
      --mm-encoder-tp-mode data
      --async-scheduling
      --allowed-local-media-path /
      --media-io-kwargs '{"video": {"num_frames": -1}}'
    )
    if [[ -n "${COSMOS3_HF_ARCH}" ]]; then
      EXTRA_ARGS+=(--hf-overrides "{\"architectures\": [\"${COSMOS3_HF_ARCH}\"]}")
    fi
    ;;
  *)
    echo "Unknown preset '${PRESET}'. Use: qwen3_vl_8b | cosmos_reason2_8b | cosmos3" >&2
    echo "Or set VLM_MODEL=... and pass any label." >&2
    if [[ -z "${VLM_MODEL:-}" ]]; then
      exit 1
    fi
    MAX_MODEL_LEN="${USER_MAX_MODEL_LEN:-8192}"
    EXTRA_ARGS+=(--limit-mm-per-prompt '{"image":2,"video":0}')
    ;;
esac

echo "Serving ${VLM_MODEL} on GPU ${VLLM_GPU} port ${VLM_PORT} (mem_util=${GPU_MEMORY_UTILIZATION})"
echo "Preset=${PRESET}  Point libero_evals_openpi at: http://127.0.0.1:${VLM_PORT}/v1"
if [[ "${PRESET}" == cosmos3 || "${PRESET}" == cosmos3_nano || "${PRESET}" == cosmos3_nano_reasoner ]]; then
  echo "Mode: Cosmos3-Nano Reasoner only (Cosmos3ReasonerForConditionalGeneration)"
fi

if [[ -n "${VLLM_CMD:-}" ]]; then
  eval "${VLLM_CMD}"
  exit 0
fi

if [[ -d "${OPENPI_ROOT}/uv_vllm" ]]; then
  cd "${OPENPI_ROOT}/uv_vllm"
  exec env CUDA_VISIBLE_DEVICES="${VLLM_GPU}" uv run vllm serve "${VLM_MODEL}" \
    --host 0.0.0.0 \
    --port "${VLM_PORT}" \
    --trust-remote-code \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    "${EXTRA_ARGS[@]}"
fi

echo "ERROR: ${OPENPI_ROOT}/uv_vllm not found and VLLM_CMD unset." >&2
echo "Create a uv env with vLLM there, or run e.g.:" >&2
echo "  CUDA_VISIBLE_DEVICES=${VLLM_GPU} vllm serve ${VLM_MODEL} --port ${VLM_PORT} \\" >&2
echo "    --hf-overrides '{\"architectures\": [\"Cosmos3ReasonerForConditionalGeneration\"]}' \\" >&2
echo "    --mm-encoder-tp-mode data --async-scheduling" >&2
exit 1
