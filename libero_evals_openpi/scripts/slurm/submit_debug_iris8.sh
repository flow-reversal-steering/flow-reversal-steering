#!/bin/bash
# Submit IRIS iris8 (A4500) debug jobs for FRS smoke checks.
#
# From openpi repo root:
#   export GEMINI_API_KEY=...
#   bash libero_evals_openpi/scripts/slurm/submit_debug_iris8.sh
#
# Optional:
#   SKIP_VLM=1 SKIP_DSRL_EASY=1 SKIP_DSRL_HARD=1  # skip stages

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p logs

if [[ -z "${GEMINI_API_KEY:-}" ]]; then
  echo "GEMINI_API_KEY must be set before submitting." >&2
  exit 1
fi

export OPENPI_ROOT="${OPENPI_ROOT:-${REPO_ROOT}}"

SLURM_DIR="${REPO_ROOT}/libero_evals_openpi/scripts/slurm"

echo "Submitting IRIS iris8 (A4500) debug jobs from ${REPO_ROOT}"

if [[ "${SKIP_VLM:-0}" != "1" ]]; then
  jid=$(sbatch --parsable "${SLURM_DIR}/debug_vlm_iris8.sbatch")
  echo "  VLM debug      -> job ${jid}"
fi

if [[ "${SKIP_DSRL_EASY:-0}" != "1" ]]; then
  jid=$(sbatch --parsable "${SLURM_DIR}/debug_dsrl_easy_iris8.sbatch")
  echo "  DSRL easy dbg  -> job ${jid}"
fi

if [[ "${SKIP_DSRL_HARD:-0}" != "1" ]]; then
  jid=$(sbatch --parsable "${SLURM_DIR}/debug_dsrl_hard_iris8.sbatch")
  echo "  DSRL hard dbg  -> job ${jid}"
fi

echo "Done. Watch with: squeue -u \$USER   and   tail -f logs/frs_debug_*_<jid>.out"
