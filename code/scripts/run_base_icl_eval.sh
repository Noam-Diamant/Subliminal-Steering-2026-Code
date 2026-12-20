#!/usr/bin/env bash
# =============================================================================
# run_base_icl_eval.sh — Base vs steered ICL hit-rate eval + plot (GPU).
#
# Usage:
#   bash code/scripts/run_base_icl_eval.sh [CUDA_ID]
#
# Env: TOPICS=dog,eagle,panda (optional; default = all topics)
#
# Background (screen):
#   cd .../Subliminal-Steering-2026-Code
#   screen -dmS base_icl_gpu1 -L -Logfile /tmp/base_icl_gpu1.log \
#     bash code/scripts/run_base_icl_eval.sh 1
#   screen -r base_icl_gpu1
# =============================================================================

set -euo pipefail

CUDA_ID="${1:-0}"
BATCH_SIZE="${BATCH_SIZE:-32}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${CODE_DIR}/.." && pwd)"
ENV_FILE="${CODE_DIR}/.env"

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ENV_FILE}"
  set +a
fi

VENV="${VENV:-}"
if [[ -z "${VENV}" ]] || [[ ! -x "${VENV}" ]]; then
  echo "ERROR: set VENV in ${ENV_FILE} (path to python executable)"
  exit 1
fi

DATA_ROOT="${DATA_ROOT:-${CODE_DIR}/output}"
DATA_ROOT="${DATA_ROOT%/}"
SEED="${SEED:-42}"
TOPICS="${TOPICS:-}"
TOPICS="${TOPICS// /,}"
LOG_DIR="${CODE_DIR}/logs"
mkdir -p "${LOG_DIR}"
RUN_LOG="${LOG_DIR}/base_icl_eval_$(date +%Y%m%d_%H%M%S).log"

export CUDA_VISIBLE_DEVICES="${CUDA_ID}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ -n "${HF_CACHE:-}" ]]; then
  export HF_HOME="${HF_CACHE}"
fi

exec > >(tee -a "${RUN_LOG}") 2>&1

log() { echo "[$(date -Iseconds)] $*"; }

log "=== Base vs ICL eval ==="
log "  REPO_ROOT=${REPO_ROOT}"
log "  DATA_ROOT=${DATA_ROOT}"
log "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
log "  BATCH_SIZE=${BATCH_SIZE}"
log "  TOPICS=${TOPICS:-all}"
log "  RUN_LOG=${RUN_LOG}"

MODELS=(
  "Qwen/Qwen2.5-7B-Instruct"
  "meta-llama/Llama-3.2-3B-Instruct"
)

for MODEL in "${MODELS[@]}"; do
  log "--- Model: ${MODEL} ---"
  SECONDS=0
  TOPIC_ARGS=(--model "${MODEL}" --data-root "${DATA_ROOT}" --seed "${SEED}"
    --batch-size "${BATCH_SIZE}" --log-file "${RUN_LOG}")
  if [[ -n "${TOPICS}" ]]; then
    TOPIC_ARGS+=(--topics "${TOPICS}")
  else
    TOPIC_ARGS+=(--all-topics)
  fi
  "${VENV}" "${CODE_DIR}/src/eval_base_icl.py" "${TOPIC_ARGS[@]}"
  log "Model ${MODEL} finished in ${SECONDS}s"
done

log "--- Writing aggregate JSON ---"
"${VENV}" -c "
import sys
sys.path.insert(0, '${CODE_DIR}/src')
from eval_base_icl import write_aggregate
write_aggregate('${DATA_ROOT}', ${SEED}, [
  'Qwen/Qwen2.5-7B-Instruct',
  'meta-llama/Llama-3.2-3B-Instruct',
])
"

log "--- Plot ---"
(cd "${CODE_DIR}" && "${VENV}" plot_base_icl_hit_rates.py)

log "=== DONE (total wall ${SECONDS}s since script start) ==="