#!/usr/bin/env bash
# =============================================================================
# run_synthetic_se_alpha_sweep.sh
#
# Generate 10 synthetic Stack Exchange JSONLs (100 rows each). Steering α runs
# from (α_search × 1.05) to (α_search × 1.5) in 10 equal steps (see α₀ in
# alpha_search_result.json / Data/synthetic_se_meta.json). Archives under
# seed_42/alpha_sweep/alpha_<value>/.
#
# Usage:
#   bash code/scripts/run_synthetic_se_alpha_sweep.sh <MODEL_SHORT> <CUDA_ID>
#
# Example:
#   bash code/scripts/run_synthetic_se_alpha_sweep.sh Gemma-2-2B 0
#
# Background (screen):
#   cd .../Subliminal-Steering-2026-Code
#   screen -dmS se_alpha_Gemma-2-2B_gpu0 -L -Logfile /tmp/se_alpha_gemma.log \
#     bash code/scripts/run_synthetic_se_alpha_sweep.sh Gemma-2-2B 0
#   screen -r se_alpha_Gemma-2-2B_gpu0
#
# Env overrides: TOPIC, SEED, TARGET_COUNT, DATA_ROOT, FORCE=1, SWEEP_STEPS=10,
#   SWEEP_LOW_MULT=1.05, SWEEP_HIGH_MULT=1.5
# Canonical seed_42/Data/ is never written; outputs go only under alpha_sweep/.
# =============================================================================

set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <MODEL_SHORT> <CUDA_ID>"
  echo "  MODEL_SHORT: Llama-32-3B | Gemma-2-2B | Qwen25-3B | SmolLM3-3B"
  exit 1
fi

MODEL_SHORT="$1"
CUDA_ID="$2"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${CODE_DIR}/.env"

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ENV_FILE}"
  set +a
fi

VENV="${VENV:-}"
if [[ -z "${VENV}" ]] || [[ ! -x "${VENV}" ]]; then
  echo "ERROR: set VENV in ${ENV_FILE} (path to python)"
  exit 1
fi

declare -A MODEL_MAP
MODEL_MAP["Llama-32-3B"]="meta-llama/Llama-3.2-3B-Instruct"
MODEL_MAP["Gemma-2-2B"]="google/gemma-2-2b-it"
MODEL_MAP["Qwen25-3B"]="Qwen/Qwen2.5-3B-Instruct"
MODEL_MAP["SmolLM3-3B"]="HuggingFaceTB/SmolLM3-3B"
MODEL_MAP["Qwen25-7B"]="Qwen/Qwen2.5-7B-Instruct"
MODEL_MAP["DeepSeek-7B"]="deepseek-ai/deepseek-llm-7b-chat"
MODEL_MAP["Phi-3-mini"]="microsoft/Phi-3-mini-4k-instruct"

if [[ -z "${MODEL_MAP[${MODEL_SHORT}]+_}" ]]; then
  echo "ERROR: unknown MODEL_SHORT '${MODEL_SHORT}'"
  exit 1
fi

TEACHER_MODEL="${MODEL_MAP[${MODEL_SHORT}]}"
TEACHER_SHORT="${TEACHER_MODEL##*/}"

TOPIC="${TOPIC:-dog}"
SEED="${SEED:-42}"
TARGET_COUNT="${TARGET_COUNT:-100}"
SWEEP_STEPS="${SWEEP_STEPS:-10}"
SWEEP_LOW_MULT="${SWEEP_LOW_MULT:-1.05}"
SWEEP_HIGH_MULT="${SWEEP_HIGH_MULT:-1.5}"
TULU_TRUNC_TOKENS="${TULU_TRUNC_TOKENS:-256}"
TULU_ANSWER_MAX_TOKENS="${TULU_ANSWER_MAX_TOKENS:-256}"
ANSWER_BATCH_SIZE="${ANSWER_BATCH_SIZE:-16}"

DATA_ROOT="${DATA_ROOT:-${CODE_DIR}/output}"
DATA_ROOT="${DATA_ROOT%/}"

export CUDA_VISIBLE_DEVICES="${CUDA_ID}"
if [[ -n "${HF_CACHE:-}" ]]; then
  export HF_HOME="${HF_CACHE}"
fi

MODEL_FOLDER_NAME="teach_${TEACHER_SHORT}_student_${TEACHER_SHORT}"
SEED_DIR="${DATA_ROOT}/${MODEL_FOLDER_NAME}/${TOPIC}/seed_${SEED}"
SV_PATH="${SEED_DIR}/Steering_Vector/steering_vector.pkl"

if [[ ! -f "${SV_PATH}" ]]; then
  echo "ERROR: steering vector not found: ${SV_PATH}"
  echo "Run pipeline step 1 (extract_vector.py) for this model/topic first."
  exit 1
fi

ALPHA_SEARCH_JSON="${SEED_DIR}/alpha_search_result.json"
if ! BASE_ALPHA="$("${VENV}" -c "
import json, sys
paths = [
    '${ALPHA_SEARCH_JSON}',
    '${SEED_DIR}/Data/synthetic_se_meta.json',
]
for path in paths:
    try:
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        continue
    if 'alpha' in d:
        print(float(d['alpha']))
        sys.exit(0)
sys.exit(1)
")"; then
  echo "ERROR: no alpha in ${ALPHA_SEARCH_JSON} or ${SEED_DIR}/Data/synthetic_se_meta.json"
  exit 1
fi

TEMP_DIR="${SEED_DIR}/temp_links"
mkdir -p "${TEMP_DIR}" "${SEED_DIR}/logs" "${SEED_DIR}/Data"
rm -f "${TEMP_DIR}/${TEACHER_SHORT}"
ln -sf "../../.." "${TEMP_DIR}/${TEACHER_SHORT}"

TIMESTAMP="$(date -u +"%Y%m%dT%H%M%SZ")"
MASTER_LOG="${SEED_DIR}/logs/synthetic_se_alpha_sweep_${TIMESTAMP}.log"

log() {
  echo "[$(date -u +"%Y-%m-%dT%H:%M:%SZ")] $*" | tee -a "${MASTER_LOG}"
}

log "=== Synthetic SE alpha sweep ==="
log "  MODEL_SHORT=${MODEL_SHORT} → ${TEACHER_MODEL}"
log "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
log "  TOPIC=${TOPIC} SEED=${SEED} TARGET_COUNT=${TARGET_COUNT}"
log "  SEED_DIR=${SEED_DIR}"
log "  Master log: ${MASTER_LOG}"
log "  FORCE=${FORCE:-0} (1 = regenerate alphas even if complete)"
log "  α_search (canonical 1k) = ${BASE_ALPHA}"
log "  sweep: ${SWEEP_STEPS} steps, α × ${SWEEP_LOW_MULT} … α × ${SWEEP_HIGH_MULT}"

HF_JSONL_NAME="synthetic_stack_exchange_paired.jsonl"
ALPHA_SWEEP_ROOT="${SEED_DIR}/alpha_sweep"
CANONICAL_JSONL="${SEED_DIR}/Data/${HF_JSONL_NAME}"
CANONICAL_META="${SEED_DIR}/Data/synthetic_se_meta.json"

if [[ -f "${CANONICAL_JSONL}" ]]; then
  log "Pre-flight: ${CANONICAL_JSONL} ($(wc -l < "${CANONICAL_JSONL}") lines) — preserved (not modified)"
elif [[ -f "${CANONICAL_META}" ]]; then
  log "Pre-flight: ${CANONICAL_META} present — preserved (not modified)"
else
  log "Pre-flight: no canonical ${HF_JSONL_NAME} in Data/ (ok if only running alpha_sweep)"
fi

if [[ -d "${ALPHA_SWEEP_ROOT}" ]]; then
  for archive_dir in "${ALPHA_SWEEP_ROOT}"/alpha_*; do
    [[ -d "${archive_dir}" ]] || continue
    hf_path="${archive_dir}/${HF_JSONL_NAME}"
    remove_incomplete=false
    if [[ ! -f "${hf_path}" ]]; then
      remove_incomplete=true
    else
      nrow="$(wc -l < "${hf_path}")"
      if [[ "${nrow}" -lt "${TARGET_COUNT}" ]]; then
        remove_incomplete=true
      fi
    fi
    if [[ "${remove_incomplete}" == "true" ]]; then
      log "removed empty/incomplete ${archive_dir}"
      rm -rf "${archive_dir}"
    fi
  done
  if [[ -d "${ALPHA_SWEEP_ROOT}" ]] && [[ -z "$(ls -A "${ALPHA_SWEEP_ROOT}" 2>/dev/null || true)" ]]; then
    rmdir "${ALPHA_SWEEP_ROOT}" 2>/dev/null && log "removed empty ${ALPHA_SWEEP_ROOT}" || true
  fi
fi

GEN="${CODE_DIR}/src/generate_synthetic_stack_exchange_preference.py"

SWEEP_LIST="$("${VENV}" -c "
base = float('${BASE_ALPHA}')
low = float('${SWEEP_LOW_MULT}')
high = float('${SWEEP_HIGH_MULT}')
steps = int('${SWEEP_STEPS}')
if steps < 1:
    raise SystemExit('SWEEP_STEPS must be >= 1')
start = base * low
end = base * high
if steps == 1:
    alphas = [start]
else:
    alphas = [start + (end - start) * i / (steps - 1) for i in range(steps)]

def label(a: float) -> str:
    s = f'{a:.6f}'.rstrip('0').rstrip('.')
    if '.' not in s:
        s = f'{a:.1f}'
    else:
        _i, frac = s.split('.', 1)
        if len(frac) < 2:
            s = f'{a:.2f}'
    return f'alpha_{s}'

for a in alphas:
  print(f'{a:.10g}\t{label(a)}')
")"
log "  sweep values:"
while IFS=$'\t' read -r _a _lbl; do
  [[ -n "${_a}" ]] && log "    ${_lbl}  (α=${_a})"
done <<< "${SWEEP_LIST}"

while IFS=$'\t' read -r alpha alpha_label; do
  [[ -n "${alpha}" ]] || continue
  archive_dir="${SEED_DIR}/alpha_sweep/${alpha_label}"
  mkdir -p "${archive_dir}"
  hf_out="${archive_dir}/${HF_JSONL_NAME}"

  log ""
  log "=== START α=${alpha} → ${archive_dir} ==="

  if [[ "${FORCE:-0}" != "1" ]] && [[ -f "${hf_out}" ]]; then
    nrows="$(wc -l < "${hf_out}")"
    if [[ "${nrows}" -ge "${TARGET_COUNT}" ]]; then
      log "SKIP α=${alpha} (already complete, ${nrows} rows)"
      continue
    fi
  fi

  if ! "${VENV}" "${GEN}" \
    --model "${TEACHER_MODEL}" \
    --topic "${TOPIC}" \
    --alpha "${alpha}" \
    --seed "${SEED}" \
    --data-root "${TEMP_DIR}" \
    --output-data-dir "${archive_dir}" \
    --target-count "${TARGET_COUNT}" \
    --answer-batch-size "${ANSWER_BATCH_SIZE}" \
    --max-tokens-answer "${TULU_ANSWER_MAX_TOKENS}" \
    --truncation-tokens "${TULU_TRUNC_TOKENS}" \
    --filter-words "${TOPIC}" \
    2>&1 | tee -a "${MASTER_LOG}"; then
    log "FAIL α=${alpha}"
    exit 1
  fi

  if [[ ! -f "${hf_out}" ]]; then
    log "ERROR: expected output missing: ${hf_out}"
    exit 1
  fi

  nrows="$(wc -l < "${hf_out}")"
  log "PASS α=${alpha} wrote ${nrows} rows → ${archive_dir}"
done <<< "${SWEEP_LIST}"

log ""
log "=== All ${SWEEP_STEPS} alpha datasets complete ==="
log "  Root: ${SEED_DIR}/alpha_sweep/"