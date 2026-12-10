#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

CONDA_ROOT="${CONDA_ROOT:-${HOME}/miniconda3}"
CONDA_ENV="${CONDA_ENV:-cometkv}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
REASONING_DATA_DIR="${REASONING_DATA_DIR:-${DATA_ROOT}/reasoning}"
GPU_ID="${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"
DEVICE="${DEVICE:-cuda:0}"

MODEL_NAME="${MODEL_NAME:-r1-llama}"
MODEL_PATH="${MODEL_PATH:-}"
MODEL_TAG="${MODEL_TAG:-}"
ATTN_TYPE="${ATTN_TYPE:-CometKV}"
BUDGET="${BUDGET:-0.02}"
# native: index the prompt at prefill and seal every 128 generated tokens into a block (default).
# paper:  the paper's shared protocol (full attention until 1024 tokens, then 1024-token blocks).
INDEX_MODE="${INDEX_MODE:-native}"
INDEX_START_LENGTH="${INDEX_START_LENGTH:-}"
INDEX_UPDATE_INTERVAL="${INDEX_UPDATE_INTERVAL:-}"
DATASETS="${DATASETS:-aime26 gpqa}"
SAMPLES="${SAMPLES:-8}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32768}"
MAX_QUESTIONS="${MAX_QUESTIONS:--1}"
SEED="${SEED:-2025}"
USE_CUDA_GRAPH="${USE_CUDA_GRAPH:-1}"
RUN_NAME="${RUN_NAME:-}"
DRY_RUN="${DRY_RUN:-0}"

usage() {
  cat <<'USAGE'
Usage: bash scripts/run_reasoning.sh

Environment overrides:
  MODEL_NAME=r1-llama|r1-qwen MODEL_PATH=/path/to/model GPU_ID=0
  INDEX_MODE=native|paper DATASETS="aime26 gpqa" SAMPLES=8 MAX_NEW_TOKENS=32768
  ATTN_TYPE=CometKV|Full_Flash_Attn BUDGET=0.02 MAX_QUESTIONS=-1 DATA_ROOT=/path/to/data
  DRY_RUN=1 CONDA_ENV=cometkv
Prepare the data first: python benchmark/reasoning/prepare_data.py --output_dir $DATA_ROOT/reasoning
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --model-name|--model) MODEL_NAME="$2"; shift 2 ;;
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --index-mode) INDEX_MODE="$2"; shift 2 ;;
    --datasets) DATASETS="$2"; shift 2 ;;
    --gpu) GPU_ID="$2"; CUDA_VISIBLE_DEVICES="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

is_truthy() {
  case "${1,,}" in 1|true|yes|on) return 0 ;; *) return 1 ;; esac
}

case "${MODEL_NAME,,}" in
  r1-llama|r1-llama-8b|deepseek-r1-distill-llama-8b)
    MODEL_TAG="${MODEL_TAG:-DeepSeek-R1-Distill-Llama-8B}"
    MODEL_PATH="${MODEL_PATH:-deepseek-ai/DeepSeek-R1-Distill-Llama-8B}"
    ;;
  r1-qwen|r1-qwen-7b|deepseek-r1-distill-qwen-7b)
    MODEL_TAG="${MODEL_TAG:-DeepSeek-R1-Distill-Qwen-7B}"
    MODEL_PATH="${MODEL_PATH:-deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}"
    ;;
  *) echo "Unsupported MODEL_NAME=${MODEL_NAME}" >&2; exit 2 ;;
esac

case "${INDEX_MODE}" in
  native) INDEX_START_LENGTH="${INDEX_START_LENGTH:-0}"; INDEX_UPDATE_INTERVAL="${INDEX_UPDATE_INTERVAL:-128}" ;;
  paper) INDEX_START_LENGTH="${INDEX_START_LENGTH:-1024}"; INDEX_UPDATE_INTERVAL="${INDEX_UPDATE_INTERVAL:-1024}" ;;
  *) echo "INDEX_MODE must be native or paper" >&2; exit 2 ;;
esac

RUN_NAME="${RUN_NAME:-budget${BUDGET}_${ATTN_TYPE}_${INDEX_MODE}_start${INDEX_START_LENGTH}_block${INDEX_UPDATE_INTERVAL}}"
RUN_DIR="${REPO_ROOT}/results/reasoning/${MODEL_TAG}/${RUN_NAME}"
GRAPH_FLAG="--use_cuda_graph"
is_truthy "${USE_CUDA_GRAPH}" || GRAPH_FLAG="--no-use_cuda_graph"

activate_conda() {
  if is_truthy "${DRY_RUN}" || [[ -z "${CONDA_ENV}" || "${CONDA_DEFAULT_ENV:-}" == "${CONDA_ENV}" ]]; then
    return
  fi
  if [[ -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    source "${CONDA_ROOT}/etc/profile.d/conda.sh"
  elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
  else
    echo "Cannot find conda. Set CONDA_ROOT or activate ${CONDA_ENV} manually." >&2
    exit 1
  fi
  conda activate "${CONDA_ENV}"
}

run_or_echo() {
  printf '%q ' "$@"; printf '\n'
  if ! is_truthy "${DRY_RUN}"; then
    "$@"
  fi
}

activate_conda
export CUDA_VISIBLE_DEVICES DATA_ROOT
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/library/cometkv${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false COMETKV_EVENT_PROFILE=0

declare -A DATA_FILES=([aime26]=aime26.jsonl [gpqa]=gpqa_diamond_seed42_n30.jsonl)
for DATASET in ${DATASETS}; do
  [[ -n "${DATA_FILES[${DATASET}]:-}" ]] || { echo "Unknown dataset ${DATASET}" >&2; exit 2; }
  OUT="${RUN_DIR}/${DATASET}"
  is_truthy "${DRY_RUN}" || mkdir -p "${OUT}"
  run_or_echo python -u benchmark/reasoning/pred.py \
    --model_path "${MODEL_PATH}" \
    --dataset "${DATASET}" \
    --data_path "${REASONING_DATA_DIR}/${DATA_FILES[${DATASET}]}" \
    --output_dir "${OUT}" \
    --attn_type "${ATTN_TYPE}" \
    --retrieval_budget "${BUDGET}" \
    --index_start_length "${INDEX_START_LENGTH}" \
    --index_update_interval "${INDEX_UPDATE_INTERVAL}" \
    --samples "${SAMPLES}" \
    --batch_size "${BATCH_SIZE}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --max_questions "${MAX_QUESTIONS}" \
    --seed "${SEED}" \
    --device "${DEVICE}" \
    "${GRAPH_FLAG}"
done
run_or_echo python benchmark/reasoning/eval.py $(for d in ${DATASETS}; do printf '%s ' "${RUN_DIR}/${d}"; done) --k "${SAMPLES}"
echo "[INFO] Reasoning results: ${RUN_DIR}"
