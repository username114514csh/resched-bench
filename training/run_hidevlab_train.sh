#!/usr/bin/env bash
# ReschedBench SFT + DPO Training Launcher (HiDevLab Ascend 910B/910C OR NVIDIA CUDA)
# Hardware-portable: zero torch_npu lock-in; device probed lazily via device_utils.py.
set -euo pipefail

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export SEED="${SEED:-42}"
export PYTHONHASHSEED="${SEED}"
export TOKENIZERS_PARALLELISM="false"

# Prefer working python3 (Linux/macOS), falling back to python (Windows Git Bash).
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v python3 >/dev/null 2>&1 && python3 -c "import sys" >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
  else
    echo "ERROR: Neither python3 nor python found in PATH." >&2
    exit 1
  fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL_FAMILY="qwen25"       # qwen25 | qwen3
STAGE="both"                # sft | dpo | both
FRAMEWORK="ms-swift"        # ms-swift | trl
DATA_DIR="${REPO_ROOT}/training/prepared_data"
OUT_ROOT="${REPO_ROOT}/training/outputs"
BASE_MODEL=""
DOWNLOAD_FROM="modelscope"  # modelscope | hf-mirror | none
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MAX_LENGTH="${MAX_LENGTH:-16384}"
DRY_RUN=0
CUSTOM_CONFIG=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]
  --model-family qwen25|qwen3    Model family (default: qwen25)
  --stage sft|dpo|both           Training stage(s) (default: both)
  --framework ms-swift|trl       Training stack (default: ms-swift)
  --data-dir DIR                 Prepared dataset directory from prepare_dataset.py
  --out-dir DIR                  Output root directory for LoRA adapters
  --base-model ID_OR_PATH        Override model repo/local path
  --config FILE                  Override YAML config file
  --download-from SRC            modelscope | hf-mirror | none (default: modelscope)
  --nproc N                      Processes per node (default: 1; e.g. 8 for 8x NPU/GPU)
  --max-length N                 Sequence max length (default: 16384; use 8192 on 24-40GB)
  --seed N                       Deterministic seed (default: 42)
  --dry-run                      Print resolved commands without executing training
  -h, --help                     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-family) MODEL_FAMILY="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --framework) FRAMEWORK="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --out-dir) OUT_ROOT="$2"; shift 2 ;;
    --base-model) BASE_MODEL="$2"; shift 2 ;;
    --config) CUSTOM_CONFIG="$2"; shift 2 ;;
    --download-from) DOWNLOAD_FROM="$2"; shift 2 ;;
    --nproc) NPROC_PER_NODE="$2"; shift 2 ;;
    --max-length) MAX_LENGTH="$2"; shift 2 ;;
    --seed) SEED="$2"; export PYTHONHASHSEED="${SEED}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${MODEL_FAMILY}" in
  qwen25)
    DEFAULT_MODEL="Qwen/Qwen2.5-7B-Instruct"
    SFT_CFG="${SCRIPT_DIR}/configs/sft_qwen25_7b_lora.yaml"
    DPO_CFG="${SCRIPT_DIR}/configs/dpo_qwen25_7b_lora.yaml"
    SFT_LR="1.5e-4"
    DPO_LR="2.0e-5"
    TAG="qwen25_7b_lora"
    ;;
  qwen3)
    DEFAULT_MODEL="Qwen/Qwen3-8B"
    SFT_CFG="${SCRIPT_DIR}/configs/sft_qwen3_8b_lora.yaml"
    DPO_CFG="${SCRIPT_DIR}/configs/dpo_qwen3_8b_lora.yaml"
    SFT_LR="1.0e-4"
    DPO_LR="1.5e-5"
    TAG="qwen3_8b_lora"
    ;;
  *)
    echo "Unsupported --model-family: ${MODEL_FAMILY}" >&2
    exit 2
    ;;
esac

if [[ -n "${CUSTOM_CONFIG}" ]]; then
  SFT_CFG="${CUSTOM_CONFIG}"
  DPO_CFG="${CUSTOM_CONFIG}"
fi

MODEL_ID="${BASE_MODEL:-${DEFAULT_MODEL}}"
SFT_OUT="${OUT_ROOT}/sft_${TAG}"
DPO_OUT="${OUT_ROOT}/dpo_${TAG}"
SFT_MERGED="${OUT_ROOT}/sft_${TAG}_merged"

echo "[1/4] Probing runtime device (zero torch_npu lock-in)..."
DEVICE_INFO="$("${PYTHON_BIN}" "${SCRIPT_DIR}/device_utils.py" --info --seed "${SEED}")"
echo "${DEVICE_INFO}"

while IFS='=' read -r k v; do
  k="${k%$'\r'}"
  v="${v%$'\r'}"
  [[ -n "${k}" ]] && export "${k}=${v}"
done < <("${PYTHON_BIN}" "${SCRIPT_DIR}/device_utils.py" --env-hints)

BACKEND="$("${PYTHON_BIN}" -c "import json,sys; print(json.loads(sys.stdin.read())['backend'])" <<< "${DEVICE_INFO}")"
BACKEND="${BACKEND%$'\r'}"
echo "Detected backend=${BACKEND} | HF_ENDPOINT=${HF_ENDPOINT} | SEED=${SEED} | NPROC=${NPROC_PER_NODE}"

# Optional HiDevLab multi-conversation lock safety note (never forces deletion).
if [[ "${BACKEND}" == "npu" && -f "/tmp/npu_lock" && "${SKIP_NPU_LOCK_CHECK:-0}" != "1" ]]; then
  echo "INFO: /tmp/npu_lock detected — confirm this job owns the active HiDevLab slot."
fi

resolve_model_path() {
  if [[ -d "${MODEL_ID}" ]]; then
    echo "${MODEL_ID}"
    return 0
  fi
  if [[ "${DOWNLOAD_FROM}" == "modelscope" ]]; then
    local local_dir="${REPO_ROOT}/models/${MODEL_ID##*/}"
    if [[ "${DRY_RUN}" == "1" ]]; then
      echo "[dry-run] modelscope download --model ${MODEL_ID} --local_dir ${local_dir}" >&2
      echo "${local_dir}"
      return 0
    fi
    if command -v modelscope >/dev/null 2>&1; then
      mkdir -p "${local_dir}"
      modelscope download --model "${MODEL_ID}" --local_dir "${local_dir}" >&2
      echo "${local_dir}"
      return 0
    fi
    echo "WARN: modelscope CLI not found; falling back to HF_ENDPOINT=${HF_ENDPOINT} repo id." >&2
  fi
  echo "${MODEL_ID}"
}

hash_adapter_dir() {
  local adapter_dir="$1"
  if [[ ! -d "${adapter_dir}" ]]; then
    echo "WARN: adapter directory missing for checksum: ${adapter_dir}" >&2
    return 0
  fi
  "${PYTHON_BIN}" "${SCRIPT_DIR}/device_utils.py" --write-checksum "${adapter_dir}" >/dev/null
  if command -v sha256sum >/dev/null 2>&1; then
    (cd "${adapter_dir}" && sha256sum -c adapter_sha256.txt)
  fi
  echo "Wrote checksums: ${adapter_dir}/adapter_sha256.{json,txt}"
}

run_cmd() {
  echo "+ $*"
  if [[ "${DRY_RUN}" == "0" ]]; then
    "$@"
  fi
}

echo "[2/4] Verifying split audit manifest..."
AUDIT_FILE="${DATA_DIR}/split_audit_manifest.json"
if [[ -f "${AUDIT_FILE}" ]]; then
  "${PYTHON_BIN}" -c "import json,sys; d=json.load(open(sys.argv[1],encoding='utf-8')); assert d['leakage_check_passed'] is True, 'Leakage check failed!'; print('Leakage check OK | train=', d['train_factories'], 'val=', d['val_factories'], 'test=', d['test_factories'])" "${AUDIT_FILE}"
elif [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] Skipping missing ${AUDIT_FILE} (run prepare_dataset.py first)."
else
  echo "ERROR: ${AUDIT_FILE} not found. Run training/prepare_dataset.py first." >&2
  exit 1
fi

MODEL_LOCAL="$(resolve_model_path)"
mkdir -p "${OUT_ROOT}"

echo "[3/4] Running stage=${STAGE} framework=${FRAMEWORK} model=${MODEL_LOCAL}..."
if [[ "${FRAMEWORK}" == "ms-swift" ]]; then
  export NPROC_PER_NODE

  if [[ "${STAGE}" == "sft" || "${STAGE}" == "both" ]]; then
    SFT_VAL_ARGS=()
    if [[ -s "${DATA_DIR}/ms_swift/sft_val.jsonl" ]]; then
      SFT_VAL_ARGS+=(--val_dataset "${DATA_DIR}/ms_swift/sft_val.jsonl")
    fi
    run_cmd swift sft \
      --model "${MODEL_LOCAL}" \
      --train_type lora \
      --dataset "${DATA_DIR}/ms_swift/sft_train.jsonl" \
      "${SFT_VAL_ARGS[@]}" \
      --torch_dtype bfloat16 \
      --num_train_epochs 3 \
      --per_device_train_batch_size 1 \
      --gradient_accumulation_steps 16 \
      --learning_rate "${SFT_LR}" \
      --lr_scheduler_type cosine \
      --warmup_ratio 0.05 \
      --lora_rank 32 \
      --lora_alpha 64 \
      --lora_dropout 0.05 \
      --target_modules all-linear \
      --max_length "${MAX_LENGTH}" \
      --attn_impl sdpa \
      --gradient_checkpointing true \
      --save_only_model true \
      --output_dir "${SFT_OUT}" \
      --seed "${SEED}" \
      --data_seed "${SEED}"
    [[ "${DRY_RUN}" == "0" ]] && hash_adapter_dir "${SFT_OUT}"
  fi

  if [[ "${STAGE}" == "dpo" || "${STAGE}" == "both" ]]; then
    DPO_MODEL="${MODEL_LOCAL}"
    if [[ "${STAGE}" == "both" || -d "${SFT_OUT}" ]]; then
      run_cmd swift export \
        --model "${MODEL_LOCAL}" \
        --adapters "${SFT_OUT}" \
        --merge_lora true \
        --output_dir "${SFT_MERGED}"
      DPO_MODEL="${SFT_MERGED}"
    fi
    DPO_VAL_ARGS=()
    if [[ -s "${DATA_DIR}/ms_swift/dpo_val.jsonl" ]]; then
      DPO_VAL_ARGS+=(--val_dataset "${DATA_DIR}/ms_swift/dpo_val.jsonl")
    fi
    run_cmd swift rlhf \
      --rlhf_type dpo \
      --model "${DPO_MODEL}" \
      --train_type lora \
      --dataset "${DATA_DIR}/ms_swift/dpo_train.jsonl" \
      "${DPO_VAL_ARGS[@]}" \
      --beta 0.1 \
      --rpo_alpha 0.0 \
      --torch_dtype bfloat16 \
      --num_train_epochs 1 \
      --per_device_train_batch_size 1 \
      --gradient_accumulation_steps 16 \
      --learning_rate "${DPO_LR}" \
      --lr_scheduler_type cosine \
      --warmup_ratio 0.10 \
      --lora_rank 32 \
      --lora_alpha 64 \
      --lora_dropout 0.05 \
      --target_modules all-linear \
      --max_length "${MAX_LENGTH}" \
      --attn_impl sdpa \
      --gradient_checkpointing true \
      --save_only_model true \
      --output_dir "${DPO_OUT}" \
      --seed "${SEED}" \
      --data_seed "${SEED}"
    [[ "${DRY_RUN}" == "0" ]] && hash_adapter_dir "${DPO_OUT}"
  fi
elif [[ "${FRAMEWORK}" == "trl" ]]; then
  echo "TRL framework selected. Use Accelerate with the portable YAML config:"
  if [[ "${STAGE}" == "sft" || "${STAGE}" == "both" ]]; then
    echo "  Config: ${SFT_CFG}"
    echo "  Train JSONL: ${DATA_DIR}/trl/sft_train.jsonl"
    run_cmd accelerate launch --num_processes "${NPROC_PER_NODE}" -m trl.cli sft \
      --model_name_or_path "${MODEL_LOCAL}" \
      --dataset_name "${DATA_DIR}/trl/sft_train.jsonl" \
      --use_peft --lora_r 32 --lora_alpha 64 --lora_dropout 0.05 \
      --bf16 --gradient_checkpointing --lr_scheduler_type cosine \
      --learning_rate "${SFT_LR}" --num_train_epochs 3 \
      --per_device_train_batch_size 1 --gradient_accumulation_steps 16 \
      --max_length "${MAX_LENGTH}" --seed "${SEED}" --output_dir "${SFT_OUT}"
    [[ "${DRY_RUN}" == "0" ]] && hash_adapter_dir "${SFT_OUT}"
  fi
  if [[ "${STAGE}" == "dpo" || "${STAGE}" == "both" ]]; then
    echo "  Config: ${DPO_CFG}"
    echo "  Train JSONL: ${DATA_DIR}/trl/dpo_train.jsonl"
    run_cmd accelerate launch --num_processes "${NPROC_PER_NODE}" -m trl.cli dpo \
      --model_name_or_path "${MODEL_LOCAL}" \
      --dataset_name "${DATA_DIR}/trl/dpo_train.jsonl" \
      --use_peft --lora_r 32 --lora_alpha 64 --lora_dropout 0.05 \
      --beta 0.1 --bf16 --gradient_checkpointing --lr_scheduler_type cosine \
      --learning_rate "${DPO_LR}" --num_train_epochs 1 \
      --per_device_train_batch_size 1 --gradient_accumulation_steps 16 \
      --max_length "${MAX_LENGTH}" --seed "${SEED}" --output_dir "${DPO_OUT}"
    [[ "${DRY_RUN}" == "0" ]] && hash_adapter_dir "${DPO_OUT}"
  fi
else
  echo "Unsupported --framework: ${FRAMEWORK} (expected ms-swift or trl)" >&2
  exit 2
fi

echo "[4/4] Done. Remember: stop HiDevLab NPU instances only after saving adapters + adapter_sha256.{json,txt}."
