#!/usr/bin/env bash
# ReschedBench Cross-Hardware Evaluation Script (NVIDIA CUDA / vLLM OpenAI server)
# Verifies Ascend-trained LoRA adapter SHA-256 checksums before evaluation.
# Zero torch_npu lock-in.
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

ADAPTER_DIR=""
MODEL_ID="Qwen/Qwen2.5-7B-Instruct"
LABEL="lora_model"
BASE_URL=""
PORT="${PORT:-8000}"
# NOTE: --tasks-root defaults to tasks_v03 (24 tasks: 16 train / 4 val / 4 test).
# For strict unseen-factory evaluation (val+test only, 15 tasks), use:
#   python training/npu_local_eval.py --manifest training/unified_18factory_split_manifest.json --splits val,test --device cuda
TASKS_ROOT="${REPO_ROOT}/tasks_v03"
OUT_DIR="${REPO_ROOT}/training/eval_outputs"
MAX_STEPS="${MAX_STEPS:-20}"
BASE_JSON=""
SFT_JSON=""
LAUNCH_VLLM=0
DRY_RUN=0
SERVED_NAME="resched-eval"

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]
  --adapter-dir DIR      LoRA adapter directory to verify checksum & evaluate
  --model ID_OR_PATH     Base model repo/local path (default: Qwen/Qwen2.5-7B-Instruct)
  --label NAME           Output leaderboard filename stem (default: lora_model)
  --base-url URL         Existing OpenAI-compatible endpoint (e.g. http://127.0.0.1:8000/v1)
  --launch-vllm          Start local vLLM OpenAI server on CUDA with LoRA adapter
  --port PORT            vLLM port when --launch-vllm is set (default: 8000)
  --tasks-root DIR       Task suite directory (default: tasks_v03)
  --out-dir DIR          Evaluation output directory (default: training/eval_outputs)
  --max-steps N          Max turns per episode (default: 20)
  --base-json FILE       Optional base leaderboard JSON to auto-run eval_gain_report.py
  --sft-json FILE        Optional SFT leaderboard JSON for Base vs SFT vs DPO matrix
  --seed N               Deterministic seed (default: 42)
  --dry-run              Verify environment/checksums and print commands without serving
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --adapter-dir) ADAPTER_DIR="$2"; shift 2 ;;
    --model) MODEL_ID="$2"; shift 2 ;;
    --label) LABEL="$2"; shift 2 ;;
    --base-url) BASE_URL="$2"; shift 2 ;;
    --launch-vllm) LAUNCH_VLLM=1; shift ;;
    --port) PORT="$2"; shift 2 ;;
    --tasks-root) TASKS_ROOT="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --base-json) BASE_JSON="$2"; shift 2 ;;
    --sft-json) SFT_JSON="$2"; shift 2 ;;
    --seed) SEED="$2"; export PYTHONHASHSEED="${SEED}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

echo "[1/4] Checking hardware portability (no torch_npu required)..."
DEVICE_INFO="$("${PYTHON_BIN}" "${SCRIPT_DIR}/device_utils.py" --info --seed "${SEED}")"
echo "${DEVICE_INFO}"
BACKEND="$("${PYTHON_BIN}" -c "import json,sys; print(json.loads(sys.stdin.read())['backend'])" <<< "${DEVICE_INFO}")"
BACKEND="${BACKEND%$'\r'}"
echo "Active backend=${BACKEND} | HF_ENDPOINT=${HF_ENDPOINT} | SEED=${SEED}"

if [[ -n "${ADAPTER_DIR}" ]]; then
  echo "[2/4] Verifying LoRA adapter SHA-256 integrity..."
  if [[ -f "${ADAPTER_DIR}/adapter_sha256.txt" ]] && command -v sha256sum >/dev/null 2>&1; then
    (cd "${ADAPTER_DIR}" && sha256sum -c adapter_sha256.txt)
  fi
  "${PYTHON_BIN}" "${SCRIPT_DIR}/device_utils.py" --verify-checksum "${ADAPTER_DIR}"
else
  echo "[2/4] No --adapter-dir specified (evaluating base model ${MODEL_ID})."
fi

mkdir -p "${OUT_DIR}"
VLLM_PID=""
cleanup() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" >/dev/null 2>&1; then
    kill "${VLLM_PID}" || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

EVAL_URL="${BASE_URL}"
if [[ "${LAUNCH_VLLM}" == "1" ]]; then
  EVAL_URL="http://127.0.0.1:${PORT}/v1"
  VLLM_CMD=(
    "${PYTHON_BIN}" -m vllm.entrypoints.openai.api_server
    --model "${MODEL_ID}"
    --served-model-name "${SERVED_NAME}"
    --port "${PORT}"
    --dtype bfloat16
    --seed "${SEED}"
    --max-model-len 16384
  )
  if [[ -n "${ADAPTER_DIR}" ]]; then
    VLLM_CMD+=(--enable-lora --lora-modules "${LABEL}=${ADAPTER_DIR}" --max-lora-rank 64)
    SERVED_NAME="${LABEL}"
  fi
  echo "+ ${VLLM_CMD[*]}"
  if [[ "${DRY_RUN}" == "0" ]]; then
    "${VLLM_CMD[@]}" > "${OUT_DIR}/vllm_${LABEL}.log" 2>&1 &
    VLLM_PID=$!
    echo "Waiting for vLLM server (pid=${VLLM_PID}) at ${EVAL_URL}/models ..."
    for _ in $(seq 1 90); do
      if curl -sf "${EVAL_URL}/models" >/dev/null 2>&1; then
        break
      fi
      sleep 2
    done
    curl -sf "${EVAL_URL}/models" >/dev/null
  fi
fi

if [[ -z "${EVAL_URL}" ]]; then
  if [[ "${DRY_RUN}" == "1" ]]; then
    EVAL_URL="http://127.0.0.1:${PORT}/v1"
  else
    echo "ERROR: Pass --base-url URL or --launch-vllm." >&2
    exit 2
  fi
fi

MODEL_FOR_BENCH="${LABEL}"
if [[ -z "${ADAPTER_DIR}" && "${LAUNCH_VLLM}" == "1" ]]; then
  MODEL_FOR_BENCH="resched-eval"
elif [[ "${LAUNCH_VLLM}" == "0" ]]; then
  MODEL_FOR_BENCH="${MODEL_ID}"
fi

echo "[3/4] Running ReschedBench evaluation against ${EVAL_URL}..."
BENCH_CMD=(
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_llm_benchmark.py"
  --backend openai
  --model "${MODEL_FOR_BENCH}"
  --base-url "${EVAL_URL}"
  --api-key EMPTY
  --tasks-root "${TASKS_ROOT}"
  --out-dir "${OUT_DIR}/${LABEL}_raw"
  --max-steps "${MAX_STEPS}"
  --save-trajectories
)
echo "+ ${BENCH_CMD[*]}"
if [[ "${DRY_RUN}" == "0" ]]; then
  "${BENCH_CMD[@]}"
  cp "${OUT_DIR}/${LABEL}_raw/benchmark_openai_leaderboard.json" "${OUT_DIR}/${LABEL}.json"
  echo "Saved leaderboard: ${OUT_DIR}/${LABEL}.json"
fi

echo "[4/4] Gain Matrix report..."
if [[ -n "${BASE_JSON}" ]]; then
  REPORT_CMD=("${PYTHON_BIN}" "${SCRIPT_DIR}/eval_gain_report.py" --base "${BASE_JSON}")
  if [[ -n "${SFT_JSON}" ]]; then
    REPORT_CMD+=(--sft "${SFT_JSON}" --dpo "${OUT_DIR}/${LABEL}.json")
  else
    REPORT_CMD+=(--sft "${OUT_DIR}/${LABEL}.json")
  fi
  REPORT_CMD+=(--out-md "${OUT_DIR}/gain_report.md" --out-json "${OUT_DIR}/gain_report.json" --seed "${SEED}")
  echo "+ ${REPORT_CMD[*]}"
  if [[ "${DRY_RUN}" == "0" ]]; then
    "${REPORT_CMD[@]}"
  fi
else
  echo "Skipping eval_gain_report.py (pass --base-json to generate Fine-Tuning Gain Matrix)."
fi
