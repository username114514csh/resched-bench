# ReschedBench Hardware-Portable SFT + DPO Fine-Tuning Pipeline

> **ModelScope AIHT 2027 · Track 8.1 (`Workspace2Dataset` / `Workspace2Bench`)**
> Train Qwen2.5-7B-Instruct or Qwen3-8B LoRA adapters on **HiDevLab Ascend 910B/910C NPU** OR **NVIDIA CUDA**, with **zero `torch_npu` lock-in** and bit-for-bit artifact checksum verification across hardware.

## Layout

| File | Purpose |
| --- | --- |
| `device_utils.py` | Lazy runtime device probe (`cuda` / optional `npu` via `importlib.util.find_spec("torch_npu")` / `cpu`), deterministic seeding, and SHA-256 adapter checksumming. Zero top-level `import torch_npu`. |
| `prepare_dataset.py` | Stdlib-only dataset exporter & leakage auditor. Reads `sft_dataset.jsonl`, `dpo_pairs.jsonl`, `bench_split_manifest.json` (plus optional `tasks_v03/`), enforces disjoint factory & `source_sha256` splits, exports `ms-swift`, `LLaMA-Factory`, and `TRL` JSONL files, and writes `dataset_stats.json` + `split_audit_manifest.json`. |
| `configs/*.yaml` | Ready-to-run LoRA configs for `Qwen2.5-7B-Instruct` and `Qwen3-8B` (SFT & DPO; `ms-swift` + `trl`/`peft` conventions, BF16, gradient checkpointing, cosine LR, seed 42). |
| `eval_gain_report.py` | Stdlib-only Fine-Tuning Gain Matrix generator comparing `base_model.json`, `sft_model.json`, `dpo_model.json` with exact McNemar binomial tests and deterministic paired bootstrap 95% CIs / p-values. |
| `run_hidevlab_train.sh` | Portable training launcher (`ms-swift` / `trl`, `HF_ENDPOINT=https://hf-mirror.com`, ModelScope weight download, adapter SHA-256 manifest generation). |
| `run_cuda_eval.sh` | CUDA evaluation launcher (verifies SHA-256 checksum, optionally launches vLLM with LoRA, runs `scripts/run_llm_benchmark.py`, and calls `eval_gain_report.py`). |
| `tests/test_training_pipeline.py` | CPU `pytest` suite covering AST zero-`torch_npu` check, leakage rejection, config schema validation, dataset exports, and gain matrix statistics. |

---

## Step 0: Prepare Factory-Isolated Datasets (CPU, Any OS)

Always freeze and audit splits **before** launching accelerator jobs. `prepare_dataset.py` fails immediately with `ValueError` if any `factory_id` or `source_sha256` overlaps across `train`, `val`, and `test`.

```bash
# Example using demo outputs (or substitute full collected trajectories)
python training/prepare_dataset.py \
  --sft demo_outputs/sft_dataset.jsonl \
  --dpo demo_outputs/dpo_pairs.jsonl \
  --manifest demo_outputs/bench_split_manifest.json \
  --tasks-dir tasks_v03 \
  --out-dir training/prepared_data
```

Optional 3-way split (carve validation factories strictly out of `train_factories`):

```bash
python training/prepare_dataset.py \
  --sft data/sft_all.jsonl \
  --dpo data/dpo_all.jsonl \
  --manifest data/bench_split_manifest.json \
  --tasks-dir tasks_v03 \
  --val-factories la03 \
  --out-dir training/prepared_data
```

Inspect `training/prepared_data/dataset_stats.json` (scenario breakdown, clean-control ratio, avg turns, DPO score margin stats) and `training/prepared_data/split_audit_manifest.json` (`leakage_check_passed: true`).

---

## (a) HiDevLab Ascend 910B / 910C NPU Training

> If managing HiDevLab instances remotely, follow the `hidevlab_ctl.py` / `npu_lock` workflow (never probe the portal with raw HTTP requests, and stop instances only after copying adapters + checksums off-box).

### 1. Environment & Mirror Setup

```bash
export HF_ENDPOINT=https://hf-mirror.com
export TOKENIZERS_PARALLELISM=false
export HCCL_CONNECT_TIMEOUT=1800
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# Verify runtime device detection without hard-coding torch_npu imports
python3 training/device_utils.py --info --seed 42
```

Install `ms-swift` (or `trl` + `peft`) matching your CANN / `torch_npu` container image:

```bash
pip install -U ms-swift modelscope peft accelerate datasets pyyaml
# Optional TRL stack:
# pip install -U trl peft accelerate datasets transformers pyyaml
```

### 2. Download Base Weights (ModelScope preferred in mainland China)

```bash
modelscope download --model Qwen/Qwen2.5-7B-Instruct --local_dir models/Qwen2.5-7B-Instruct
# or Qwen3-8B:
modelscope download --model Qwen/Qwen3-8B --local_dir models/Qwen3-8B
```

### 3. Run SFT → Merge → DPO + Adapter SHA-256 Checksum

**Single 64 GB 910B/910C NPU (`ms-swift`):**

```bash
# Qwen2.5-7B-Instruct (SFT + DPO)
bash training/run_hidevlab_train.sh \
  --model-family qwen25 \
  --stage both \
  --framework ms-swift \
  --data-dir training/prepared_data \
  --out-dir training/outputs \
  --download-from modelscope \
  --nproc 1 \
  --max-length 16384 \
  --seed 42

# Qwen3-8B (SFT + DPO)
bash training/run_hidevlab_train.sh \
  --model-family qwen3 \
  --stage both \
  --framework ms-swift \
  --data-dir training/prepared_data \
  --out-dir training/outputs \
  --download-from modelscope \
  --nproc 1 \
  --max-length 16384 \
  --seed 42
```

**8× Ascend NPU multi-card:** simply set `--nproc 8` (HCCL is selected automatically via `device_utils.py`).

**TRL alternative:** pass `--framework trl` (uses `training/prepared_data/trl/{sft,dpo}_train.jsonl` with LCP-trimmed conversational DPO prompt prefixes).

Each stage writes portable `adapter_model.safetensors`, `adapter_config.json`, `adapter_sha256.txt`, and `adapter_sha256.json`.

> **Framework note for multi-turn DPO**: `ms-swift` (`messages` / `rejected_messages`) and `TRL` (`prompt` / `chosen` / `rejected` message lists) preserve native multi-turn assistant masking directly. The `llamafactory/` export serializes divergent multi-turn tails losslessly with `<|im_start|>` markers for ShareGPT compatibility; prefer `ms-swift` or `TRL` for final production DPO runs.

---

## (b) Standard NVIDIA CUDA Training (Single-GPU / 8×GPU)

The exact same YAML configs and launch script run unchanged on NVIDIA GPUs (CUDA auto-detected; `nccl` selected automatically):

```bash
export HF_ENDPOINT=https://hf-mirror.com

# Single 80GB A100/H100 (or use --max-length 8192 on 24-40GB GPUs)
bash training/run_hidevlab_train.sh \
  --model-family qwen25 \
  --stage both \
  --framework ms-swift \
  --data-dir training/prepared_data \
  --out-dir training/outputs_cuda \
  --download-from hf-mirror \
  --nproc 1 \
  --max-length 16384 \
  --seed 42

# 8x NVIDIA GPU (NCCL DDP)
NPROC_PER_NODE=8 bash training/run_hidevlab_train.sh \
  --model-family qwen3 \
  --stage both \
  --framework ms-swift \
  --data-dir training/prepared_data \
  --out-dir training/outputs_cuda \
  --download-from hf-mirror \
  --nproc 8 \
  --max-length 16384 \
  --seed 42
```

For `Qwen3-8B` evaluation, disable verbose `<think>` tags (`enable_thinking: false` in `configs/*qwen3*.yaml`) so generations conform strictly to `{"thought", "tool", "args"}`.

---

## (c) Cross-Hardware Reproducibility Check (Ascend LoRA → CUDA Eval)

1. **Transfer adapter directory** from HiDevLab to the CUDA machine (keeping `adapter_sha256.txt` and `adapter_sha256.json`).
2. **Verify cryptographic integrity & absence of `torch_npu`**:
   ```bash
   (cd adapters/dpo_qwen25_7b_lora && sha256sum -c adapter_sha256.txt)
   python3 training/device_utils.py --verify-checksum adapters/dpo_qwen25_7b_lora
   python3 training/device_utils.py --info   # Expect backend="cuda", has_torch_npu=false
   ```
3. **Evaluate Base, SFT, and DPO on the exact same held-out factories**:
   ```bash
   # Base model
   bash training/run_cuda_eval.sh \
     --model Qwen/Qwen2.5-7B-Instruct \
     --label base_model \
     --launch-vllm --port 8000 \
     --tasks-root tasks_v03 \
     --out-dir training/eval_outputs

   # Ascend-trained SFT LoRA evaluated on CUDA
   bash training/run_cuda_eval.sh \
     --model Qwen/Qwen2.5-7B-Instruct \
     --adapter-dir adapters/sft_qwen25_7b_lora \
     --label sft_model \
     --launch-vllm --port 8000 \
     --tasks-root tasks_v03 \
     --out-dir training/eval_outputs

   # Ascend-trained DPO LoRA evaluated on CUDA + auto Gain Matrix
   bash training/run_cuda_eval.sh \
     --model Qwen/Qwen2.5-7B-Instruct \
     --adapter-dir adapters/dpo_qwen25_7b_lora \
     --label dpo_model \
     --launch-vllm --port 8000 \
     --tasks-root tasks_v03 \
     --out-dir training/eval_outputs \
     --base-json training/eval_outputs/base_model.json \
     --sft-json training/eval_outputs/sft_model.json
   ```
4. **Standalone Gain Matrix regeneration**:
   ```bash
   python3 training/eval_gain_report.py \
     --base training/eval_outputs/base_model.json \
     --sft training/eval_outputs/sft_model.json \
     --dpo training/eval_outputs/dpo_model.json \
     --out-md training/eval_outputs/gain_report.md \
     --out-json training/eval_outputs/gain_report.json \
     --n-bootstrap 10000 --seed 42
   ```
5. **Cross-hardware sanity threshold**: Re-running the same adapter on Ascend (`vLLM-Ascend`) vs CUDA (`vLLM`) under greedy decoding (`temperature=0`, `seed=42`) should yield matching `PASS` rate within ±1 task (small BF16 kernel rounding differences can flip borderline schedules near the 10% optimality-gap boundary). Log both `adapter_sha256.json` and `gain_report.json` with every submission.
