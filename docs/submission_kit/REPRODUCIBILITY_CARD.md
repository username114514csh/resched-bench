# ReschedBench Reproducibility & 3-Gate Clean-Room Verification Card

Exact commands to regenerate tasks, verify the 3 clean-room acceptance gates, run deterministic trajectory replay, validate upstream OpenDCAI integrations, and reproduce Ascend A3 LoRA training & offline NVIDIA CUDA parity evaluation with zero `torch_npu` lock-in.

All commands below assume working directory is the repository root (`resched-bench/`). Reference reports: [master_cross_vendor_leaderboard.md](../../demo_outputs/master_cross_vendor_leaderboard.md), [unified_18factory_split_manifest.json](../../training/unified_18factory_split_manifest.json), [real_npu_data_v4/dataset_stats.json](../../training/real_npu_data_v4/dataset_stats.json), [v4/gain_report_unseen15.md](../../training/npu_results/v4/gain_report_unseen15.md), [cuda_gain_report_unseen15.md](../../training/cuda_parity_results/cuda_gain_report_unseen15.md), [cleanroom_audit_report.md](../../analysis/outputs/cleanroom_audit_report.md), [heuristic_zoo_leaderboard.md](../../analysis/outputs/heuristic_zoo_leaderboard.md), [upstream_bug_report_and_pr.md](../../integrations/opendcai/upstream_bug_report_and_pr.md), and [README_TRAINING.md](../../training/README_TRAINING.md).

---

## 0. Environment Setup (CPU, Zero `torch_npu`)

Verified reference environment: Python `3.12.10`, `ortools==9.15.6755`, `pytest==9.2.0`, `pandas==2.2.3`, `PyYAML==6.0.3`. Use a dedicated virtual environment (note: `ortools==9.15.6755` pins `protobuf==6.33.6`).

```bash
python -m venv .venv
# Activate .venv, then:
pip install -e ".[dev]" --no-build-isolation --no-deps
```

---

## 1. Generate & Calibrate Tasks

```bash
# Legacy 6-task MVP suite -> tasks/
resched-bench generate-mvp --orlib-dir data/orlib_raw --out-dir tasks

# 1-command new-factory generalization proof -> tasks/la02_swap_demo
resched-bench swap-material --orlib data/orlib_raw/la02 --out tasks/la02_swap_demo

# Coupled v0.3 suite (24 tasks, mixed 16 train / 4 val / 4 test under unified 10/2/6 split) -> tasks_v03/
resched-bench generate-v03 --orlib-dir data/orlib_raw --fjsp-dir data/fjsp_raw --out-dir tasks_v03 --seed 42

# Hard v0.4 suite (12 tasks, mixed 5 train / 7 test under unified 10/2/6 split) -> expert_pack/tasks_hard/
python expert_pack/build_hard_pack.py

# 5-fixture calibration on every task (optimal, alternative, bad_changelog, frozen_edit, untouched_baseline)
resched-bench calibrate --all tasks
resched-bench calibrate --all tasks_v03
resched-bench calibrate --all expert_pack/tasks_hard
```

Expected: `43 / 43` tasks across `tasks/` (`7` train) + `tasks_v03/` (`24`, mixed `16` train / `4` val / `4` test) + `expert_pack/tasks_hard/` (`12`, mixed `5` train / `7` test) pass 5-fixture calibration (`42/43` frozen `OPTIMAL`, `1/43` frozen `FEASIBLE` on `v04_mk03_fjsp_triple_cascade` at `J=3178` / `7.67s` `det_time=1.35`, with read-only `10.72s` `seed=2027` 1-worker CP-SAT audit proving exact optimum **`J*=3057` `OPTIMAL`** without mutating the frozen pack), exit code `0`.

---

## 2. 3-Gate Clean-Room Verification, Difficulty Profiling & Baseline Ladder

```bash
# Quantitative difficulty report -> analysis/outputs/task_difficulty_report.{json,md}
python analysis/difficulty_profiler.py

# 4 non-cheating classical baselines (zero ortools imports, public_workspace only)
# -> analysis/outputs/heuristic_zoo_leaderboard.{json,md}
python analysis/baseline_solvers_zoo.py

# Hard pack headroom evaluation -> expert_pack/outputs/hard_headroom_report.{json,md}
python expert_pack/eval_hard_headroom.py

# Independent read-only 3-Gate audit -> analysis/outputs/cleanroom_audit_report.md
#   Gate 1: Public vs Private leakage scan (31 standard tasks)
#   Gate 2: Deterministic reset & snapshot/restore SHA-256 (31 tasks x 3 dirty cycles)
#   Gate 3: Factory inventory, raw SHA-256 match, disjoint factory grouping
#           (production training/eval enforces unified 10/2/6 split in unified_18factory_split_manifest.json)
python analysis/cleanroom_gate_audit.py

# Unit & anti-cheat tests for the analysis suite (verified: 9/9 passed)
pytest analysis/test_analysis.py -v
```

Expected Gate summary (from [cleanroom_audit_report.md](../../analysis/outputs/cleanroom_audit_report.md)):
- **Gate 1**: `PASS` — `0` hard leaks, `1` soft note (`v03_la01_order_scope_change`).
- **Gate 2**: `PASS` — `31 / 31` exact SHA-256 match.
- **Gate 3**: `PASS` — `24` `tasks_v03/` tasks across `10` factories (`16` train / `4` val / `4` test), `0` errors, `1` governance warning (cross-suite overlap on `ft06/la01/la02` if mixing `tasks/` and `tasks_v03/`). All post-training and held-out evaluations enforce the unified 18-factory **`10/2/6`** split in [unified_18factory_split_manifest.json](../../training/unified_18factory_split_manifest.json) (SHA-256 `5dcddacb575ec724d4b209e507917fdc660e7a505bf8554e92d26017379eba79`).

---

## 3. Deterministic Replay, Demo Exports, Studio & Full 6-Suite Test Matrix

```bash
# End-to-end demo: snapshot fork, PASS/FAIL anti-reward-hack finish check,
# clean-room replay, SFT/DPO demo exports, split manifest, zero-CDN HTML Gantts
python scripts/run_demo.py

# Standalone clean-room replay CLI on any recorded trajectory
resched-bench replay --task tasks/ft06_breakdown --trajectory demo_outputs/trajectory_pass.json
resched-bench replay --task tasks/ft06_breakdown --trajectory demo_outputs/trajectory_fail.json

# Agent runner heuristic baseline (writes demo_outputs/benchmark_heuristic*_leaderboard.{json,md})
python scripts/run_llm_benchmark.py --backend heuristic --tasks-root tasks --out-dir demo_outputs
python scripts/run_llm_benchmark.py --backend heuristic --tasks-root tasks_v03 --out-dir demo_outputs --prefix benchmark_heuristic_v03

# Rebuild offline zero-CDN interactive workbench (studio/static_studio.html; held-out splits redacted)
python studio/build_static_studio.py

# Full 6-suite verification (238 tests across core, analysis, training, eval_kit, expert_pack, verl_env)
pytest tests/ -v
pytest analysis/test_analysis.py -v
pytest training/tests/test_training_pipeline.py -v
pytest eval_kit/test_eval_kit.py -v
pytest expert_pack/test_expert_pack.py -v
pytest verl_env/test_verl_env.py -v
```

Verified references:
- `demo_outputs/replay_report.json`: `pass_branch.replay_ok = true` (`score = 1.0`, `8` steps), `fail_branch.replay_ok = true` (`verdict = FAIL`, `score = 0.0`, `7` steps).
- `demo_outputs/benchmark_heuristic_leaderboard.md`: `heuristic/right-shift-v1` on `tasks/` (`7` tasks) -> `PASS 57.1% (4/7)`, `Avg Score 0.8007`, `Frozen Viol 0.0%`, `Clean FA 0.0%`.
- `demo_outputs/benchmark_heuristic_v03_leaderboard.md`: `heuristic/right-shift-v1` on `tasks_v03/` (`24` tasks) -> `PASS 87.5% (21/24)`, `Avg Score 0.9516`, `Frozen Viol 0.0%`, `Clean FA 0.0%`.
- `analysis/outputs/heuristic_zoo_leaderboard.md` (`31` std tasks): `SA 0.9698` -> `RightShift 0.6977` -> `EDD 0.4921` -> `SPT 0.4532`; `expert_pack/outputs/hard_headroom_report.md` (`12` hard tasks): `Oracle 100%` vs `SA 58.3% (0.8228)`.
- `demo_outputs/master_cross_vendor_leaderboard.md` (**`378` cross-vendor episodes = `186` Code-Sandbox + `192` Pure-LLM Zero-Code**):
  - **Code-Sandbox (`186` eps)**: `v0.3` (`114` eps, **6** models evaluated: `Neon-H`/`Neon-XH`/`Helium-XH`/`Claude Opus 5.6` [`12/24` partial]/`GPT-6.3-Astra` [`6/24` partial] `1.0000`, `Helium-H` `0.9998`); `Hard v0.4` (`72` eps, all **6** models `12/12`): `Gemini-4-Neon-High 100.0% (0.9993)` -> `Claude Opus 5.6 50.0% (0.8631)`, all `mk03` `3067–3175` strictly above exact `J*=3057`.
  - **Pure-LLM Zero-Code (`192` eps, `allow_python=False`)**: `v0.3` (`120` eps, `5` models × `24`: `GPT-6.3-Astra 95.8% 0.9862` -> `Helium-XH 70.8% 0.8512`) + `Hard v0.4` (`72` eps, all **6** models `12/12`: `Claude Opus 5.6 12/12 0.9987`, `Neon-XH 12/12 0.9871`, `Neon-H 12/12 0.9746`, `GPT-6.3-Astra 11/12 0.9550`, `Helium-H 7/12 0.7596`, `Helium-XH 6/12 0.7773`); **`29/29` (`100%`)** non-PASS errors = `constraint/planning` (`0` `perception/parsing`, `0` `tool/format`); `Gemini-Helium` shows persistent `High > XHigh` Overthinking Inversion across all 3 regimes while `Gemini-4-Neon` scales positively with `XHigh` under Zero-Code.
- Full test matrix: `tests/` (`148`), `analysis/` (`9`), `training/` (`17`), `eval_kit/` (`7`), `expert_pack/` (`41`), `verl_env/` (`16`) -> **`238 / 238` passed**.

---

## 4. Export SFT, DPO & Unified `10/2/6` Factory-Isolated Splits

```bash
# CLI export from collected pass/rejected trajectory JSON arrays
resched-bench export \
  --pass-trajs <pass_trajectories.json> \
  --rej-trajs <rejected_trajectories.json> \
  --tasks-root tasks \
  --heldout la01 la02 \
  --out-dir demo_outputs

# Factory- & SHA-256-isolated preparation for ms-swift, LLaMA-Factory, and TRL
python training/prepare_dataset.py \
  --sft <raw_sft.jsonl> \
  --dpo <raw_dpo.jsonl> \
  --manifest training/unified_18factory_split_manifest.json \
  --tasks-dir tasks_v03 \
  --out-dir training/prepared_data
```

Expected: `split_audit_manifest.json` reports `"leakage_check_passed": true` (raises `ValueError` on any overlapping `factory_id` or `source_sha256`).

Verified production corpora (all enforcing `unified_18factory_strict_source_factory_group_split`, `10` train / `2` val / `6` test, `val=0/test=0`, `leakage_check_passed=True`, exported in `ms_swift/`, `llamafactory/`, and `trl/`):
- `training/real_npu_data_v2/`: `150` `PASS` SFT (`20%` self-correction) + `269` `PASS_vs_FAIL` DPO (`688/688` replay `PASS`; `known_tasks=171`).
- `training/real_npu_data_v3/`: `228` `PASS` SFT + `387` `PASS_vs_FAIL` DPO (`1,002/1,002` replay `PASS`; `known_tasks=267`).
- **`training/real_npu_data_v4/`** ([dataset_stats.json](../../training/real_npu_data_v4/dataset_stats.json), [split_audit_manifest.json](../../training/real_npu_data_v4/split_audit_manifest.json)): **`242` `PASS` SFT** (`30.58%` [`74/242`] self-correction, `17.36%` clean control, `6` canonical assistant-flow templates) + **`412` `PASS_vs_FAIL` DPO pairs** (`16.99%` clean control, `412/412` positive margins, mean `0.9950`); **`1,066 / 1,066` deterministic replay `PASS`**. Note: builder manifests `manifest_v{2,3,4}.json` extend `unified_18factory_split_manifest.json` (`66` tasks) strictly with Train-factory synthetic tasks (`171`/`267` total) without touching Val/Test factories.

---

## 5. `OpenDCAI/DataFlow-Agent` Patch Check

Against a clean clone of `https://github.com/OpenDCAI/DataFlow-Agent` at verified commit `137ded4fd3dae5eed50fa54b64991c13c677b3e3` (submitted live as [OpenDCAI/DataFlow-Agent#1](https://github.com/OpenDCAI/DataFlow-Agent/pull/1)):

```bash
git clone https://github.com/OpenDCAI/DataFlow-Agent /tmp/DataFlow-Agent
cd /tmp/DataFlow-Agent
git checkout 137ded4fd3dae5eed50fa54b64991c13c677b3e3
git apply --check /path/to/resched-bench/integrations/opendcai/dataflow_agent_fix.patch
git apply /path/to/resched-bench/integrations/opendcai/dataflow_agent_fix.patch
python -m py_compile \
  dataflow_agent/sandbox/base.py \
  dataflow_agent/sandbox/coding_client.py \
  dataflow_agent/generate/agent_explore_generator.py \
  dataflow_agent/generate/agent_explore_tree_generator.py \
  test/test_agentic_explore.py
pytest test/test_agentic_explore.py -v
```

Verified result: `git apply --check` exit `0`, `py_compile` clean across all 5 files, `52 / 52` pytest passed (`46` existing + `6` new regression tests).

---

## 6. `OpenDCAI/OmniaBench` (Omnia 2.0) Exporter Check

Stdlib-only CLI with zero `resched_bench.*` imports (aligned to `OpenDCAI/OmniaBench@788fa16`):

```bash
python integrations/opendcai/export_to_omnia_v2.py \
  --tasks-dir tasks \
  --trajectories demo_outputs/trajectory_pass.json demo_outputs/trajectory_fail.json \
  --out-dir integrations/opendcai/sample_omnia_export

# Public-release variant (strips private_reference & planted-defect oracle fields)
python integrations/opendcai/export_to_omnia_v2.py \
  --tasks-dir tasks_v03 \
  --out-dir /tmp/omnia_v03_public \
  --public-only
```

Verified smoke output (`integrations/opendcai/sample_omnia_export/manifest.json`): `7` tasks (`5` defect, `2` clean control), `2` trajectories, `task_domain_map.json` (`taxonomy_id: 20061`), exit `0`.

---

## 7. Real Ascend A3 Training Results & Offline CUDA Parity Reproduction

Full training/eval scripts live in [training/README_TRAINING.md](../../training/README_TRAINING.md). Zero top-level `import torch_npu` or `import torch` exists anywhere in the repo.

```bash
# (a) Train on Huawei Ascend A3 / 910B/910C NPU (or unchanged on NVIDIA CUDA)
export HF_ENDPOINT=https://hf-mirror.com
python3 training/device_utils.py --info --seed 42
bash training/run_hidevlab_train.sh \
  --model-family qwen25 \
  --stage both \
  --framework ms-swift \
  --data-dir training/real_npu_data_v4 \
  --out-dir training/outputs \
  --download-from modelscope \
  --nproc 1 \
  --max-length 16384 \
  --seed 42

# (b) Verify LoRA adapter integrity on target CUDA host (weights stored outside git repo)
(cd adapters/sft_qwen25_7b_v4_lora && sha256sum -c adapter_sha256.txt)
python3 training/device_utils.py --verify-checksum adapters/sft_qwen25_7b_v4_lora
python3 training/device_utils.py --info   # Expect backend="cuda", has_torch_npu=false

# (c) Recompute exact McNemar + paired bootstrap gain report
python3 training/eval_gain_report.py \
  --base training/npu_results/base_eval.json \
  --sft training/npu_results/v4/sft_eval.json \
  --dpo training/npu_results/v4/dpo_eval.json \
  --out-md training/npu_results/v4/gain_report_unseen15.md \
  --out-json training/npu_results/v4/gain_report_unseen15.json \
  --n-bootstrap 10000 --seed 42
```

### Verified Ascend A3 Training & NVIDIA A10 CUDA Parity Results (`270` Unseen-15 Track-Stage Episodes = `225` NPU + `45` CUDA)

| Track | Model | Unseen-15 (`Val 2 + Test 6`) | Strict Test-11 (`Test 6`) | McNemar `p` (U15 / T11 vs Base) | Verified Adapter SHA-256 (agg / `safetensors`) |
| :--- | :--- | :--- | :--- | :---: | :--- |
| *Ceiling* | *Direct Teacher Template `v4` (zero-LLM)* | **15/15 (100.0%, 0.9921, gap 0.52%)** | **11/11 (100.0%, 0.9899, gap 0.67%)** | — | `mk03 = 3063` (`+0.20%` vs `J*=3057` / `0.00%` vs `3178` cap) |
| `v2` | `Qwen2.5-7B-Instruct` | Base `1/15 (0.1581)` -> SFT `10/15 (0.7109)` -> **DPO `12/15 (0.7912)`** | Base `1/11` -> SFT `7/11` -> **DPO `8/11 (0.7160)`** | `0.0010` / `0.0156` (DPO) | SFT `13f522829865` (`7f2aedf8746e`) / DPO `bc96c830c37e` (`9a432a8c2429`) |
| `v3` | `Qwen2.5-7B-Instruct` | SFT / DPO **13/15 (86.7%, 0.9748, gap 2.33%)** *(tie)* | **9/11 (81.8%, 0.9663)** *(tie)* | `0.0005` / `0.0078` | SFT `f8f59f2e68df` (`05129aa243e8`) / DPO `5ad2bb285e09` (`ea3fe722b38e`) |
| **`v4`** | **`Qwen2.5-7B-Instruct`** | **SFT / DPO 15/15 (100.0%, 0.9921, gap 0.52%)** *(tie)* | **11/11 (100.0%, 0.9899, gap 0.67%)** *(tie)* | **`0.0001`** / **`0.0020`** | SFT `1e94680382a3` (`50354cdcf825`, `323.0 MB`) / DPO `8854ebb2e03f` (`36baf550cf64`, `lora_r=16`, `161.5 MB`) |
| **`cuda_a10_v4`** | **`Qwen2.5-7B-Instruct` (`NVIDIA A10`)** | Base `0/15 (0.0500)` -> **SFT / DPO 15/15 (100.0%, 0.9921, gap 0.52%)** *(`0/15` diffs vs A3)* | Base `0/11 (0.0682)` -> **11/11 (100.0%, 0.9899, gap 0.67%)** | **`<0.0001`** / **`0.0010`** | SFT `1e94680382a3` / DPO `8854ebb2e03f` ([cuda_gain_report_unseen15.md](../../training/cuda_parity_results/cuda_gain_report_unseen15.md)) |
| `qwen3b` | `Qwen2.5-3B-Instruct` | Base `0/15` -> SFT / DPO **13/15 (86.7%, 0.9748)** *(tie)* | Base `0/11` -> **9/11 (81.8%, 0.9663)** *(tie)* | `0.0002` / `0.0039` | SFT `ff3b25206acb` (`b84726745f02`) / DPO `cffa2b9c5074` (`412c628b9680`) |
| **`qwen3b_v4`** | **`Qwen2.5-3B-Instruct`** | **SFT 15/15 (100.0%, 0.9921, gap 0.52%)** *(DPO skipped)* | **11/11 (100.0%, 0.9899, gap 0.67%)** | **`<0.0001`** / **`0.0010`** | SFT `c3dbb8164985` (`df78b8d37c81`, `239.5 MB`) |
| `qwen3_8b` | `Qwen3-8B` *(diagnostic)* | Base `0/15 (0.0000)`; SFT `0/2` early-halted (DPO skipped) | Base `0/11 (0.0000)` | — | SFT `c8a785ba7131` (incomplete diagnostic) |

**Reproducibility & Methodological Notes**:
- **Teacher-template distillation & `DPO == SFT`**: `v2`/`v3`/`v4` distill a canonical pure-stdlib workflow (`v4`: `6` unique assistant-flow templates incl. self-correction), matching the zero-LLM Direct Teacher Template `v4` ceiling (`15/15, 0.9921, gap 0.52%`, `mk03=3063`). At greedy `temperature=0`, `v3`/`v4`/`qwen3b` DPO tie SFT identically (`0/15` diffs); only `v2` shows `+13.33 pp` DPO lift (with a `mk03_triple_cascade` trade-off), and `v4` DPO used `lora_r=16` (`161.5 MB`) to fit `64 GB` HBM.
- **Iterative progression & eval step budget**: `v2 -> v3 -> v4` is an iterative teacher-template & data-scale progression (not an isolated causal ablation); Ascend A3 `Base` ran `max_steps=10` vs `12` for SFT/DPO (NVIDIA A10 CUDA parity aligned all three stages to `max_steps=12`), and `v4` was engineered after inspecting `v3` Unseen-15 diagnostics (zero Train/Val/Test factory overlap, reused dev-eval suite).
- **`Qwen3-8B` diagnostic**: Reported strictly as an incomplete diagnostic run (`Base 0/15`, `SFT 0/2` early-halted with `assistant_only_loss` disabled during empty-`<think>` alignment); hybrid-thinking models require token-exact train/eval chat-template verification.
- **Completed NVIDIA A10 CUDA Parity Verification (`training/cuda_parity_results/`)**: Ascend A3-trained `Qwen2.5-7B-v4` LoRA weights (`sft_lora 1e94680382a3`, `dpo_lora 8854ebb2e03f`) were verified offline on `NVIDIA A10` (`torch 2.13.0+cu130`, `CUDA 13.0`, `seed=42`, `max_new_tokens=3072`, unified `max_steps=12`, zero `torch_npu`). Both `SFT-v4-CUDA` and `DPO-v4-CUDA` achieved **`15/15` (`0.9921`, `0.52%` gap, `mk03=3063`) with `0/15` task diffs and `0.0000` score/gap drift** versus Ascend A3 (`parity_audit_ascend_vs_cuda.json`), lifting `Base-CUDA 0/15 (0.0500)` (`McNemar p<0.0001`; `Test-11 11/11 [0.9899]`, `p=0.0010`) and independently confirming greedy `DPO == SFT` on CUDA. Untrained `Base-CUDA` differs from `Base-NPU` (`1/15, 0.1581, max_steps=10`) on 2 non-converged tasks (`v04_mk02_fjsp_clean_decoy`, `v03_orb01_order_scope_change`).

---

## 8. Validate This Submission Kit

```bash
python docs/submission_kit/validate_kit.py
```
