# ReschedBench Reproducibility & 3-Gate Clean-Room Verification Card

Exact commands to regenerate tasks, verify the 3 clean-room acceptance gates, run deterministic trajectory replay, validate upstream OpenDCAI integrations, and reproduce Ascend A3 LoRA training & offline NVIDIA CUDA parity evaluation with zero `torch_npu` lock-in.

All commands below assume working directory is the repository root (`resched-bench/`). Reference reports: [master_cross_vendor_leaderboard.md](../../demo_outputs/master_cross_vendor_leaderboard.md), [unified_18factory_split_manifest.json](../../training/unified_18factory_split_manifest.json), [real_npu_data_v4/dataset_stats.json](../../training/real_npu_data_v4/dataset_stats.json), [v4/gain_report_unseen15.md](../../training/npu_results/v4/gain_report_unseen15.md), [cuda_gain_report_unseen15.md](../../training/cuda_parity_results/cuda_gain_report_unseen15.md), [cleanroom_audit_report.md](../../analysis/outputs/cleanroom_audit_report.md), [heuristic_zoo_leaderboard.md](../../analysis/outputs/heuristic_zoo_leaderboard.md), [upstream_bug_report_and_pr.md](../../integrations/opendcai/upstream_bug_report_and_pr.md), and [README_TRAINING.md](../../training/README_TRAINING.md).

---

## 0. Environment Setup (CPU, Zero `torch_npu`)

Verified reference environment: Python `3.12.10`, `ortools==9.15.6755`, `pytest==9.2.0`, `pandas==2.2.3`, `PyYAML==6.0.3`. Use a dedicated virtual environment (note: `ortools==9.15.6755` pins `protobuf==6.33.6`).

```bash
python -m venv .venv
# Activate .venv, then:
python -m pip install -e ".[dev]"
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

# Full six-suite verification, including the explorer and Qwen3 template tests
pytest tests/ analysis/ training/ eval_kit/ expert_pack/ verl_env/ -v
```

Verified references:
- `demo_outputs/replay_report.json`: `pass_branch.replay_ok = true` (`score = 1.0`, `8` steps), `fail_branch.replay_ok = true` (`verdict = FAIL`, `score = 0.0`, `7` steps).
- `demo_outputs/benchmark_heuristic_leaderboard.md`: `heuristic/right-shift-v1` on `tasks/` (`7` tasks) -> `PASS 57.1% (4/7)`, `Avg Score 0.8007`, `Frozen Viol 0.0%`, `Clean FA 0.0%`.
- `demo_outputs/benchmark_heuristic_v03_leaderboard.md`: `heuristic/right-shift-v1` on `tasks_v03/` (`24` tasks) -> `PASS 87.5% (21/24)`, `Avg Score 0.9516`, `Frozen Viol 0.0%`, `Clean FA 0.0%`.
- `analysis/outputs/heuristic_zoo_leaderboard.md` (`31` std tasks): `SA 0.9698` -> `RightShift 0.6977` -> `EDD 0.4921` -> `SPT 0.4532`; `expert_pack/outputs/hard_headroom_report.md` (`12` hard tasks): `Oracle 100%` vs `SA 58.3% (0.8228)`.
- `demo_outputs/master_cross_vendor_leaderboard.md` (**`378` cross-vendor episodes = `186` Code-Sandbox + `192` Pure-LLM Zero-Code**):
  - **Code-Sandbox (`186` eps)**: `v0.3` (`114` eps, **6** models evaluated: `Neon-H`/`Neon-XH`/`Helium-XH`/`Claude Opus 5.6` [`12/24` partial]/`GPT-6.3-Astra` [`6/24` partial] `1.0000`, `Helium-H` `0.9998`); `Hard v0.4` (`72` eps, all **6** models `12/12`): `Gemini-4-Neon-High 100.0% (0.9993)` -> `Claude Opus 5.6 50.0% (0.8631)`, all `mk03` `3067–3175` strictly above exact `J*=3057`.
  - **Pure-LLM Zero-Code (`192` eps, `allow_python=False`)**: `v0.3` (`120` eps, `5` models × `24`: `GPT-6.3-Astra 95.8% 0.9862` -> `Helium-XH 70.8% 0.8512`) + `Hard v0.4` (`72` eps, all **6** models `12/12`: `Claude Opus 5.6 12/12 0.9987`, `Neon-XH 12/12 0.9871`, `Neon-H 12/12 0.9746`, `GPT-6.3-Astra 11/12 0.9550`, `Helium-H 7/12 0.7596`, `Helium-XH 6/12 0.7773`); **`29/29` (`100%`)** non-PASS errors = `constraint/planning` (`0` `perception/parsing`, `0` `tool/format`); `Gemini-Helium` shows persistent `High > XHigh` Overthinking Inversion across all 3 regimes while `Gemini-4-Neon` scales positively with `XHigh` under Zero-Code.
- The six suites collect **342 tests**. On Windows hosts where Git Bash cannot start, `-k "not (run_hidevlab_train or run_cuda_eval)"` (or `-k "not test_shell_scripts_portable_and_valid_syntax"`) explicitly excludes the two shell syntax cases (**340 passed, 2 deselected**; all **342 passed** when Git Bash is available). `-k "not bash"` alone selects both cases.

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

### Phase 1 · Verified Ascend A3 Training & NVIDIA A10 CUDA Parity Results (`225` Distinct Unseen-15 Episodes = `180` NPU + `45` CUDA)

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
- The Phase 1 `Qwen3-8B` SFT diagnostic stopped at 0/2. Phase 2 used a matched non-thinking template and assistant-only loss.
- **Completed NVIDIA A10 CUDA Parity Verification (`training/cuda_parity_results/`)**: Ascend A3-trained `Qwen2.5-7B-v4` LoRA weights (`sft_lora 1e94680382a3`, `dpo_lora 8854ebb2e03f`) were verified offline on `NVIDIA A10` (`torch 2.13.0+cu130`, `CUDA 13.0`, `seed=42`, `max_new_tokens=3072`, unified `max_steps=12`, zero `torch_npu`). Both `SFT-v4-CUDA` and `DPO-v4-CUDA` achieved **`15/15` (`0.9921`, `0.52%` gap, `mk03=3063`) with `0/15` task diffs and `0.0000` score/gap drift** versus Ascend A3 (`parity_audit_ascend_vs_cuda.json`), lifting `Base-CUDA 0/15 (0.0500)` (`McNemar p<0.0001`; `Test-11 11/11 [0.9899]`, `p=0.0010`) and independently confirming greedy `DPO == SFT` on CUDA. Untrained `Base-CUDA` differs from `Base-NPU` (`1/15, 0.1581, max_steps=10`) on 2 non-converged tasks (`v04_mk02_fjsp_clean_decoy`, `v03_orb01_order_scope_change`).

---

## 8. Phase 2 · Train-10 generation and held-out verification

The [Phase 2 report](../../training/npu_results/v5_phase2/README_PHASE2.md) covers 197 A3 episodes (13 × 15 + a separate two-task canary) and 9.27 card-hours. The [master leaderboard](../../demo_outputs/master_cross_vendor_leaderboard.json) counts **5,384 primary graded episodes** (1,310 historical + 2,592 in Phase 5 + 1,482 in Phase 6B; 5,528 cumulative incl. 144 Phase 6A). Phase 7's 624 `OOD-D` episodes are kept separate and bring the totals to **6,008 primary** and **6,152 cumulative**. Phase 8's 384 post-hoc episodes raise them to **6,392** and **6,536**. The 5,384 count includes 603 in Phase 1 (378 cross-vendor + 180 A3 + 45 A10). The 12 distinct Phase 1 A3 runs include one 7B Base run shared across `v2`, `v3` and `v4` and one 3B Base run shared across `qwen3b` and `qwen3b_v4`. Counting each once excludes 30 + 15 repeated episode references.

A small public-pack run exercises all four strategies in [explorer.py](../../resched_bench/explorer.py).

```bash
resched-bench explore --tasks-root tasks_v03 --strict-train-only --mode code --max-tasks 1 --seed 42 --out-dir training/dryrun_out/explore
python -c "from pathlib import Path; from scripts.compile_master_leaderboard import build_phase2; p = build_phase2(Path.cwd()); print(p['full_run_episodes'], p['canary_episodes'], p['num_episodes'])"
```

The second command checks local per-task JSONs against [split metrics](../../training/npu_results/v5_phase2/phase2_summary_metrics.json) and should print `195 2 197`. Rebuilding all four axes also requires the external blind evaluation archive with `graded_summary.json` and graded workspaces. With `ARCHIVE` set to that directory, run `python scripts/compile_master_leaderboard.py --scratch-dir "$ARCHIVE"`.

For the [full v5 builds](../../training/npu_results/v5_phase2/data_v5_build_summary.json), the training pool included additional synthetic Train-10 tasks outside the repository. Both code arms used the same 100 tasks, strategies and seed 42. Disable self-repair in one arm and request 0.25 in the other (realized 71/240). Zero-Code used 110 tasks (75/263 repairs). All builds report replay 1.0 and zero validation or test overlap.

- Train with bf16, LoRA rank 16 and alpha 32, `assistant_only_loss=True` for SFT. Use `max_steps=18`, `max_new_tokens=3072`, `max_ctx=24576`, `temperature=0`, `repetition_penalty=1.0` and `seed=42` for all evaluations.
- Check the template with [Qwen3 parity tests](../../training/tests/test_qwen3_template_parity.py). The external Qwen3 traces show 0 visible `<think>` leaks and 0 context truncations over 45 full-run episodes. Only Base and SFT retained explicit generation counters.
- Verify 4/15 PASS after Diverse-Code SFT for Qwen2.5-7B-Instruct, Qwen3-8B and Meta Llama-3.1-8B-Instruct. Qwen2.5 self-repair raises the mean 0.6136 → 0.6249 at fixed PASS. With Python disabled, Qwen2.5 goes 0/15 → 3/15 → 2/15.
- Compare off-policy Tree-DPO against SFT separately on Val-4 and Test-11. Llama improves 0.8846 → 0.9061 on validation. All four Test-11 means decline by 0.0621–0.0924. The All-15 declines are 0.0456–0.0667. Keep [on-policy pairs](../../training/build_onpolicy_pairs.py) confined to training factories.

### Reproduce stacked Phase 2 DPO evaluation

[`training/npu_local_eval.py`](../../training/npu_local_eval.py) accepts a single `--adapter`. Each DPO run requires its matching SFT checkpoint first. For Qwen2.5-7B Code, use the SFT checkpoint **with repair**. Applying `dpo_lora` directly to the original base skips the SFT weights.

For an in-memory evaluation, load the original model as `base` in bf16 and set `sft` and `dpo` to the matching `sft_lora` and `dpo_lora` directories. Merge in this order and use `model` for inference.

```python
from peft import PeftModel

merged_sft = PeftModel.from_pretrained(base, sft).merge_and_unload()
model = PeftModel.from_pretrained(merged_sft, dpo).merge_and_unload()
model.eval()
```

For CLI evaluation, save `merged_sft` and its tokenizer in `merged_sft/` **before** loading DPO. The [SFT trainer](../../training/run_lora_sft_dpo.py) can also save both with `--merged-out merged_sft`. From the repository root, run the following with the matching adapter in `dpo_lora/`. The evaluator merges that adapter into the saved SFT model. Add `--no-python` for Zero-Code.

```bash
python training/npu_local_eval.py --model merged_sft --adapter dpo_lora \
  --label DPO --splits val,test --max-steps 18 --max-new-tokens 3072 \
  --max-ctx 24576 --temperature 0 --seed 42 --out training/dryrun_out/dpo.json
```

## 9. Rebuild the leaderboard and verify Phases 3–4b and v9

Point `BLIND_EVAL_ARCHIVE` at the external archive containing `graded_summary.json` and the blind evaluation folders. From the repository root run

```bash
python scripts/compile_master_leaderboard.py --scratch-dir "$BLIND_EVAL_ARCHIVE"
```

Expect **1,310** unique historical `(source_track, agent_id, task_id)` tuples, **2,592** Phase 5 episodes, and **1,482** Phase 6B episodes, for a grand total of **5,384** (**5,528** cumulative incl. 144 Phase 6A replication episodes). This script does not count the 624 Phase 7 or 384 Phase 8 episodes. Phase 1 and Phase 2 contribute 603 and 197. The [v6](../../training/npu_results/v6_phase3/README_PHASE3.md), [v7](../../training/npu_results/v7_phase4/README_PHASE4.md), [v8](../../training/npu_results/v8_phase4b/README_PHASE4B.md) and v9 evaluations add 165, 90, 240 and 15. Exclude training rollouts and count each split only through its full evaluation.

Use `rankings[0]` for Unseen-15 and group `per_task` by the [split manifest](../../training/unified_18factory_split_manifest.json) for Val-4 and Test-11. Match `eval_config.adapter_sha256` to each checkpoint. Both Qwen2.5 winners have distinct hashes and used 28 (`top1`) and 39 (`nondom`) pairs. All winners had zero failures, frozen violations and clean false alarms.

| v8_r32 on-policy DPO | Unseen-15 PASS | Mean score | Mean gap | Val-4 PASS (mean) | Test-11 PASS (mean) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct · `top1` and `nondom` | 13/15 (86.7%) | 0.9531 | 3.83% | 4/4 (0.9687) | 9/11 (0.9474) |
| Llama-3.1-8B-Instruct · `nondom` | 13/15 (86.7%) | 0.9514 | 3.83% | 4/4 (0.9687) | 9/11 (0.9451) |
| Qwen3-8B · `nondom` | 12/15 (80.0%) | 0.9483 | 4.65% | 3/4 (0.9507) | 9/11 (0.9474) |

The [v6 comparison](../../training/npu_results/v6_phase3/README_PHASE3.md) started from the same Qwen2.5-7B SFT checkpoint. Off-policy DPO with 623 pairs scored 10/15 (0.7848; mean gap excludes 2 FAILs without a valid schedule). On-policy GRPO-DPO with 26 pairs scored 12/15 (0.8848), a gain of 2 PASS and 0.1000 (exact McNemar `2/0, p=0.5`, single seed `n=15`; note unequal pair counts: 623 vs 26 pairs at 1 epoch, `lr=5e-6`, ~24× pair passes).

Against each matching v8_r32 SFT run (all DPO runs: `lr=5e-6`, `beta=0.1`, `epochs=1.0`, `rpo_alpha=0.5`, LoRA `r=32/α=64`, seed 42; note `run_lora_sft_dpo.py` CLI defaults are `1.5` epochs / `2e-5`), on-policy DPO added **+2 PASS** for Qwen2.5-7B on both recipes (`2/0, p=0.5`), **+2 PASS** for Llama `nondom` (`2/0, p=0.5`; chosen split `9` on-policy / `13` reference), **+1 PASS** for Llama `top1` (`1/0, p=1.0`) and **+3 PASS** for Qwen3 `top1` (`3/0, p=0.25`). Qwen3 `nondom` tied SFT. Single-seed `n=15` gains are directional, not statistically significant at `p<0.05`. As in Phase 1, Phases 3–4b iteratively inspected Unseen-15 diagnostics when designing subsequent Train-10 recipes (no Val/Test tasks ever entered training or rollouts). The [v9 four-module ablation](../../training/npu_results/v9_ablation/README_V9_ABLATION.md) dropped Qwen2.5 SFT to 7/15 (0.7682) with 6.7% frozen violations.

## 10. Verify Phase 5

[Phase 5](../../training/npu_results/phase5/README_PHASE5.md) follows the [preregistration](preregistration_phase5.md) (`046415e`) and [Amendment 1](preregistration_phase5_amendment1.md) (`fd0d11c`). Its 2,592 episodes are 23 arms × 72 tasks on OOD-A and 13 arms × 72 tasks on OOD-B, of which 2,304 ran on Ascend A3 and 288 are CPU baselines.

Recompute any paired result from the published per-task JSONs. This example is the primary H1 test.

```bash
python scripts/phase5_stats.py compare \
  --baseline training/npu_results/phase5/ood_a/qwen25_7b_sft_v8_nondom_r32_s42_ood_a.json \
  --candidate training/npu_results/phase5/ood_a/qwen25_7b_dpo_v8_nondom_r32_s42_ood_a.json
```

| Comparison (candidate vs baseline) | PASS | McNemar p | Stats |
| --- | ---: | ---: | --- |
| Primary H1, OOD-A, on-policy DPO vs SFT | 66 vs 60/72 | 0.1094, **not confirmed** | [JSON](../../training/npu_results/phase5/stats/ood_a_qwen25_7b_v8_42_sft_to_dpo.json) |
| OOD-A, on-policy vs off-policy DPO, N=39 | 66 vs 53/72 | 0.00235 | [JSON](../../training/npu_results/phase5/stats/ood_a_qwen25_7b_v8_42_offpolicy_to_dpo.json) |
| OOD-B, on-policy vs off-policy DPO, N=39 | 62 vs 53/72 | 0.00391 | [JSON](../../training/npu_results/phase5/stats/ood_b_qwen25_7b_v8_42_offpolicy_to_dpo.json) |
| OOD-B, 14B vs 7B three-module DPO | 45 vs 62/72 | 1.53e-5, 14B lower | [JSON](../../training/npu_results/phase5/stats/ood_b_qwen25_14b_v8_42_scale_dpo.json) |

Both N=39 arms used `--dpo-single-turn` (no format confound). [Phase 6A](../../training/npu_results/phase6a/README_PHASE6A.md) (`f32f3ac`) independently retrained the single-turn off-policy arm on a separate Ascend A3 node and reproduced the exact `adapter_model.safetensors` SHA-256 (`f1a8895fec48c31c94b364609ff461136a86bf93b27ef62aae4f371bd9aeabd8`) and `0/144` diffs across OOD-A and OOD-B (144 replication episodes recorded outside the 5,384 primary total; 5,528 cumulative). The closed-loop CPU gate results are in [design 1](../../training/npu_results/phase5/wp3/design1_summary.json) (60 tasks) and [design 2](../../training/npu_results/phase5/wp3/design2_summary.json) (59 tasks) and sit outside the episode total.

### Phase 6B · Verify `OOD-C` (`114` tasks, `27` new factories)

[Phase 6B](../../training/npu_results/phase6b/README_PHASE6B.md) follows [`preregistration_phase6b.md`](preregistration_phase6b.md) (`c6d8423`, pushed before eval). **13/13 arms complete** × 114 tasks = 1,482 episodes (1,254 Ascend A3 + 228 CPU). The [SHA-256 manifest](../../training/npu_results/phase6b/phase6b_sha256_manifest.json) covers 31 files (13 runs, 16 paired reports, 2 summaries); the directory contains **33 files total** (those 31 hashed files, the manifest, and `README_PHASE6B.md`). Per-task JSONs omit both reference and submitted costs.

All three families have paired seed-42 `v8_nondom_r32` results on A/B/C. Llama-3.1-8B DPO used two disjoint shards (68 + 46 = 114 tasks) with identical SFT and DPO adapter hashes. Count only the merged JSON. Both Llama DPO and Qwen2.5-7B `v4` DPO used Base → SFT → DPO. See [adapter hashes](../../training/npu_results/phase6b/README_PHASE6B.md#evaluation-provenance).

Recompute H1 from the sanitized rows with the same 10,000 factory bootstrap draws and seed used for all 16 contrasts.

```bash
python scripts/phase5_stats.py compare \
  --baseline training/npu_results/phase6b/ood_c/qwen25_7b_sft_v8_nondom_r32_s42_ood_c.json \
  --candidate training/npu_results/phase6b/ood_c/qwen25_7b_dpo_v8_nondom_r32_s42_ood_c.json \
  --seed 2027
```

Key `OOD-C` checks: H1 `65 → 67/114` (`p=0.6875`, **not confirmed**; `ΔScore=+0.0336`, CI `[+0.0119, +0.0599]`; mean-gap drop depends on one `swv01` outlier), `N=39` ST `67 vs 65/114` (`p=0.7266`, did not replicate), `Qwen3-8B` `78 → 83/114` (`p=0.1797`), `14B c1` `33 → 32/114` (`71/72` SFT FAILs = deliverable/JSON errors; `c2` early stop disclosed as deviation), and `7B v4` SFT and DPO both `108/114` (matching `direct_v4_teacher`).

Llama SFT and DPO both passed `84/114` (`4W/4L`, `p=1.0`). The mean gap fell `49.23% → 43.43%` despite the same single `yn2` rush maximum (1779.66%) in each arm. Llama DPO recorded `19W/2L` against Qwen2.5-7B v8 DPO and `4W/3L` against Qwen3-8B DPO. The 60-second proof cap excluded 48/162 candidates (29.6%).

Lockbox tasks and manifests are held outside the repository. The published JSONs therefore support recomputing the statistics. Regrading the schedules requires the sealed panels.

Apply each frozen DPO adapter to its merged SFT model (Base → merge SFT → merge DPO). An initial Phase 5 batch (logged as `d0` in Amendment 1) skipped the SFT merge on frozen stacked adapters (including the primary H1 arm) and was rerun as a disclosed protocol deviation after partial scores appeared during the one-hour health check.

### Phase 7 · Verify `OOD-D Hard-Feedback` (`48` tasks, `12` new factories)

[Phase 7](../../training/npu_results/phase7/README_PHASE7.md) follows [`preregistration_phase7.md`](preregistration_phase7.md) (`5268e71`, pushed before any model was evaluated on `OOD-D`). 13 arms × 48 tasks = **624 episodes** (576 Ascend A3 + 48 CPU), reported outside the 5,384-episode master leaderboard. With Phase 7, the repository covers 306 sealed tasks and 89 distinct factories.

Check the [SHA-256 manifest](../../training/npu_results/phase7/phase7_sha256_manifest.json). It covers 27 files (13 runs, 13 paired reports, 1 summary). With the manifest and `README_PHASE7.md`, the directory contains **29 files**.

```bash
python -c "import hashlib,json,pathlib; r=pathlib.Path('training/npu_results/phase7'); m=json.loads((r/'phase7_sha256_manifest.json').read_text()); assert all(hashlib.sha256((r/k).read_bytes()).hexdigest()==v for k,v in m.items()); print(len(m),'files match')"
```

Recompute the primary H1 test. The same command and seed reproduce all 13 contrasts.

```bash
python scripts/phase5_stats.py compare \
  --baseline training/npu_results/phase7/ood_d/blind_v4.json \
  --candidate training/npu_results/phase7/ood_d/qwen25_7b_dpo.json \
  --seed 2027
```

| H1: DPO vs `blind_v4` | PASS/48 | ΔPASS [95% CI] | Factory W/L, sign p | Verdict |
| --- | ---: | ---: | ---: | --- |
| Qwen2.5-7B (primary) | 12 → 48 | +75.00 pp [+75.00, +75.00] | 12/0, 0.000488281 | **Supported** |
| Qwen3-8B (replication) | 12 → 48 | +75.00 pp [+75.00, +75.00] | 12/0, 0.000488281 | **Supported** |
| Llama-3.1-8B (replication) | 12 → 0 | −25.00 pp [−25.00, −25.00] | 0/12, 0.000488281 | **Failed** |

The factory sign test decides H1. McNemar values are descriptive, and families are never pooled. Llama DPO made no check or solve call, while Llama SFT passed 48/48. The shuffled-feedback control (48 → 0 for both Qwen families) has the preregistered bound `shuffled <= 48 - real`, so its drop is not independent causal evidence. Zero-width intervals mean every factory changed by the same amount and should not be read as high precision across only 12 factories.

`python scripts/build_ood_d_hard_feedback.py --audit` checks that the candidate factories are disjoint from the 77 earlier ones. The sealed task manifest stays outside the repository, so regrading schedules is not possible from the published files.

### Phase 8 · Verify the post-hoc `OOD-D` extensions

[Phase 8](../../training/npu_results/phase8/README_PHASE8.md) reuses the Phase 7 panel for 8 post-hoc arms × 48 tasks = **384 episodes**. The [SHA-256 manifest](../../training/npu_results/phase8/phase8_sha256_manifest.json) covers 17 files (8 runs, 8 paired reports, 1 summary). With the manifest and `README_PHASE8.md`, the directory contains **19 files**.

```bash
python -c "import hashlib,json,pathlib; r=pathlib.Path('training/npu_results/phase8'); m=json.loads((r/'phase8_sha256_manifest.json').read_text()); assert all(hashlib.sha256((r/k).read_bytes()).hexdigest()==v for k,v in m.items()); print(len(m),'files match')"
python scripts/phase5_stats.py compare \
  --baseline training/npu_results/phase7/ood_d/blind_v4.json \
  --candidate training/npu_results/phase8/ood_d_ext/qwen25_14b_dpo.json \
  --seed 2027
```

Expect `12 → 48`, +75.00 pp, 12/0 factories and p=0.000488281. Both Llama fixes give the same numbers against `blind_v4`. These p-values are descriptive because the contrasts were not preregistered. The probe and training logs behind the Llama diagnosis are not published, so that part cannot be reproduced from the released files alone.

## 11. Validate This Submission Kit

```bash
python docs/submission_kit/validate_kit.py
```
