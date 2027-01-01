# ModelScope AIHT 2027 Track 8.1 — Objective Competitor Differentiation Matrix

> The [master leaderboard](../../demo_outputs/master_cross_vendor_leaderboard.md) covers **5,384 primary graded episodes** (1,310 historical = 603 + 197 + 165 + 90 + 240 + 15, plus 2,592 in Phase 5 and **1,482 in Phase 6B**; **5,528 cumulative** incl. 144 Phase 6A reproduction). Phase 7 adds **624 separate `OOD-D` episodes**, for **6,008 primary** / **6,152 cumulative**, **306 sealed tasks** and **89 distinct factories**. Phase 8 adds **384 post-hoc episodes** on the same panel, for **6,392 primary** / **6,536 cumulative**. Peer entries reflect public project descriptions observed on 2026-12-24. `Unverified publicly` indicates missing evidence.

## ReschedBench results on held-out factories

The [Phase 4b evaluation](../../training/npu_results/v8_phase4b/README_PHASE4B.md) compares three families on the same 15 tasks. All winning checkpoints recorded zero failures, frozen violations and clean false alarms. The table reports ReschedBench runs only.

| v8_r32 on-policy DPO | Unseen-15 PASS | Mean score | Mean gap | Val-4 PASS (mean) | Test-11 PASS (mean) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct · `top1` and `nondom` | 13/15 (86.7%) | 0.9531 | 3.83% | 4/4 (0.9687) | 9/11 (0.9474) |
| Llama-3.1-8B-Instruct · `nondom` | 13/15 (86.7%) | 0.9514 | 3.83% | 4/4 (0.9687) | 9/11 (0.9451) |
| Qwen3-8B · `nondom` | 12/15 (80.0%) | 0.9483 | 4.65% | 3/4 (0.9507) | 9/11 (0.9474) |

The [v6 comparison](../../training/npu_results/v6_phase3/README_PHASE3.md) started from the same Qwen2.5-7B SFT checkpoint. Off-policy DPO with 623 pairs scored 10/15 (0.7848). On-policy GRPO-DPO with 26 pairs scored 12/15 (0.8848), a gain of 2 PASS and 0.1000.

Against each matching v8_r32 SFT run, on-policy DPO added **+2 PASS** for Qwen2.5-7B on both recipes, **+2 PASS** for Llama `nondom`, **+1 PASS** for Llama `top1` and **+3 PASS** for Qwen3 `top1`. Qwen3 `nondom` tied SFT. The [v9 four-module ablation](../../training/npu_results/v9_ablation/README_V9_ABLATION.md) dropped Qwen2.5 SFT to 7/15 (0.7682) with 6.7% frozen violations.

### Phase 5 & 6B · Preregistered lockboxes (`OOD-A`, `OOD-B`, `OOD-C`)

[Phase 5](../../training/npu_results/phase5/README_PHASE5.md) (`2,592` eps) and [Phase 6B](../../training/npu_results/phase6b/README_PHASE6B.md) (13/13 arms complete, `1,482` eps) evaluated three sealed panels (`258` tasks, `59` new factories, **`77` distinct factories total**). Preregistrations were committed before the evaluations they cover.

- **Primary H1 was not confirmed on A or C.** Qwen2.5-7B on-policy DPO vs SFT: `OOD-A` 60 → 66/72 (`p=0.1094`); `OOD-C` 65 → 67/114 (`p=0.6875`, CI `[-1.72, +5.17] pp`; continuous `ΔScore=+0.0336`, CI `[+0.0119, +0.0599]`, mean-gap drop driven by one `swv01` task).
- **The N=39 format-matched contrast did not replicate on `OOD-C`.** All arms used `--dpo-single-turn` ([Phase 6A](../../training/npu_results/phase6a/README_PHASE6A.md), `0/144` diffs cross-node): `OOD-A` 66 vs 53 (`p=0.00235`, off-policy fell below SFT `60 → 53`), `OOD-B` 62 vs 53 (`p=0.00391`), **`OOD-C` 67 vs 65 (`p=0.7266`, off-policy tied SFT `65 vs 65`)**.
- **Cross-family `Qwen3-8B` on `OOD-C`.** `78 → 83/114` (`72.81%`, `p=0.1797`), `+16` PASS over `Qwen2.5-7B` DPO with lower feasible mean/p90 gaps than `Direct ILS` (`85/114`) (`27.58% / 55.11%` vs `29.18% / 75.07%`).
- **All three families have paired seed-42 SFT/DPO runs on A, B and C.** On C, Llama-3.1-8B tied at `84 → 84/114` (`4W/4L`, `p=1.0`, zero FAILs). Llama DPO recorded `19W/2L` against Qwen2.5-7B v8 DPO (`p=0.000221`) and `4W/3L` against Qwen3-8B DPO (`p=1.0`). These cross-family comparisons are descriptive.
- **Seed spread on OOD-A (descriptive only).** Llama PASS went from 85.19% ± 10.24 to 90.74% ± 1.60 (`s42` mixed-source 9/13 pairs, 6.4× smaller SD); Qwen2.5 SD widened (6.05 → 6.85) and Qwen3 mean slipped (82.41% → 81.94%).

### Phase 7 · Preregistered hidden-feedback lockbox (`OOD-D Hard-Feedback`)

[Phase 7](../../training/npu_results/phase7/README_PHASE7.md) (13 arms, `624` eps, reported outside the master leaderboard) tests whether agents can use tool feedback that the workspace does not reveal. It has `48` tasks from `12` more factories, with four hidden worlds each. A policy without feedback is capped at 25%.

- **H1, trained DPO agent vs no-feedback `blind_v4` (12/48).** Supported for Qwen2.5-7B (primary) and Qwen3-8B (replication), both `48/48` (`+75.00 pp`, 12/0 factories, `p=0.000488`).
- **The Llama-3.1-8B replication failed.** DPO fell to `0/48` with no check or solve call, although SFT passed `48/48` (Base `1/48`).
- **Base → SFT → DPO (descriptive).** Qwen2.5 `4 → 48 → 48`, Qwen3 `22 → 47 → 48`, Llama `1 → 48 → 0`.

### Phase 8 · Post-hoc extensions on `OOD-D`

[Phase 8](../../training/npu_results/phase8/README_PHASE8.md) (8 arms, `384` eps) was run after the Phase 7 scores were known and leaves them unchanged. Qwen2.5-14B went `0 → 48 → 48` with the same recipe. The Llama DPO collapse was traced to `args` written as a JSON array instead of an object, and two gentler DPO reruns each passed `48/48`. All shuffled-feedback arms scored `0/48`.

## Side-by-Side Comparison

| Dimension | **`ReschedBench` (Ours)** | `KireasLab` (Public Track 8.1 Peer) | `ReproLab` (Public Peer) | `sciflow-workspace` (Public Peer) | `taskforge-bench` (Public Peer) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Domain / Niche** | **Production & Operations Optimization**: Industrial manufacturing disruption rescheduling with production deadlines, frozen prefixes, JSP + FJSP (`43` total tasks = `7` legacy train + `24` v0.3 [mixed `16/4/4`] + `12` hard [mixed `5/0/7`] across all `18/18` factories) | CAD → BIM architectural QC / rework resettable workspace | Empirical research / data-leakage & reproducibility workbench | Bioinformatics / PDB structural workflow workspace | Git / SWE software engineering workflow bench |
| **Objective Verifier Rigor** | **Verified locally**: Deterministic 6 hard checks + strict `change_log.json` diff audit + continuous monotonic scoring + hidden `OR-Tools CP-SAT` optimal `J*` (`42/43` frozen `OPTIMAL` + read-only `10.72s` exact audit proving `v04_mk03_fjsp_triple_cascade` `J*=3057` vs frozen `3178` cap; `0` hard leaks; held-out Studio redaction); `finish` never sets `success=True`; `31/31` SHA-256 clean-room replay | Resettable workspace stated publicly; internal verifier/solver details `Unverified publicly` | Reproducibility check framing stated publicly; full verifier coverage `Unverified publicly` | Domain workflow framing stated publicly; internal oracle rigor `Unverified publicly` | Test/workflow bench framing stated publicly; anti-reward-hacking details `Unverified publicly` |
| **Upstream `OpenDCAI/DataFlow-Agent` / `OmniaBench` Contribution** | **Patch & exporter verified locally**: `4` source-verified `DataFlow-Agent@137ded4` bug fixes (`dataflow_agent_fix.patch`, `git apply --check` clean, `52/52` pytest pass) + stdlib `OmniaBench@788fa16` exporter (`taxonomy 20061`, bit-identical canonical workspace SHA-256); live PR submitted ([OpenDCAI/DataFlow-Agent#1](https://github.com/OpenDCAI/DataFlow-Agent/pull/1)) | `Unverified publicly` | `Unverified publicly` | `Unverified publicly` | `Unverified publicly` |
| **Clean-Control Anti-False-Alarm** | **Verified on Phase 1 and Phase 5**: `8` `clean_no_conflict` tasks (`2` legacy + `4` v0.3 + `2` hard decoys); `0%` clean false alarms across all classical baselines, `378` cross-vendor episodes (`186` Code-Sandbox + `192` Zero-Code), and the completed Phase 1 Ascend A3 tracks (`v2`/`v3`/`v4`/`qwen3b`/`qwen3b_v4`); Phase 2 Diverse-Code SFT and DPO each flagged 1/2 clean controls across all three models | `Unverified publicly` | `Unverified publicly` | `Unverified publicly` | `Unverified publicly` |
| **Baseline & 378-Episode Cross-Vendor LLM Ladder** | **Verified across 3 axes (`378` LLM eps = `186` Code-Sandbox + `192` Zero-Code)**: (1) `4` zero-`ortools` heuristics (`SA` `90.3%`→`SPT` `19.4%` on `31` std; `SA` `58.3%` on `12` hard); (2) **Code-Sandbox (`186` eps)**: `v0.3` **6** models (`114` eps; `Neon-H`/`Neon-XH`/`Helium-XH`/`Opus` [`12/24` partial]/`GPT-6.3-Astra` [`6/24` partial] `1.0000`, `Helium-H` `0.9998`); `Hard v0.4` all **6** models `12/12` (`72` eps: `Neon-H 100% 0.9993` → `Opus 50% 0.8631`, all `mk03` `3067–3175` > `J*=3057`); (3) **Pure-LLM Zero-Code (`192` eps, `allow_python=False`)**: `v0.3` `5` models (`120` eps, `95.8%` `GPT` → `70.8%` `Helium-XH`) + `Hard v0.4` all **6** models `12/12` (`72` eps: `Claude Opus 5.6 12/12 0.9987`, `Neon-XH 12/12 0.9871`, `Neon-H 12/12 0.9746`, `GPT-6.3-Astra 11/12 0.9550`, `Helium-H 7/12 0.7596`, `Helium-XH 6/12 0.7773`); **`29/29` (`100%`)** non-PASS = `constraint/planning` (`0%` `perception`/`tool`) + `High` vs `XHigh` Overthinking Inversion matrix | `Unverified publicly` | `Unverified publicly` | `Unverified publicly` | `Unverified publicly` |
| **Phase 1 Fine-Tuning Corpus, Ascend A3 + CUDA Parity & RL Readiness (SFT + DPO + GRPO)** | **Verified on real Ascend A3 + NVIDIA A10 CUDA (`225` distinct Unseen-15 episodes = `180` NPU across `6` tracks + `45` CUDA parity)**: leak-free `10/2/6` factory split (`val=0/test=0`, `leakage_check_passed=True`) corpora `real_npu_data_{v2,v3,v4}/` (`v4`: `242` `PASS` SFT w/ `30.58%` self-correction & `6` canonical assistant-flow templates + `412` `PASS_vs_FAIL` DPO, `1,066/1,066` replay `PASS`). `Qwen2.5-7B`: `Base 1/15 (0.1581)` → `v2 DPO 12/15 (0.7912)` → `v3 13/15 (0.9748)` → **`v4 SFT/DPO 15/15 (0.9921, gap 0.52%, p=0.0001; Test-11 11/11 0.9899, p=0.0020)`**; **NVIDIA A10 CUDA parity** (`max_steps=12`, zero `torch_npu`): `Base 0/15 (0.0500)` → **`SFT/DPO 15/15 (0.9921, p<0.0001; 0/15 diffs & 0.0000 drift vs A3)`**; `Qwen2.5-3B`: `Base 0/15` → `v3 13/15` → **`v4 SFT 15/15 (0.9921, p<0.0001; Test-11 11/11 0.9899, p=0.0010)`**; `v4` `mk03=3063`, matching zero-LLM **Direct Teacher Template `v4`** (`15/15, 0.9921, gap 0.52%`); `Qwen3-8B` incomplete diagnostic (`Base 0/15`, `SFT 0/2` early-halted). Exports for `ms-swift`/`LLaMA-Factory`/`TRL` + `verl_env/` GRPO. | `Unverified publicly` | `Unverified publicly` | `Unverified publicly` | `Unverified publicly` |
| **Phase 2 generalization** | [197 A3 episodes](../../training/npu_results/v5_phase2/README_PHASE2.md) (13 × 15 + 2). The open-source [explorer](../../resched_bench/explorer.py) (`resched-bench explore`) generated four strategies on Train-10. Diverse-Code SFT lifted Qwen2.5-7B-Instruct, Qwen3-8B and Meta Llama-3.1-8B-Instruct from 0/15 to 4/15 each (means 0.6249, 0.5023 and 0.5878). | `Unverified publicly` | `Unverified publicly` | `Unverified publicly` | `Unverified publicly` |
| **Phase 5 & 6B preregistration and blind testing** | [Phase 5](../../training/npu_results/phase5/README_PHASE5.md) (`2,592` eps) + [Phase 6B](../../training/npu_results/phase6b/README_PHASE6B.md) (13/13 arms complete, `1,482` eps) across three sealed lockboxes (`258` tasks, `59` new factories, `77` distinct factories total), with external SHA-256 manifests, `0/144` cross-node reproduction, and published negative results. | `Unverified publicly` | `Unverified publicly` | `Unverified publicly` | `Unverified publicly` |
| **Phase 7 hidden-feedback lockbox** | [Phase 7](../../training/npu_results/phase7/README_PHASE7.md) (13 arms, `624` eps, `48` tasks, `12` more factories). Qwen2.5-7B and Qwen3-8B DPO passed `48/48` vs `12/48` for `blind_v4`. Llama DPO collapsed to `0/48`. | `Unverified publicly` | `Unverified publicly` | `Unverified publicly` | `Unverified publicly` |

---

## Honest Gap & Methodological Audit of `ReschedBench`

The following comparisons use different training data and evaluation budgets.

1. **Template-distillation scope vs code-free reasoning**: The `v2`/`v3`/`v4` Ascend SFT corpora distill a single canonical pure-stdlib teacher solver workflow (`v4`: `242` tasks spanning `6` unique assistant-flow templates including `30.58%` multi-turn self-correction). Executing the zero-LLM **Direct Teacher Template `v4` baseline** directly yields **`15/15` PASS (`0.9921`, `0.52%` gap; Strict Test-11 `11/11`, `0.9899`, `0.67%` gap; `mk03=3063`)**. Thus the `v4` SFT jump on `Qwen2.5-3B` (`0.0% -> 100.0%`) and `Qwen2.5-7B` (`6.7% -> 100.0%`) measures **multi-turn tool-protocol & solver-code execution fidelity** up to the teacher solver ceiling, whereas code-free constraint reasoning is evaluated independently on our **`192`-episode Pure-LLM Zero-Code matrix** (`allow_python=False`).
2. **`DPO == SFT` zero marginal gain on saturated tracks & iterative progression caveats**:
   - On `v3`, `v4`, and `qwen3b`, greedy `temperature=0` evaluation produces **`0/15` per-task diffs between DPO and SFT** (zero marginal gain once `assistant_only_loss` SFT saturates greedy decoding). By contrast, `v2` demonstrates genuine `+13.33 pp` DPO lift (`10/15 -> 12/15`, fixing `v03_la06_export_rush_order` and `v04_mk02_fjsp_clean_decoy`) alongside a regression trade-off on `v04_mk03_fjsp_triple_cascade` (`PARTIAL 3943 -> FAIL`). Note also that `v4` DPO used `lora_r=16` (`161.5 MB` `adapter_model.safetensors`, vs `r=32` `323.0 MB` for `v4` SFT and `v2`/`v3` DPO) to fit comfortably within `64 GB` Ascend HBM.
   - `v2 -> v3 -> v4` is an **iterative teacher-template & data-scale progression** (not an isolated single-factor causal ablation): `Base` ran `max_steps=10` vs `12` for SFT/DPO, and `v4` was engineered after inspecting `v3` Unseen-15 results (strictly zero Train/Val/Test factory overlap and zero Val/Test files read, though Unseen-15 served as a reused dev-eval suite; Strict Test-11 is reported separately).
3. **Phase 2 controls and limits.** The Phase 1 Qwen3 diagnostic stopped at 0/2. With the template fix, 45 full-run episodes showed 0 visible `<think>` leaks. In a single-factor Qwen2.5 ablation, adding self-repair to 71/240 examples lifted the mean 0.6136 → 0.6249 and reduced frozen violations 1 → 0 at unchanged 4/15 PASS. Zero-Code went 0/15 → 3/15 → 2/15 across Base, SFT and DPO.
   - Off-policy Tree-DPO tied the Qwen code models on Val-4 and improved Llama from 0.8846 to 0.9061. It lowered all four Test-11 means by 0.0621–0.0924. The repeated false alarm on `v04_mk02_fjsp_clean_decoy` motivated the v6 comparison with [on-policy pairs](../../training/build_onpolicy_pairs.py).
4. **Upstream PR maintainer review in progress (PR submitted; NVIDIA A10 CUDA parity completed)**:
   - Cross-hardware parity on `NVIDIA A10` (`torch 2.13.0+cu130`, `CUDA 13.0`, unified `max_steps=12`, zero `torch_npu`) is **completed and verified** (`training/cuda_parity_results/`, `45` episodes): `Base-CUDA 0/15 (0.0500)` → `SFT/DPO 15/15 (0.9921, gap 0.52%, p<0.0001; Test-11 11/11 0.9899, p=0.0010)`, **`0/15` task diffs and `0.0000` score drift** vs Ascend A3 `v4`.
   - `integrations/opendcai/dataflow_agent_fix.patch` passes `git apply --check` and `52/52` offline pytest against `OpenDCAI/DataFlow-Agent@137ded4`; live PR [OpenDCAI/DataFlow-Agent#1](https://github.com/OpenDCAI/DataFlow-Agent/pull/1) is submitted, awaiting review.
5. **Cross-vendor partial coverage & raw `JSPLIB` license note**: On Axis 2A (`v0.3` Code-Sandbox), `Claude Opus 5.6` (`12/24`) and `GPT-6.3-Astra` (`6/24`) have partial batch coverage (while all 6 models completed `12/12` on both `Hard v0.4` Code-Sandbox and `Hard v0.4` Zero-Code; `Claude Opus 5.6` was not run on `v0.3` Zero-Code). Separately, `tamy0612/JSPLIB` has no explicit root `LICENSE` file (documented transparently in [DATA_SOURCES.md](../../data/DATA_SOURCES.md)).
6. **Phase 5 & 6B limits.** The primary test missed its threshold on both `OOD-A` (`p=0.1094`) and `OOD-C` (`p=0.6875`).
   - The zero-LLM `v4` teacher script scored `69/72` (`OOD-A`), `72/72` (`OOD-B`), and `108/114` (`OOD-C`, `249/258` total). `Qwen2.5-7B v4` SFT and DPO matched the teacher on all 186 tasks across A and C (177/186 PASS each). Neither v4 model ran on B.
   - `Qwen2.5-14B` reached `55/72` on `OOD-B` (reused 7B settings) and, even after internal `Holdout-2` calibration (`c1`: `lr=4e-5, ep=2, r=32`, `5/8` PASS; `c2` stopped early without full record — disclosed deviation), collapsed to `33 → 32/114` on `OOD-C` (`71/72` SFT FAILs = deliverable/JSON errors).
   - `OOD-C` rejected `48/162` (`29.6%`) harder candidates at the 60s CP-SAT proof cap (`46/48` in rush/breakdown/cascade). Closed-loop refinement missed its CPU gate twice (`60/60`, `53 vs 51/59`) and was canceled.
7. **Phase 7 limits.** H1 credits the trained agent with feedback and a CP-SAT tool. It does not credit DPO, because Qwen2.5 SFT already passed `48/48` and DPO added one task for Qwen3 (`p=1.0`).
   - `blind_v4` is capped at 25% by design. The shuffled-feedback drop (`48 → 0`) was also guaranteed by the design, so it is not independent causal evidence.
   - The cause of the Llama DPO collapse has not been isolated. The panel has 12 factories from one source family, one training seed and several scores at the ceiling.
8. **Phase 8 limits.** These runs are post-hoc on a panel that was no longer blind. The Llama fixes match the SFT model's traces on all 48 tasks, so they repair DPO without improving on SFT. Learning rate, beta and epochs changed together, so the cause within the DPO settings remains unknown.

## Key References

- [master_cross_vendor_leaderboard.md](../../demo_outputs/master_cross_vendor_leaderboard.md)
- [README_PHASE5.md](../../training/npu_results/phase5/README_PHASE5.md)
- [preregistration_phase5.md](preregistration_phase5.md)
- [preregistration_phase5_amendment1.md](preregistration_phase5_amendment1.md)
- [README_PHASE7.md](../../training/npu_results/phase7/README_PHASE7.md)
- [preregistration_phase7.md](preregistration_phase7.md)
- [README_PHASE8.md](../../training/npu_results/phase8/README_PHASE8.md)
- [unified_18factory_split_manifest.json](../../training/unified_18factory_split_manifest.json)
- [real_npu_data_v4/dataset_stats.json](../../training/real_npu_data_v4/dataset_stats.json)
- [v4/gain_report_unseen15.md](../../training/npu_results/v4/gain_report_unseen15.md)
- [qwen3b_v4/gain_report_unseen15.md](../../training/npu_results/qwen3b_v4/gain_report_unseen15.md)
- [task_difficulty_report.md](../../analysis/outputs/task_difficulty_report.md)
- [heuristic_zoo_leaderboard.md](../../analysis/outputs/heuristic_zoo_leaderboard.md)
- [hard_headroom_report.md](../../expert_pack/outputs/hard_headroom_report.md)
- [cleanroom_audit_report.md](../../analysis/outputs/cleanroom_audit_report.md)
- [upstream_bug_report_and_pr.md](../../integrations/opendcai/upstream_bug_report_and_pr.md)
- [omnia_v2_mapping.md](../../integrations/opendcai/omnia_v2_mapping.md)
- [README_TRAINING.md](../../training/README_TRAINING.md)
