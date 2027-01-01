# ReschedBench

> **ModelScope AI Open 2027 · Track 8.1 (DCAI@PKU)** — Industrial Manufacturing Disruption Rescheduling Workspace for `Workspace2Dataset` & `Workspace2Bench`.

Can an agent spot when a factory schedule needs repair and leave it alone when it doesn't? ReschedBench gives agents production records and an operational notice. An independent verifier checks the revised schedule and change log against hard constraints and an OR-Tools CP-SAT reference. Each workspace supports reset, branching from a snapshot and deterministic replay.

| Scope | Coverage |
| --- | --- |
| **43 public tasks** | 7 in `tasks/`, 24 in `tasks_v03/` and 12 in `expert_pack/tasks_hard/` across 18 SHA-256-verified OR-Library JSP and Brandimarte FJSP factories |
| **306 sealed evaluation tasks** | Phases 5 and 6B: 258 sealed tasks in OOD-A (72), OOD-B (72) and OOD-C (114) from **59 new factories**, for 77 distinct factories. Phase 7: 48 `OOD-D` tasks from 12 more, for **89 distinct factories** |
| **6,392 primary graded episodes** | 5,384 primary in the master leaderboard (5,528 cumulative with 144 cross-node reproductions) + **624 in Phase 7 `OOD-D`** (preregistered) + **384 in Phase 8** (post-hoc), both reported separately. **6,536 cumulative** in total |

## Quickstart

**[Offline Studio preview](studio/static_studio.html)** · Open the HTML file from your checkout in a browser to inspect schedules and replay traces. No server or installation is required.

For a verifier/harness smoke demo, run the following from the repository root. The PASS branch copies the reference solution. The FAIL branch deliberately moves a frozen operation. Neither branch is an autonomous agent solve.

```bash
python -m pip install -e ".[dev]"
python scripts/run_demo.py
```

## Four findings from the sealed evaluations

1. **The Phase 5/6B H1 remains unconfirmed.** On-policy DPO increased Qwen2.5-7B PASS counts from 60 to 66 of 72 on OOD-A (p=0.1094) and from 65 to 67 of 114 on OOD-C (p=0.6875). Neither difference reached statistical significance.
2. **The v4 template set a ceiling of 108/114 on OOD-C.** SFT and DPO matched the direct teacher on every task. This measures how faithfully the models executed the teacher's workflow.
3. **Qwen2.5-14B suffered format collapse.** On OOD-C, 71 of 72 `c1` SFT failures involved missing or invalid deliverables (43) or malformed JSON (28). The [agent runner](resched_bench/agent_runner.py) now returns bounded sandbox tracebacks and schema issues for retries. The reported runs predate this fix, so its effect on PASS rates is unknown.
4. **Two of three DPO models used hidden feedback on OOD-D, and one collapsed.** In the preregistered [Phase 7](training/npu_results/phase7/README_PHASE7.md) test, Qwen2.5-7B (primary) and Qwen3-8B (replication) each passed 48/48, against 12/48 for the no-feedback solver `blind_v4` (p=0.000488 each). The Llama-3.1-8B replication failed: 0/48 after DPO, although its SFT model had passed 48/48. `blind_v4` is capped at 25% by design, and Qwen2.5 SFT already passed 48/48, so the gain is not evidence for DPO itself.

## Final Ascend A3 results

The [master leaderboard](demo_outputs/master_cross_vendor_leaderboard.md) counts **5,384 primary graded episodes** (**5,528 cumulative** including 144 separate [Phase 6A](training/npu_results/phase6a/README_PHASE6A.md) cross-node reproduction episodes). It includes 1,310 historical episodes, 2,592 in Phase 5, and **1,482 in [Phase 6B](training/npu_results/phase6b/README_PHASE6B.md)** (1,254 Ascend A3 + 228 CPU). Phase 1 contributed 603 (378 cross-vendor, 180 Ascend A3, 45 NVIDIA A10). Later A3 evaluations added 197 in Phase 2, 165 in Phase 3, 90 in Phase 4, 240 in Phase 4b and 15 in v9. Phase 5 added 2,304 on Ascend A3 and 288 from CPU baselines.

Phase 7 adds **624 `OOD-D` episodes** (576 Ascend A3 + 48 CPU) outside the master leaderboard because the task interface and scoring differ. Together they make **6,008 primary** and **6,152 cumulative** episodes. Phase 8 adds **384 post-hoc episodes** on the same panel, for **6,392 primary** and **6,536 cumulative**.

### Phase 7 · Preregistered hidden-feedback lockbox (`OOD-D Hard-Feedback`)

[Phase 7](training/npu_results/phase7/README_PHASE7.md) uses 12 new factories (`swv06–swv17`) × 4 hidden material-delay worlds = **48 tasks**. The four worlds look identical to the agent and no schedule passes in two of them, so a policy without feedback can pass at most 25%. The [preregistration](docs/submission_kit/preregistration_phase7.md) (`5268e71`) was pushed before any model was evaluated on `OOD-D`. All 13 arms had zero frozen-prefix violations.

| Family (PASS/48) | Base → SFT → DPO | DPO, shuffled feedback | H1: DPO vs `blind_v4` (12/48) |
| --- | ---: | ---: | --- |
| Qwen2.5-7B (primary) | 4 → 48 → 48 | 0 | **Supported**: +75.00 pp, 12/0 factories, p=0.000488 |
| Qwen3-8B (replication) | 22 → 47 → 48 | 0 | **Supported**: +75.00 pp, 12/0 factories, p=0.000488 |
| Llama-3.1-8B (replication) | 1 → 48 → 0 | 0 | **Failed**: −25.00 pp, 0/12 factories, p=0.000488 |

- **What H1 shows.** The two Qwen agents learned to query, pass the revealed release times to a CP-SAT tool and submit the repair. SFT → DPO added 0 tasks for Qwen2.5 and 1 for Qwen3 (p=1.0), so the gain is not evidence for DPO itself.
- **Llama DPO collapse.** It failed at the first action in all 48 tasks, with no check or solve call. The cause has not been isolated.
- **Shuffled feedback.** The 48 → 0 drop was guaranteed by the design once real-feedback PASS reached 48, as preregistered. It adds no independent causal evidence.
- **Small sample.** There are 12 factories from one source family and one training seed. Scores at the ceiling cannot rank the trained models that reached it.

### Phase 8 · Post-hoc extensions on `OOD-D`

[Phase 8](training/npu_results/phase8/README_PHASE8.md) ran 8 more arms (384 episodes) after the Phase 7 scores were known. It does not change the preregistered results above.

- **Qwen2.5-14B, same recipe.** Base → SFT → DPO passed 0 → 48 → 48 of 48.
- **Llama collapse, diagnosed on training factories.** After the Phase 7 DPO run, the model wrote the tool's `args` as a JSON array instead of an object, and the parser rejected it. Two gentler DPO runs (lr 5e-6, beta 0.2, 1 epoch) each passed 48/48. Three settings changed together, so the responsible one is unknown.
- **Limits.** The panel was no longer blind, and the fixed Llama models only match their SFT model, task for task. All shuffled-feedback arms scored 0/48, as the design guarantees.

### Phase 5 & 6B · Preregistered lockbox evaluations (`OOD-A`, `OOD-B`, `OOD-C`)

[Phase 5](training/npu_results/phase5/README_PHASE5.md) and [Phase 6B](training/npu_results/phase6b/README_PHASE6B.md) evaluated frozen checkpoints and new training runs across three sealed panels (`OOD-A`: 72 tasks / 16 factories; `OOD-B`: 72 / 16; `OOD-C`: 114 / 27 — **258 tasks, 59 new factories, 77 unique factories total**). [Phase 5 preregistration](docs/submission_kit/preregistration_phase5.md), [Amendment 1](docs/submission_kit/preregistration_phase5_amendment1.md), [Phase 6A](docs/submission_kit/preregistration_phase6.md), and [Phase 6B preregistration](docs/submission_kit/preregistration_phase6b.md) were committed before the evaluations they cover.

**OOD-C · 13/13 arms complete.** All three families now have paired `v8_nondom_r32` evaluations at seed 42 across A, B and C. Each cell shows SFT → DPO PASS counts. [All 16 OOD-C contrasts](training/npu_results/phase6b/README_PHASE6B.md#all-16-paired-contrasts) include paired tests and 95% confidence intervals.

| Family | OOD-A (72) | OOD-B (72) | OOD-C (114) |
| --- | ---: | ---: | ---: |
| Qwen2.5-7B | 60 → 66 | 54 → 62 | 65 → 67 |
| Qwen3-8B | 62 → 62 | 63 → 64 | 78 → 83 |
| Llama-3.1-8B | 67 → 66 | 62 → 64 | 84 → 84 |

| Question | Result | Reading |
| --- | --- | --- |
| **Primary H1 (`OOD-A`).** Qwen2.5-7B on-policy DPO vs SFT | 60 → 66/72, p=0.1094 | **Not confirmed** |
| **Primary H1 (`OOD-C`).** Qwen2.5-7B on-policy DPO vs SFT | 65 → 67/114, p=0.6875 | **Not confirmed** (`ΔScore=+0.0336`, CI `[+0.0119, +0.0599]`; mean-gap drop driven by one `swv01` outlier) |
| On-policy vs off-policy DPO, 39 single-turn pairs each | A: 66 vs 53/72 (p=0.00235). B: 62 vs 53/72 (p=0.00391). **C: 67 vs 65/114 (p=0.7266)** | Format-matched (`0/144` diffs cross-node); **did not replicate on `OOD-C`**. Off-policy fell below SFT on A (`60 → 53`) |
| Cross-family `Qwen3-8B` on `OOD-C` (114 tasks) | **78 → 83/114 (72.81%, p=0.1797)** | **+16 PASS over `Qwen2.5-7B` DPO**; feasible mean/p90 gaps (`27.58% / 55.11%`) were lower than `Direct ILS` (`29.18% / 75.07%`) |
| Llama-3.1-8B on `OOD-C` | **84 → 84/114** (4W/4L, p=1.0), zero FAILs | Mean gap fell from 49.23% to 43.43%. The same `yn2` rush order produced both maxima (1779.66%). DPO passed one more task than Qwen3 DPO (4W/3L, p=1.0) |
| DPO across three training seeds on `OOD-A` | Llama 85.19% ± 10.24 → 90.74% ± 1.60 | SD 6.4× narrower (`s42` mixed-source). Qwen2.5 SD widened (6.05 → 6.85); Qwen3 mean slipped (82.41% → 81.94%). Descriptive only |
| Older `v4` template recipe (`OOD-A` / `OOD-C`) | A: 69/72 (SFT & DPO). **C: 108/114 (SFT & DPO)** | Both matched the teacher on all 186 tasks on A+C (177 PASS each). Teacher A+B+C = `249/258` |
| `Qwen2.5-14B` (`OOD-B` & recalibrated `c1` `OOD-C`) | B: 55/72. **C: 33 → 32/114 (`72–74 FAIL`)** | Deliverable/JSON collapse (`71/72` SFT FAILs); `c2` stopped early (disclosed protocol deviation) |
| Closed-loop refinement vs equal-time ILS on CPU | 60 vs 60/60, then 53 vs 51/59 | Canceled before any NPU training |

The 60-second proof cap excluded 48/162 OOD-C candidates (29.6%), including 46 rush, breakdown or cascade tasks. Results apply to the retained tasks. [Phase 5](training/npu_results/phase5/README_PHASE5.md) discloses the `d0` rerun after partial results revealed a missing SFT merge.

### Phase 4b · Development-stage checkpoints

All three [Phase 4b winners](training/npu_results/v8_phase4b/README_PHASE4B.md) passed the same nine test tasks with **zero failures, frozen-prefix violations or clean false alarms** across Unseen-15. Qwen3's additional PARTIAL was a machine breakdown on a validation factory.

| v8_r32 on-policy DPO | Unseen-15 PASS | Mean score | Mean gap | Val-4 PASS (mean) | Test-11 PASS (mean) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct · `top1` and `nondom` | 13/15 (86.7%) | 0.9531 | 3.83% | 4/4 (0.9687) | 9/11 (0.9474) |
| Llama-3.1-8B-Instruct · `nondom` | 13/15 (86.7%) | 0.9514 | 3.83% | 4/4 (0.9687) | 9/11 (0.9451) |
| Qwen3-8B · `nondom` | 12/15 (80.0%) | 0.9483 | 4.65% | 3/4 (0.9507) | 9/11 (0.9474) |

The [v6 comparison](training/npu_results/v6_phase3/README_PHASE3.md) started from the same Qwen2.5-7B SFT checkpoint. Off-policy DPO with 623 pairs scored 10/15 (0.7848). On-policy GRPO-DPO with 26 pairs scored 12/15 (0.8848), a gain of 2 PASS and 0.1000.

Against each matching v8_r32 SFT run, on-policy DPO added **+2 PASS** for Qwen2.5-7B on both recipes, **+2 PASS** for Llama `nondom`, **+1 PASS** for Llama `top1` and **+3 PASS** for Qwen3 `top1`. Qwen3 `nondom` tied SFT. The [v9 four-module ablation](training/npu_results/v9_ablation/README_V9_ABLATION.md) dropped Qwen2.5 SFT to 7/15 (0.7682) with 6.7% frozen violations.

### Phase 2 controls

The [four-strategy explorer](resched_bench/explorer.py) (`resched-bench explore`) generated training examples from ten factories. On the same 15 held-out tasks from eight other factories, all three Diverse-Code models went from **0/15 to 4/15 PASS** with `max_steps=18`. Their scores and failure modes differed.

| Model | Base → SFT mean | SFT feasible (PASS + PARTIAL) | SFT frozen violations | Test-11 mean, SFT → Tree-DPO |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct | 0.0000 → 0.6249 | 86.7% | 0 | 0.5227 → 0.4414 |
| Qwen3-8B | 0.0000 → 0.5023 | 66.7% | 0 | 0.3555 → 0.2934 |
| Meta Llama-3.1-8B-Instruct | 0.0500 → 0.5878 | 80.0% | 1 | 0.4798 → 0.3874 |

- **Qwen3 template fix.** Across 45 full-run episodes, the traces show zero visible `<think>` leaks and zero context truncations. DPO evidence comes from saved traces and prompt lengths.
- **Self-repair.** Changing only the Qwen2.5 repair examples (0 to 71 of 240) raised the mean from 0.6136 to 0.6249 and eliminated one frozen-prefix violation. PASS stayed at 4/15.
- **Zero-Code.** With `allow_python=False`, Qwen2.5 went from 0/15 (0.0915) to 3/15 (0.2000) after SFT and 2/15 (0.1333) after DPO.
- **Off-policy Tree-DPO.** Val-4 scores held steady or improved, including Llama's 0.8846 → 0.9061. All four Test-11 means fell by 0.0621–0.0924. The [Phase 2 report](training/npu_results/v5_phase2/README_PHASE2.md) gives paired tests, telemetry limits and the 9.27 card-hour ledger.

## Key Properties

The public packs cover machine breakdowns, material delays, rush orders, compound disruptions, order scope changes and clean advisories that require no schedule edits.

1. **Strict Public/Private Split & Hardened Sandbox**:
   - `public_workspace/` (agent-visible): `orders.csv`, `machines.json`, `operations.csv`, `baseline_schedule.csv`, `disruption_notice.md`, `policies.yaml` (plus v0.3/v0.4 `shipping_slots.csv`, `inventory_lots.csv`, `maintenance_log.json`).
   - `private_eval/` (evaluator-only): `task_spec.json`, `reference_solution.json` (provenance SHA-256, `S*`, `J*`, `J_0`, solver metadata).
   - Shared default-deny `run_python` audit-hook guard (`resched_bench/_python_guard.py`) with stripped child env, `_imp.create_builtin` confinement, and symlink/ADS blocking across both `ReschedSandboxClient` and `verl_env`.
2. **Hermetic Reset & O(1) Branch Snapshots**:
   - Deterministic SHA-256 `state_fingerprint` computed strictly over sorted relative file paths and byte contents (OS timestamps ignored).
   - Atomic `snapshot()` / `restore()` in `ReschedSandboxClient` and O(1) copy-on-write `fork_group(G)` in `verl_env/ReschedMultiTurnEnv`.
3. **External Solver-Backed Continuous Monotonic Verifier (`PASS` / `PARTIAL` / `FAIL`)**:
   - Checks 6 hard constraints (schema, completeness/durations, frozen-prefix immutability, routing precedence, machine no-overlap, disruption/cut-off/eligibility constraints).
   - Strict `change_log.json` schema & diff validation (rejecting duplicate keys, bool ints, NaN/Inf).
   - Continuous strictly monotonic grading with zero jump discontinuity at `10%` / `100%` boundaries and anti-false-alarm clean controls.
4. **Anti-Reward-Hacking Trajectory Replay & Held-Out Redaction**:
   - Compatible with `OpenDCAI/DataFlow-Agent` (`SandboxClientABC`) and `OpenDCAI/OmniaBench` (Omnia 2.0 stdlib exporter with canonical workspace SHA-256 parity).
   - Calling `finish` never sets `success=True`; `replay_trajectory` refuses unopted `run_python` by default, re-verifies every step hash, and fails closed on missing/forged verification.
   - Both offline (`studio/static_studio.html`) and Gradio (`studio/app.py`) Studio redact `reference_schedule`, `J*`, and oracle traces for held-out (`heldout`/`val`/`test`) splits.
5. **Repository Layout and Phase 1 Results**:
   - `resched_bench/`: Core generator, OR-Tools CP-SAT verifier, hardened sandbox, DataFlow adapter, multi-backend runner, v0.3 heuristic, CLI.
   - `tasks/` (`7`, train), `tasks_v03/` (`24`, mixed `16` train / `4` val / `4` test), `expert_pack/tasks_hard/` (`12`, mixed `5` train / `7` test): All `43` calibrated task packs (`42/43` frozen `OPTIMAL`; `v04_mk03_fjsp_triple_cascade` frozen ref `3178` `FEASIBLE` with read-only `10.72s` exact audit **`J*=3057` `OPTIMAL`**).
   - `analysis/` & [demo_outputs/master_cross_vendor_leaderboard.md](demo_outputs/master_cross_vendor_leaderboard.md): Difficulty profiler, 4-solver non-cheating heuristic zoo (`SA 0.9698` -> `SPT 0.4532` on `31` std; `SA 58.3% / 0.8228` on `12` hard), 3-gate clean-room audit, and **`378`-episode cross-vendor LLM leaderboard** (`186` Code-Sandbox + `192` Pure-LLM Zero-Code across Google DeepMind, OpenAI, and Anthropic):
     - **Code-Sandbox (`186` eps, `<=10s` stdlib)**: `v0.3` (`114` eps, **6** models evaluated: `Gemini-4-Neon-High`, `Neon-XHigh`, `Helium-XHigh`, `Claude Opus 5.6` [`12/24` partial], `GPT-6.3-Astra` [`6/24` partial] at `1.0000`; `Helium-High` at `0.9998`); `Hard v0.4` (`72` eps, all **6** models `12/12`) spans `100.0%` (`Gemini-4-Neon-High` `0.9993`, `Neon-XHigh` `0.9990`, `Helium-High` `0.9935`) -> `91.7%` (`Helium-XHigh` `0.9789`) -> `83.3%` (`GPT-6.3-Astra` `0.9511`) -> `50.0%` (`Claude Opus 5.6` `0.8631`), all `0` frozen viol / `0` clean FA, and `mk03` `3067–3175` strictly above exact `J*=3057`.
     - **Pure-LLM Zero-Code (`192` eps, `allow_python=False`)**: `v0.3` (`120` eps, `5` models x `24`) spans `95.8%` (`GPT-6.3-Astra` `0.9862`) -> `70.8%` (`Gemini-Helium-XHigh` `0.8512`); `Hard v0.4` (`72` eps, all **6** models `12/12`) spans `100.0%` (`Claude Opus 5.6` `0.9987`, `Neon-XHigh` `0.9871`, `Neon-High` `0.9746`) -> `91.7%` (`GPT-6.3-Astra` `0.9550`) -> `58.3%`/`50.0%` (`Helium-High` `0.7596` / `Helium-XHigh` `0.7773`). Across all `192` Zero-Code episodes, **`29/29` (`100%`)** non-PASS errors fall in `constraint/planning` (`0%` `perception/parsing`, `0%` `tool/format`), revealing persistent `High > XHigh` Overthinking Inversion on `Gemini-Helium` vs positive `XHigh` scaling on `Gemini-4-Neon` under Zero-Code.
   - `verl_env/`: Standalone Gymnasium + O(1) GRPO rollout environment and anti-hack reward shaper.
   - `eval_kit/` & `training/`: Batch eval spec, DPO harvester, leaderboard aggregator, zero-`torch_npu`-lock-in Ascend->CUDA SFT/DPO pipeline (`ms-swift` / `LLaMA-Factory` / `TRL`), verified corpora `training/real_npu_data_{v2,v3,v4}/` (`v4`: `242` `PASS` SFT w/ `30.58%` self-correction + `412` `PASS_vs_FAIL` DPO pairs, **`1,066/1,066` replay `PASS`**; unified 18-factory `10/2/6` split `training/unified_18factory_split_manifest.json`, `val=0/test=0`, `leakage_check_passed=True`), and completed **Ascend A3 multi-track fine-tuning + NVIDIA A10 CUDA parity verification (`225` distinct Unseen-15 episodes = `180` Ascend A3 across `6` tracks + `45` NVIDIA A10 CUDA parity, bringing Phase 1 to `603` with `378` cross-vendor episodes)**:

| Model / Track (Unified `10/2/6` Split) | Unseen-15 (`Val 2 + Test 6`) | Strict Test-11 (`Test 6`) | `mk03_triple` `J` (vs `J*=3057` / `3178` cap) |
| :--- | :--- | :--- | :--- |
| *Direct Teacher Template `v4` (zero-LLM ceiling)* | **100.0% (15/15, 0.9921, gap 0.52%)** | **100.0% (11/11, 0.9899, gap 0.67%)** | `3063` (`+0.20%` vs `J*` / `0.00%` vs cap) |
| `Qwen2.5-7B-Instruct` (`Base -> v2 DPO -> v3 -> v4 SFT/DPO`, Ascend A3) | `6.7% (1/15, 0.1581)` -> `80.0% (12/15, 0.7912)` -> `86.7% (13/15, 0.9748)` -> **100.0% (15/15, 0.9921, gap 0.52%, McNemar `p=0.0001`)** | `9.1% (1/11, 0.1591)` -> `72.7%` -> `81.8%` -> **100.0% (11/11, 0.9899, `p=0.0020`)** | `v4`: **`3063`** (`+0.20%` vs `J*` / `0.00%` vs cap) |
| **`Qwen2.5-7B-Instruct` (`NVIDIA A10 CUDA parity`, `45` eps, `max_steps=12`)** | `Base 0.0% (0/15, 0.0500)` -> **SFT/DPO 100.0% (15/15, 0.9921, gap 0.52%, McNemar `p<0.0001`, `0/15` diffs vs A3)** | `Base 0.0% (0/11, 0.0682)` -> **100.0% (11/11, 0.9899, `p=0.0010`)** | **`3063`** (`+0.20%` vs `J*` / `0.00%` vs cap) |
| `Qwen2.5-3B-Instruct` (`Base -> v3 -> v4 SFT`, Ascend A3) | `0.0% (0/15, 0.0000)` -> `86.7% (13/15, 0.9748)` -> **100.0% (15/15, 0.9921, gap 0.52%, McNemar `p<0.0001`)** | `0.0% (0/11, 0.0000)` -> `81.8%` -> **100.0% (11/11, 0.9899, `p=0.0010`)** | `v4`: **`3063`** (`+0.20%` vs `J*` / `0.00%` vs cap) |
| `Qwen3-8B` (*Phase 1 diagnostic*, Ascend A3) | `Base 0.0% (0/15, 0.0000)`; SFT `0/2` early-halted (DPO skipped) | `Base 0.0% (0/11, 0.0000)` | Diagnostic only (see note below) |

   - **Honest Scientific Framing & Scope Notes**:
     - *Template distillation vs code-free reasoning*: `v2/v3/v4` SFT trajectories are distilled from a single canonical pure-stdlib teacher solver workflow (`v4`: `242` tasks, `6` unique assistant-flow templates including self-correction). Pairing `3B`/`7B` with the zero-LLM Direct Teacher Template `v4` baseline (`15/15, 0.9921, gap 0.52%`) isolates **solver ceiling** from **LLM multi-turn workflow-execution fidelity** (Base `0%/6.7%` -> SFT `100.0%`, `0` frozen viol / `0` clean FA), while the `192`-episode Pure-LLM Zero-Code matrix evaluates code-free planning.
     - *`DPO == SFT` zero-result & progression caveats*: `v3`, `v4`, and `qwen3b` DPO tie SFT identically at greedy `temp=0` (zero marginal gain over saturated SFT; `v2` demonstrates `+13.33 pp` DPO lift with a `mk03_triple_cascade` trade-off; `v4` DPO used `lora_r=16`, `161.5 MB` to fit 64 GB HBM). `v2 -> v3 -> v4` is an iterative teacher-template and data-scale progression (not an isolated causal ablation); `Base` ran `max_steps=10` vs SFT/DPO `12`, and `v4` was engineered after inspecting `v3` Unseen-15 diagnostics (zero Train/Val/Test factory overlap, reused dev-eval suite).
     - The Phase 1 `Qwen3-8B` diagnostic stopped after two SFT tasks. The Phase 2 template fix enabled full Base, SFT and DPO runs. NVIDIA A10 parity applies to the two trained Qwen2.5-7B v4 checkpoints, each with `0/15` differences and `0.0000` score drift vs Ascend A3.
   - `studio/`, `integrations/opendcai/`, `docs/submission_kit/`: Offline/online workbench, upstream `DataFlow-Agent` fix patch (`52/52` pytest, [OpenDCAI/DataFlow-Agent#1](https://github.com/OpenDCAI/DataFlow-Agent/pull/1) submitted, awaiting review) & `OmniaBench` 2.0 exporter, and validated submission kit.

## Calibration and verification

```bash
resched-bench calibrate --all tasks
resched-bench calibrate --all tasks_v03
resched-bench calibrate --all expert_pack/tasks_hard
resched-bench explore --help
pytest tests/ analysis/ training/ eval_kit/ expert_pack/ verl_env/ -v
python docs/submission_kit/validate_kit.py
```

## AI tools and compute

We fine-tuned Qwen2.5 (3B, 7B, 14B), Qwen3-8B and Llama-3.1-8B on Huawei Ascend NPUs, with a parity check on an NVIDIA A10. Google, OpenAI and Anthropic models were evaluated as benchmark agents, and Claude Code assisted with the documentation.

## Provenance

See [data/DATA_SOURCES.md](data/DATA_SOURCES.md) for upstream OR-Library / Brandimarte FJSP URLs, licenses, and SHA-256 checksums.

## License

Apache-2.0.
