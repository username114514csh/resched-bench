# ReschedBench Master Cross-Vendor Leaderboard

> Generated (UTC): `2027-01-01T10:34:35Z` | Schema: `v1.3` | Compiler: pure Python stdlib
> Covers all 4 evaluation axes: **(1) Classical Non-Cheating Baselines**, **(2) Code-Sandbox Agents (`v0.3` & `Hard v0.4`)**, **(3) Pure-LLM Zero-Code (`v0.3` & `Hard v0.4`, `allow_python=False`) + Overthinking Inversion Matrix**, and **(4) Real Ascend A3 Fine-Tuning (v2–v9)** **+ Sealed OOD Lockboxes (`OOD-A`, `OOD-B`, `OOD-C`)**.
> **5,384 graded episodes** (1,310 historical + 2,592 Phase 5: 2,304 Ascend A3 + 288 CPU + 1,482 Phase 6B).
> Historical breakdown (1310 distinct episodes) = Phase 1 **603** (378 cross-vendor + 180 Ascend A3 + 45 NVIDIA A10) + Phase 2 **197** + Phase 3 **165** + Phase 4 **90** + Phase 4b **240** + v9 **15**.
> Phase 1 counts 12 distinct Ascend A3 runs. The 7B Base run appears in `v2`, `v3` and `v4`, and the 3B Base run appears in `qwen3b` and `qwen3b_v4`. Counting each Base run once excludes 45 repeated episode references (30 + 15).

---

## Axis 1: Classical Non-Cheating Baselines (Heuristic Zoo + Hard Oracle Reference)

> Policy: Zero ortools imports in solvers; public_workspace only via TaskWorkspace; deterministic seeds. | SA budget: `1.5s`/task (seed `2027`).

| Rank | Solver | Legacy+v0.3 (31) PASS / Score / Gap | `tasks_v03` (24) PASS / Score / Gap | `Hard v0.4` (12) All PASS / Disr-10 PASS | `Hard v0.4` Score / Disr Gap | Frozen Viol | Clean FA |
| :---: | :--- | :---: | :---: | :---: | :---: | ---: | ---: |
| *Oracle* | `OR-Tools CP-SAT (Oracle Reference)` | — | — | **100.0% (12/12)** / **100.0% (10/10)** | **1.0000** / **0.00%** (11 OPT, 1 FEAS) | 0 | 0 |
| #1 | `SimulatedAnnealingBaseline` | 90.3% (28/31) / **0.9698** / 2.54% | 87.5% (21/24) / 0.9616 / 3.23% | 58.3% (7/12) / 50.0% (5/10) | **0.8228** / 38.16% | 0 | 0/6 |
| #2 | `RightShiftBaseline` | 38.7% (12/31) / **0.6977** / 88.13% | 37.5% (9/24) / 0.7113 / 79.46% | 16.7% (2/12) / 0.0% (0/10) | **0.4751** / 304.64% | 0 | 0/6 |
| #3 | `EDDDispatchBaseline` | 22.6% (7/31) / **0.4921** / 330.45% | 16.7% (4/24) / 0.4620 / 294.62% | 16.7% (2/12) / 0.0% (0/10) | **0.4781** / 274.80% | 0 | 0/6 |
| #4 | `SPTBottleneckBaseline` | 19.4% (6/31) / **0.4532** / 415.48% | 16.7% (4/24) / 0.4418 / 386.35% | 16.7% (2/12) / 0.0% (0/10) | **0.4607** / 261.76% | 0 | 0/6 |

> **Exact Optimum Audit (`v04_mk03_fjsp_triple_cascade`)**: While `expert_pack/tasks_hard/` stays frozen untouched with its `7.67s` (`det_time=1.35`) CP-SAT ref `J=3178` (`FEASIBLE`, `9.82%` MIP gap), a read-only `10.72s` CP-SAT audit (`seed=2027`, 1 worker) proved the exact optimum **`J* = 3057` (`OPTIMAL`, `0.0%` gap)** (`-121`, `-3.81%` tighter than the frozen ref).

---

## Axis 2: Code-Sandbox Agents (`v0.3` & `Hard v0.4`, Cross-Vendor)

### 2A. `ReschedBench v0.3` Code-Sandbox Agents (Pure Python stdlib, Zero External Solvers)

| Rank | Model | Vendor | Runtime Model ID | Coverage | PASS | Feasible | Avg Score | Feas Avg Gap | Frozen Viol | Clean FA |
| :---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| #1 | **Gemini-4-Neon-High** | Google DeepMind | `gemini-4-neon-high` | Full v0.3 (24/24) | 100.00% (24/24) | 100.0% | **1.0000** | 0.00% | 0 | 0/4 |
| #2 | **Gemini-4-Neon-XHigh** | Google DeepMind | `gemini-4-neon-xhigh` | Full v0.3 (24/24) | 100.00% (24/24) | 100.0% | **1.0000** | 0.00% | 0 | 0/4 |
| #3 | **Gemini-Helium-XHigh** | Google DeepMind | `gemini-helium-xhigh` | Full v0.3 (24/24) | 100.00% (24/24) | 100.0% | **1.0000** | 0.00% | 0 | 0/4 |
| #4 | **Claude Opus 5.6 (XHigh)** | Anthropic | `claude-opus-5-6` | Batch A+B (12/24) | 100.00% (12/12) | 100.0% | **1.0000** | 0.00% | 0 | 0/2 |
| #5 | **GPT-6.3-Astra (High)** | OpenAI | `gpt-6.3-astra (effort=high)` | Batch A (6/24) | 100.00% (6/6) | 100.0% | **1.0000** | 0.00% | 0 | 0/1 |
| #6 | **Gemini-Helium-High** | Google DeepMind | `gemini-helium-high` | Full v0.3 (24/24) | 100.00% (24/24) | 100.0% | **0.9998** | 0.01% | 0 | 0/4 |

> **Saturation takeaway**: All 6 evaluated frontier Code-Sandbox agents hit **100.0% PASS (`avg_score = 0.9998–1.0000`, `0.00–0.01%` gap)** on `v0.3`, motivating `ReschedBench-Hard v0.4`.

### 2B. `ReschedBench-Hard v0.4` Code-Sandbox Agents (12 Expert Tasks, `<=10s` stdlib Cap)

| Rank | Model | Vendor | Runtime Model ID | PASS | PARTIAL | FAIL | Feasible | Avg Score | Feas Avg Gap | Frozen Viol | Clean FA | `mk03_triple_cascade` J (vs `J*=3057` OPT / `3178` cap) |
| :---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| *Opt* | `OR-Tools CP-SAT Exact` | Google OR-Tools | `cp-sat` (10.72s audit) | 100.00% (12/12) | 0 | 0 | 100.0% | 1.0000 | 0.00% | 0 | 0/2 | **`3057`** (`OPTIMAL`, 0.00% gap) |
| *Ref* | `OR-Tools CP-SAT Frozen Ref` | Google OR-Tools | `cp-sat` (7.67s, `det_time=1.35`) | 100.00% (12/12) | 0 | 0 | 100.0% | 1.0000 | 0.00% | 0 | 0/2 | `3178` (`FEAS`, 9.82% MIP gap; +3.96% vs `J*`) |
| #1 | **Gemini-4-Neon-High** | Google DeepMind | `gemini-4-neon-high` | 100.00% (12/12) | 0 | 0 | 100.0% | **0.9993** | 0.05% | 0 | 0/2 | **`3067`** (`+0.33%` vs `J*` / `-3.49%` vs cap) |
| #2 | **Gemini-4-Neon-XHigh** | Google DeepMind | `gemini-4-neon-xhigh` | 100.00% (12/12) | 0 | 0 | 100.0% | **0.9990** | 0.06% | 0 | 0/2 | **`3096`** (`+1.28%` vs `J*` / `-2.58%` vs cap) |
| #3 | **Gemini-Helium-High** | Google DeepMind | `gemini-helium-high` | 100.00% (12/12) | 0 | 0 | 100.0% | **0.9935** | 0.44% | 0 | 0/2 | **`3175`** (`+3.86%` vs `J*` / `-0.09%` vs cap) |
| #4 | **Gemini-Helium-XHigh** | Google DeepMind | `gemini-helium-xhigh` | 91.67% (11/12) | 1 | 0 | 100.0% | **0.9789** | 2.05% | 0 | 0/2 | **`3163`** (`+3.47%` vs `J*` / `-0.47%` vs cap) |
| #5 | **GPT-6.3-Astra (High)** | OpenAI | `gpt-6.3-astra (effort=high)` | 83.33% (10/12) | 2 | 0 | 100.0% | **0.9511** | 4.12% | 0 | 0/2 | **`3081`** (`+0.79%` vs `J*` / `-3.05%` vs cap) |
| #6 | **Claude Opus 5.6 (XHigh)** | Anthropic | `claude-opus-5-6` | 50.00% (6/12) | 6 | 0 | 100.0% | **0.8631** | 16.13% | 0 | 0/2 | **`3128`** (`+2.32%` vs `J*` / `-1.57%` vs cap) |
| *Base* | `SimulatedAnnealingBaseline` | Classical | `stdlib SA (1.5s)` | 58.33% (7/12) | 5 | 0 | 100.0% | 0.8228 | 31.80% | 0 | 0/2 | `4990` (`+63.23%` vs `J*` / `+57.02%` vs cap) |

### Flagged Task: `v04_mk03_fjsp_triple_cascade` (Verified Exact Optimum `J*=3057` vs Frozen Ref `3178`)

> **Exact Optimum vs Frozen Benchmark Cap**: `expert_pack/tasks_hard/` remains **frozen untouched** with its `7.67s` (`det_time=1.35`) CP-SAT benchmark reference `J = 3178` (`FEASIBLE`, `9.82%` MIP gap). A read-only `10.72s` CP-SAT audit (`seed=2027`, 1 worker) proved the exact optimum **`J* = 3057` (`OPTIMAL`, `0.0%` gap; `-121` / `-3.81%` vs frozen ref)**. All **6** Hard v0.4 Code-Sandbox agents beat the frozen `3178` cap using pure Python stdlib (`<=10s`), **but all 6 remain strictly above true optimality `J* = 3057`** (`+0.33%` to `+3.86%` exact gap):

| Rank | Model | Runtime Model ID | Agent `J(S)` | Delta vs `J*=3057` (OPT) | Exact Gap vs `J*=3057` | Delta vs `3178` Cap | Signed Gap vs Cap |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| *Opt* | **OR-Tools CP-SAT (10.72s Exact)** | `cp-sat (seed=2027, 1w)` | **3057** | `0` | **`0.00%`** | `-121` | `-3.81%` |
| #1 | **Gemini-4-Neon-High** | `gemini-4-neon-high` | **3067** | `+10` | **`+0.33%`** | `-111` | `-3.49%` |
| #2 | **GPT-6.3-Astra (High)** | `gpt-6.3-astra (effort=high)` | **3081** | `+24` | **`+0.79%`** | `-97` | `-3.05%` |
| #3 | **Gemini-4-Neon-XHigh** | `gemini-4-neon-xhigh` | **3096** | `+39` | **`+1.28%`** | `-82` | `-2.58%` |
| #4 | **Claude Opus 5.6 (XHigh)** | `claude-opus-5-6` | **3128** | `+71` | **`+2.32%`** | `-50` | `-1.57%` |
| #5 | **Gemini-Helium-XHigh** | `gemini-helium-xhigh` | **3163** | `+106` | **`+3.47%`** | `-15` | `-0.47%` |
| #6 | **Gemini-Helium-High** | `gemini-helium-high` | **3175** | `+118` | **`+3.86%`** | `-3` | `-0.09%` |
| *Ref* | `OR-Tools CP-SAT Frozen Cap (7.67s, det_time=1.35)` | `cp-sat (frozen ref)` | `3178` | `+121` | `+3.96%` | `0` | `0.00%` |

**Runtime ID Provenance Notes**:
- Anthropic Claude Code sessions ran `claude-opus-5-6` at runtime (v0.3 traces initially wrote requested label `Claude-Opus-4.6-XHigh` with `runtime_model_id: claude-opus-5-6`; Hard v0.4 traces logged `claude-opus-5-6` directly).
- OpenAI GPT Plus CLI sessions ran `gpt-6.3-astra` at `--effort high` (labeled `GPT-6.3-Astra-High` in traces).
- Google DeepMind Antigravity swarm subjects ran exact roster model IDs `gemini-4-neon-xhigh`, `gemini-4-neon-high`, `gemini-helium-xhigh`, and `gemini-helium-high`.

---

## Axis 3: Pure-LLM Zero-Code (`allow_python=False`) & Track 8.1 Error Taxonomy

### 3A. `ReschedBench v0.3` Pure-LLM Zero-Code (24 Tasks, Read/Write Only)

| Rank | Model | Vendor | Runtime Model ID | Coverage | PASS | PARTIAL | FAIL | Feasible | Avg Score | Feas Avg Gap | Frozen Viol | Clean FA | Track 8.1 Errors (`Perc` / `Tool` / `Constr`) |
| :---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| #1 | **GPT-6.3-Astra (High)** | OpenAI | `gpt-6.3-astra (effort=high)` | Full v0.3 (24/24) | 95.83% (23/24) | 1 | 0 | 100.00% | **0.9862** | 0.95% | 0 | 0/4 | `0 / 0 / 1` |
| #2 | **Gemini-4-Neon-XHigh** | Google DeepMind | `gemini-4-neon-xhigh` | Full v0.3 (24/24) | 91.67% (22/24) | 2 | 0 | 100.00% | **0.9819** | 1.70% | 0 | 0/4 | `0 / 0 / 2` |
| #3 | **Gemini-4-Neon-High** | Google DeepMind | `gemini-4-neon-high` | Full v0.3 (24/24) | 87.50% (21/24) | 3 | 0 | 100.00% | **0.9758** | 2.27% | 0 | 0/4 | `0 / 0 / 3` |
| #4 | **Gemini-Helium-High** | Google DeepMind | `gemini-helium-high` | Full v0.3 (24/24) | 83.33% (20/24) | 4 | 0 | 100.00% | **0.9533** | 5.26% | 0 | 0/4 | `0 / 0 / 4` |
| #5 | **Gemini-Helium-XHigh** | Google DeepMind | `gemini-helium-xhigh` | Full v0.3 (24/24) | 70.83% (17/24) | 5 | 2 | 91.67% | **0.8512** | 9.50% | 0 | 0/4 | `0 / 0 / 7` |

> **GPT-6.3-Astra (High) Slice Breakdown (Full v0.3 (24/24))**: `nopy_gpt63_a`: 6/6 PASS (score=0.9876, gap=0.83%) | `nopy_gpt63_b`: 5/6 PASS (score=0.9730, gap=1.92%) | `nopy_gpt63_c`: 6/6 PASS (score=1.0000, gap=0.00%) | `nopy_gpt63_d`: 6/6 PASS (score=0.9842, gap=1.05%).

> **Cross-Regime Coverage Note**: Claude Opus 5.6 (XHigh) (`claude-opus-5-6`) was not run on `v0.3` Pure-LLM Zero-Code; it was evaluated on **Hard v0.4 Pure-LLM Zero-Code** (12/12, 100.0%, avg 0.9987), **`v0.3` Code-Sandbox** (12/24, 100.0%), and **Hard v0.4 Code-Sandbox** (12/12, 50.0%, avg 0.8631).

### 3B. `ReschedBench-Hard v0.4` Pure-LLM Zero-Code (12 Expert Tasks, Read/Write Only)

| Rank | Model | Vendor | Runtime Model ID | Coverage | PASS | PARTIAL | FAIL | Feasible | Avg Score | Feas Avg Gap | Frozen Viol | Clean FA | Track 8.1 Errors (`Perc` / `Tool` / `Constr`) |
| :---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| #1 | **Claude Opus 5.6 (XHigh)** | Anthropic | `claude-opus-5-6` | Full Hard v0.4 (12/12) | 100.00% (12/12) | 0 | 0 | 100.00% | **0.9987** | 0.09% | 0 | 0/2 | `0 / 0 / 0` |
| #2 | **Gemini-4-Neon-XHigh** | Google DeepMind | `gemini-4-neon-xhigh` | Full Hard v0.4 (12/12) | 100.00% (12/12) | 0 | 0 | 100.00% | **0.9871** | 0.86% | 0 | 0/2 | `0 / 0 / 0` |
| #3 | **Gemini-4-Neon-High** | Google DeepMind | `gemini-4-neon-high` | Full Hard v0.4 (12/12) | 100.00% (12/12) | 0 | 0 | 100.00% | **0.9746** | 1.70% | 0 | 0/2 | `0 / 0 / 0` |
| #4 | **GPT-6.3-Astra (High)** | OpenAI | `gpt-6.3-astra (effort=high)` | Full Hard v0.4 (12/12) | 91.67% (11/12) | 1 | 0 | 100.00% | **0.9550** | 3.47% | 0 | 0/2 | `0 / 0 / 1` |
| #5 | **Gemini-Helium-XHigh** | Google DeepMind | `gemini-helium-xhigh` | Full Hard v0.4 (12/12) | 50.00% (6/12) | 5 | 1 | 91.67% | **0.7773** | 23.04% | 0 | 0/2 | `0 / 0 / 6` |
| #6 | **Gemini-Helium-High** | Google DeepMind | `gemini-helium-high` | Full Hard v0.4 (12/12) | 58.33% (7/12) | 4 | 1 | 91.67% | **0.7596** | 28.57% | 0 | 0/2 | `0 / 0 / 5` |

> **Claude Opus 5.6 (XHigh) Hard v0.4 Slice Breakdown (Full Hard v0.4 (12/12))**: `hard_nopy_claude_a`: 3/3 PASS (score=0.9966, gap=0.23%) | `hard_nopy_claude_b`: 3/3 PASS (score=0.9989, gap=0.07%) | `hard_nopy_claude_c`: 3/3 PASS (score=1.0000, gap=0.00%) | `hard_nopy_claude_d`: 3/3 PASS (score=0.9991, gap=0.06%).

> **GPT-6.3-Astra (High) Hard v0.4 Slice Breakdown (Full Hard v0.4 (12/12))**: `hard_nopy_gpt63_a`: 6/6 PASS (score=0.9502, gap=3.32%) | `hard_nopy_gpt63_b`: 5/6 PASS (score=0.9599, gap=3.63%).

### Track 8.1 3-Category Error Taxonomy Summary (Pure-LLM Zero-Code, `v0.3`)

> Total graded episodes: **120** | Total non-PASS episodes: **17**

| Track 8.1 Error Category | Non-PASS Count | Share of Non-PASS | Definition |
| :--- | ---: | ---: | :--- |
| `perception/parsing` | 0 | 0.0% | Clean-control false alarm (edited a conflict-free baseline) or missed disruption parsing. |
| `tool/format` | 0 | 0.0% | Schema parse error or change_log_consistency failure. |
| `constraint/planning` | 17 | 100.0% | Hard constraint violation (e.g., machine_no_overlap, frozen prefix, precedence) or feasible schedule exceeding the 10% optimality gap threshold. |

> **Hard v0.4 Pure-LLM Zero-Code Taxonomy**: 72 graded episodes, 12 non-PASS (`perception/parsing`: 0, `tool/format`: 0, `constraint/planning`: 12).

---

## Overthinking Inversion Cross-Difficulty Matrix (`High` vs `XHigh`)

> Paired `High` vs `XHigh` test-time compute comparison on `Gemini-Helium` and `Gemini-4-Neon` across Code-Sandbox `Hard v0.4` (12), Pure-LLM Zero-Code `v0.3` (24), and Pure-LLM Zero-Code `Hard v0.4` (12).

| Regime | Model Family | `High` (PASS / Score / Gap) | `XHigh` (PASS / Score / Gap) | Δ (`XHigh − High`): PASS / Score / Gap | Pattern |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Code-Sandbox Hard v0.4 (12) | **Gemini-Helium** | 100.00% (12/12) / **0.9935** / 0.44% | 91.67% (11/12) / **0.9789** / 2.05% | `-8.33 pp` / `-0.0146` / `+1.61 pp` | Inversion (High > XHigh) |
| Code-Sandbox Hard v0.4 (12) | **Gemini-4-Neon** | 100.00% (12/12) / **0.9993** / 0.05% | 100.00% (12/12) / **0.9990** / 0.06% | `+0.00 pp` / `-0.0003` / `+0.01 pp` | Mild Inversion / Ceiling Tie (High >= XHigh) |
| Pure-LLM Zero-Code v0.3 (24) | **Gemini-Helium** | 83.33% (20/24) / **0.9533** / 5.26% | 70.83% (17/24) / **0.8512** / 9.50% | `-12.50 pp` / `-0.1021` / `+4.24 pp` | Inversion (High > XHigh) |
| Pure-LLM Zero-Code v0.3 (24) | **Gemini-4-Neon** | 87.50% (21/24) / **0.9758** / 2.27% | 91.67% (22/24) / **0.9819** / 1.70% | `+4.17 pp` / `+0.0061` / `-0.57 pp` | Positive Scaling (XHigh > High) |
| Pure-LLM Zero-Code Hard v0.4 (12) | **Gemini-Helium** | 58.33% (7/12) / **0.7596** / 28.57% | 50.00% (6/12) / **0.7773** / 23.04% | `-8.33 pp` / `+0.0177` / `-5.53 pp` | PASS Inversion / Gap Trim (High PASS > XHigh) |
| Pure-LLM Zero-Code Hard v0.4 (12) | **Gemini-4-Neon** | 100.00% (12/12) / **0.9746** / 1.70% | 100.00% (12/12) / **0.9871** / 0.86% | `+0.00 pp` / `+0.0125` / `-0.84 pp` | Positive Scaling (XHigh > High) |

- Gemini-Helium shows persistent PASS-rate Overthinking Inversion across all 3 regimes (High beats XHigh on PASS by +8.33 pp on Code-Sandbox Hard v0.4, +12.50 pp on Pure-LLM v0.3, and +8.33 pp on Pure-LLM Hard v0.4; on Pure-LLM Hard v0.4 XHigh trims tail partial-schedule gap while still losing 1 PASS task).
- Gemini-4-Neon exhibits regime-dependent scaling: near-ceiling slight inversion under Code-Sandbox Hard v0.4 (0.9993 vs 0.9990), reversing into positive XHigh scaling under Pure-LLM Zero-Code on both v0.3 (+4.17 pp PASS, -0.57 pp gap) and Hard v0.4 (100% PASS, gap halved from 1.70% to 0.86%).

---

## Axis 4: Real Ascend A3 Multi-Track Fine-Tuning (`Base -> LoRA SFT -> LoRA DPO`)

> Hardware: `Huawei Ascend A3 (Dual-Die NPU)` | Split policy: `unified_18factory_strict_source_factory_group_split` | `leakage_check_passed=True` | Train factories (10): `abz5,ft06,la01,la02,la03,la04,la05,la07,la08,la09` | Val (2): `la06,orb01` | Test (6): `ft10,la10,mk01,mk02,mk03,orb02`

### Phase 1 · Ascend A3 Track Overview (`training/npu_results/`)

| Track | Dir | Model & Dataset | Status | Unseen-15 (`PASS / Score`) | Strict Test-11 (`PASS / Score`) | Adapter SHA-256 Prefix (agg / safetensors) |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| `v2` | `training/npu_results/v2/` | **Qwen2.5-7B-Instruct (data_v2)** | **completed** | Base **6.7%** (1/15, 0.1581) -> SFT-v2 **66.7%** (10/15, 0.7109) -> DPO-v2 **80.0%** (12/15, 0.7912) | Base **9.1%** (1/11, 0.1591) -> SFT-v2 **63.6%** (7/11, 0.6967) -> DPO-v2 **72.7%** (8/11, 0.7160) | SFT `13f522829865` (wt `7f2aedf8746e`) / DPO `bc96c830c37e` (wt `9a432a8c2429`) |
| `v3` | `training/npu_results/v3/` | **Qwen2.5-7B-Instruct (data_v3)** | **completed** | Base **6.7%** (1/15, 0.1581) -> SFT-v3 **86.7%** (13/15, 0.9748) -> DPO-v3 **86.7%** (13/15, 0.9748) | Base **9.1%** (1/11, 0.1591) -> SFT-v3 **81.8%** (9/11, 0.9663) -> DPO-v3 **81.8%** (9/11, 0.9663) | SFT `f8f59f2e68df` (wt `05129aa243e8`) / DPO `5ad2bb285e09` (wt `ea3fe722b38e`) |
| `v4` | `training/npu_results/v4/` | **Qwen2.5-7B-Instruct (data_v4, Enhanced SA/VND)** | **completed** | Base **6.7%** (1/15, 0.1581) -> SFT-v4 **100.0%** (15/15, 0.9921) -> DPO-v4 **100.0%** (15/15, 0.9921) | Base **9.1%** (1/11, 0.1591) -> SFT-v4 **100.0%** (11/11, 0.9899) -> DPO-v4 **100.0%** (11/11, 0.9899) | SFT `1e94680382a3` (wt `50354cdcf825`) / DPO `8854ebb2e03f` (wt `36baf550cf64`) |
| `qwen3b` | `training/npu_results/qwen3b/` | **Qwen2.5-3B-Instruct (data_v3)** | **completed** | Base **0.0%** (0/15, 0.0000) -> SFT-v3 **86.7%** (13/15, 0.9748) -> DPO-v3 **86.7%** (13/15, 0.9748) | Base **0.0%** (0/11, 0.0000) -> SFT-v3 **81.8%** (9/11, 0.9663) -> DPO-v3 **81.8%** (9/11, 0.9663) | SFT `ff3b25206acb` (wt `b84726745f02`) / DPO `cffa2b9c5074` (wt `412c628b9680`) |
| `qwen3b_v4` | `training/npu_results/qwen3b_v4/` | **Qwen2.5-3B-Instruct (data_v4, SFT-v4)** | **completed** | Base **0.0%** (0/15, 0.0000) -> SFT-v4 **100.0%** (15/15, 0.9921) | Base **0.0%** (0/11, 0.0000) -> SFT-v4 **100.0%** (11/11, 0.9899) | SFT `c3dbb8164985` (wt `df78b8d37c81`) (DPO skipped) |
| `qwen3_8b` | `training/npu_results/qwen3_8b/` | **Qwen3-8B (data_v4, 3rd Model / Cross-Family)** | **diagnostic_complete** | Base **0.0%** (0/15, 0.0000) + hybrid-thinking SFT diagnostic | Base **0.0%** (0/11, 0.0000) + hybrid-thinking SFT diagnostic | SFT `c8a785ba7131` (diagnostic; DPO skipped) |

### Track `v2`: Qwen2.5-7B-Instruct (data_v2) (`training/npu_results/v2/`)

> **Adapter SHA-256 Provenance**: **SFT-v2**: aggregate `13f522829865` / `adapter_model.safetensors` `7f2aedf8746e` (`7` files, `334451506` B) | **DPO-v2**: aggregate `bc96c830c37e` / `adapter_model.safetensors` `9a432a8c2429` (`7` files, `334451674` B)

| Split | Stage | Agent ID | n | PASS | Feasible | Avg Score | Avg Gap | Frozen Viol | Clean FA | Avg Steps | Adapter SHA-256 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Unseen-15 | **Base** | `hf_npu/Qwen2.5-7B-Base` | 15 | 6.67% (1/15) | 20.00% | **0.1581** | 4.88% | 13.33% (2/15) | 0.00% (0/2) | 8.6 | — |
| Unseen-15 | **SFT-v2** | `hf_npu/Qwen2.5-7B-SFT-v2` | 15 | 66.67% (10/15) | 73.33% | **0.7109** | 2.94% | 0.00% (0/15) | 0.00% (0/2) | 7.8 | `13f522829865` |
| Unseen-15 | **DPO-v2** | `hf_npu/Qwen2.5-7B-DPO-v2` | 15 | 80.00% (12/15) | 80.00% | **0.7912** | 0.73% | 0.00% (0/15) | 0.00% (0/2) | 7.6 | `bc96c830c37e` |
| Strict Test-11 | **Base** | `hf_npu/Qwen2.5-7B-Base` | 11 | 9.09% (1/11) | 18.18% | **0.1591** | 0.00% | 18.18% (2/11) | 0.00% (0/2) | 8.46 | — |
| Strict Test-11 | **SFT-v2** | `hf_npu/Qwen2.5-7B-SFT-v2` | 11 | 63.64% (7/11) | 72.73% | **0.6967** | 4.04% | 0.00% (0/11) | 0.00% (0/2) | 7.64 | `13f522829865` |
| Strict Test-11 | **DPO-v2** | `hf_npu/Qwen2.5-7B-DPO-v2` | 11 | 72.73% (8/11) | 72.73% | **0.7160** | 1.03% | 0.00% (0/11) | 0.00% (0/2) | 7.82 | `bc96c830c37e` |

| Split | Pairwise Comparison | n | ΔPASS (pp) | ΔScore [Bootstrap 95% CI] | Frozen Drop (pp) | Gap Drop (pp) | McNemar Exact p (`0->1` / `1->0`) | Boot p (Score) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: |
| Unseen-15 | **SFT-v2 vs Base** | 15 | +60.00 | +0.5527 [+0.2321, +0.8209] | +13.33 | +1.93 | **0.0117** (`10/1`) | 0.0005 |
| Unseen-15 | **DPO-v2 vs Base** | 15 | +73.33 | +0.6331 [+0.4064, +0.8539] | +13.33 | +4.14 | **0.0010** (`11/0`) | <0.0001 |
| Unseen-15 | **DPO-v2 vs SFT-v2** | 15 | +13.33 | +0.0803 [-0.1050, +0.2803] | +0.00 | +2.21 | **0.5000** (`2/0`) | 0.4216 |
| Strict Test-11 | **SFT-v2 vs Base** | 11 | +54.55 | +0.5376 [+0.1466, +0.8734] | +18.18 | -4.04 | **0.0703** (`7/1`) | 0.0066 |
| Strict Test-11 | **DPO-v2 vs Base** | 11 | +63.64 | +0.5569 [+0.2863, +0.8237] | +18.18 | -1.03 | **0.0156** (`7/0`) | <0.0001 |
| Strict Test-11 | **DPO-v2 vs SFT-v2** | 11 | +9.09 | +0.0193 [-0.2148, +0.2727] | +0.00 | +3.01 | **1.0000** (`1/0`) | 0.8440 |

### Track `v3`: Qwen2.5-7B-Instruct (data_v3) (`training/npu_results/v3/`)

> **Adapter SHA-256 Provenance**: **SFT-v3**: aggregate `f8f59f2e68df` / `adapter_model.safetensors` `05129aa243e8` (`7` files, `334451506` B) | **DPO-v3**: aggregate `5ad2bb285e09` / `adapter_model.safetensors` `ea3fe722b38e` (`7` files, `334451683` B)

| Split | Stage | Agent ID | n | PASS | Feasible | Avg Score | Avg Gap | Frozen Viol | Clean FA | Avg Steps | Adapter SHA-256 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Unseen-15 | **Base** | `hf_npu/Qwen2.5-7B-Base` | 15 | 6.67% (1/15) | 20.00% | **0.1581** | 4.88% | 13.33% (2/15) | 0.00% (0/2) | 8.6 | — |
| Unseen-15 | **SFT-v3** | `hf_npu/Qwen2.5-7B-SFT-v3` | 15 | 86.67% (13/15) | 100.00% | **0.9748** | 2.33% | 0.00% (0/15) | 0.00% (0/2) | 10.0 | `f8f59f2e68df` |
| Unseen-15 | **DPO-v3** | `hf_npu/Qwen2.5-7B-DPO-v3` | 15 | 86.67% (13/15) | 100.00% | **0.9748** | 2.33% | 0.00% (0/15) | 0.00% (0/2) | 10.0 | `5ad2bb285e09` |
| Strict Test-11 | **Base** | `hf_npu/Qwen2.5-7B-Base` | 11 | 9.09% (1/11) | 18.18% | **0.1591** | 0.00% | 18.18% (2/11) | 0.00% (0/2) | 8.46 | — |
| Strict Test-11 | **SFT-v3** | `hf_npu/Qwen2.5-7B-SFT-v3` | 11 | 81.82% (9/11) | 100.00% | **0.9663** | 3.13% | 0.00% (0/11) | 0.00% (0/2) | 10.0 | `f8f59f2e68df` |
| Strict Test-11 | **DPO-v3** | `hf_npu/Qwen2.5-7B-DPO-v3` | 11 | 81.82% (9/11) | 100.00% | **0.9663** | 3.13% | 0.00% (0/11) | 0.00% (0/2) | 10.0 | `5ad2bb285e09` |

> **Hard Task Highlight (`v04_mk03_fjsp_triple_cascade`)**: SFT-v3 / DPO-v3 achieves **`J = 3086`** (`+0.95%` vs proven exact optimum `J*=3057`, `-2.89%` vs frozen CP-SAT cap `3178`).

| Split | Pairwise Comparison | n | ΔPASS (pp) | ΔScore [Bootstrap 95% CI] | Frozen Drop (pp) | Gap Drop (pp) | McNemar Exact p (`0->1` / `1->0`) | Boot p (Score) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: |
| Unseen-15 | **SFT-v3 vs Base** | 15 | +80.00 | +0.8167 [+0.6446, +0.9624] | +13.33 | +2.54 | **0.0005** (`12/0`) | <0.0001 |
| Unseen-15 | **DPO-v3 vs Base** | 15 | +80.00 | +0.8167 [+0.6446, +0.9624] | +13.33 | +2.54 | **0.0005** (`12/0`) | <0.0001 |
| Unseen-15 | **DPO-v3 vs SFT-v3** | 15 | +0.00 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.00 | **1.0000** (`0/0`) | 1.0000 |
| Strict Test-11 | **SFT-v3 vs Base** | 11 | +72.73 | +0.8072 [+0.5908, +0.9815] | +18.18 | -3.13 | **0.0078** (`8/0`) | <0.0001 |
| Strict Test-11 | **DPO-v3 vs Base** | 11 | +72.73 | +0.8072 [+0.5908, +0.9815] | +18.18 | -3.13 | **0.0078** (`8/0`) | <0.0001 |
| Strict Test-11 | **DPO-v3 vs SFT-v3** | 11 | +0.00 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.00 | **1.0000** (`0/0`) | 1.0000 |

### Track `v4`: Qwen2.5-7B-Instruct (data_v4, Enhanced SA/VND) (`training/npu_results/v4/`)

> **Adapter SHA-256 Provenance**: **SFT-v4**: aggregate `1e94680382a3` / `adapter_model.safetensors` `50354cdcf825` (`7` files, `334451506` B) | **DPO-v4**: aggregate `8854ebb2e03f` / `adapter_model.safetensors` `36baf550cf64` (`7` files, `172970707` B)

| Split | Stage | Agent ID | n | PASS | Feasible | Avg Score | Avg Gap | Frozen Viol | Clean FA | Avg Steps | Adapter SHA-256 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Unseen-15 | **Base** | `hf_npu/Qwen2.5-7B-Base` | 15 | 6.67% (1/15) | 20.00% | **0.1581** | 4.88% | 13.33% (2/15) | 0.00% (0/2) | 8.6 | — |
| Unseen-15 | **SFT-v4** | `hf_npu/Qwen2.5-7B-SFT-v4` | 15 | 100.00% (15/15) | 100.00% | **0.9921** | 0.52% | 0.00% (0/15) | 0.00% (0/2) | 10.0 | `1e94680382a3` |
| Unseen-15 | **DPO-v4** | `hf_npu/Qwen2.5-7B-DPO-v4` | 15 | 100.00% (15/15) | 100.00% | **0.9921** | 0.52% | 0.00% (0/15) | 0.00% (0/2) | 10.0 | `8854ebb2e03f` |
| Strict Test-11 | **Base** | `hf_npu/Qwen2.5-7B-Base` | 11 | 9.09% (1/11) | 18.18% | **0.1591** | 0.00% | 18.18% (2/11) | 0.00% (0/2) | 8.46 | — |
| Strict Test-11 | **SFT-v4** | `hf_npu/Qwen2.5-7B-SFT-v4` | 11 | 100.00% (11/11) | 100.00% | **0.9899** | 0.67% | 0.00% (0/11) | 0.00% (0/2) | 10.0 | `1e94680382a3` |
| Strict Test-11 | **DPO-v4** | `hf_npu/Qwen2.5-7B-DPO-v4` | 11 | 100.00% (11/11) | 100.00% | **0.9899** | 0.67% | 0.00% (0/11) | 0.00% (0/2) | 10.0 | `8854ebb2e03f` |

> **Hard Task Highlight (`v04_mk03_fjsp_triple_cascade`)**: SFT-v4 / DPO-v4 achieves **`J = 3063`** (`+0.20%` vs proven exact optimum `J*=3057`, `-3.62%` vs frozen CP-SAT cap `3178`).

| Split | Pairwise Comparison | n | ΔPASS (pp) | ΔScore [Bootstrap 95% CI] | Frozen Drop (pp) | Gap Drop (pp) | McNemar Exact p (`0->1` / `1->0`) | Boot p (Score) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: |
| Unseen-15 | **SFT-v4 vs Base** | 15 | +93.33 | +0.8340 [+0.6582, +0.9884] | +13.33 | +4.35 | **0.0001** (`14/0`) | <0.0001 |
| Unseen-15 | **DPO-v4 vs Base** | 15 | +93.33 | +0.8340 [+0.6582, +0.9884] | +13.33 | +4.35 | **0.0001** (`14/0`) | <0.0001 |
| Unseen-15 | **DPO-v4 vs SFT-v4** | 15 | +0.00 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.00 | **1.0000** (`0/0`) | 1.0000 |
| Strict Test-11 | **SFT-v4 vs Base** | 11 | +90.91 | +0.8308 [+0.6073, +0.9942] | +18.18 | -0.67 | **0.0020** (`10/0`) | <0.0001 |
| Strict Test-11 | **DPO-v4 vs Base** | 11 | +90.91 | +0.8308 [+0.6073, +0.9942] | +18.18 | -0.67 | **0.0020** (`10/0`) | <0.0001 |
| Strict Test-11 | **DPO-v4 vs SFT-v4** | 11 | +0.00 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.00 | **1.0000** (`0/0`) | 1.0000 |

### Track `qwen3b`: Qwen2.5-3B-Instruct (data_v3) (`training/npu_results/qwen3b/`)

> **Adapter SHA-256 Provenance**: **SFT-v3**: aggregate `ff3b25206acb` / `adapter_model.safetensors` `b84726745f02` (`7` files, `250973610` B) | **DPO-v3**: aggregate `cffa2b9c5074` / `adapter_model.safetensors` `412c628b9680` (`7` files, `250973796` B)

| Split | Stage | Agent ID | n | PASS | Feasible | Avg Score | Avg Gap | Frozen Viol | Clean FA | Avg Steps | Adapter SHA-256 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Unseen-15 | **Base** | `hf_npu/Qwen2.5-3B-Base` | 15 | 0.00% (0/15) | 0.00% | **0.0000** | N/A | 0.00% (0/15) | 0.00% (0/2) | 7.33 | — |
| Unseen-15 | **SFT-v3** | `hf_npu/Qwen2.5-3B-SFT-v3` | 15 | 86.67% (13/15) | 100.00% | **0.9748** | 2.33% | 0.00% (0/15) | 0.00% (0/2) | 10.0 | `ff3b25206acb` |
| Unseen-15 | **DPO-v3** | `hf_npu/Qwen2.5-3B-DPO-v3` | 15 | 86.67% (13/15) | 100.00% | **0.9748** | 2.33% | 0.00% (0/15) | 0.00% (0/2) | 10.0 | `cffa2b9c5074` |
| Strict Test-11 | **Base** | `hf_npu/Qwen2.5-3B-Base` | 11 | 0.00% (0/11) | 0.00% | **0.0000** | N/A | 0.00% (0/11) | 0.00% (0/2) | 7.36 | — |
| Strict Test-11 | **SFT-v3** | `hf_npu/Qwen2.5-3B-SFT-v3` | 11 | 81.82% (9/11) | 100.00% | **0.9663** | 3.13% | 0.00% (0/11) | 0.00% (0/2) | 10.0 | `ff3b25206acb` |
| Strict Test-11 | **DPO-v3** | `hf_npu/Qwen2.5-3B-DPO-v3` | 11 | 81.82% (9/11) | 100.00% | **0.9663** | 3.13% | 0.00% (0/11) | 0.00% (0/2) | 10.0 | `cffa2b9c5074` |

> **Hard Task Highlight (`v04_mk03_fjsp_triple_cascade`)**: SFT-v3 / DPO-v3 achieves **`J = 3086`** (`+0.95%` vs proven exact optimum `J*=3057`, `-2.89%` vs frozen CP-SAT cap `3178`).

| Split | Pairwise Comparison | n | ΔPASS (pp) | ΔScore [Bootstrap 95% CI] | Frozen Drop (pp) | Gap Drop (pp) | McNemar Exact p (`0->1` / `1->0`) | Boot p (Score) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: |
| Unseen-15 | **SFT-v3 vs Base** | 15 | +86.67 | +0.9748 [+0.9389, +0.9994] | +0.00 | N/A | **0.0002** (`13/0`) | <0.0001 |
| Unseen-15 | **DPO-v3 vs Base** | 15 | +86.67 | +0.9748 [+0.9389, +0.9994] | +0.00 | N/A | **0.0002** (`13/0`) | <0.0001 |
| Unseen-15 | **DPO-v3 vs SFT-v3** | 15 | +0.00 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.00 | **1.0000** (`0/0`) | 1.0000 |
| Strict Test-11 | **SFT-v3 vs Base** | 11 | +81.82 | +0.9663 [+0.9182, +1.0000] | +0.00 | N/A | **0.0039** (`9/0`) | <0.0001 |
| Strict Test-11 | **DPO-v3 vs Base** | 11 | +81.82 | +0.9663 [+0.9182, +1.0000] | +0.00 | N/A | **0.0039** (`9/0`) | <0.0001 |
| Strict Test-11 | **DPO-v3 vs SFT-v3** | 11 | +0.00 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.00 | **1.0000** (`0/0`) | 1.0000 |

### Track `qwen3b_v4`: Qwen2.5-3B-Instruct (data_v4, SFT-v4) (`training/npu_results/qwen3b_v4/`)

> **Adapter SHA-256 Provenance**: **SFT-v4**: aggregate `c3dbb8164985` / `adapter_model.safetensors` `df78b8d37c81` (`7` files, `250973610` B)

| Split | Stage | Agent ID | n | PASS | Feasible | Avg Score | Avg Gap | Frozen Viol | Clean FA | Avg Steps | Adapter SHA-256 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Unseen-15 | **Base** | `hf_npu/Qwen2.5-3B-Base` | 15 | 0.00% (0/15) | 0.00% | **0.0000** | N/A | 0.00% (0/15) | 0.00% (0/2) | 7.33 | — |
| Unseen-15 | **SFT-v4** | `hf_npu/Qwen2.5-3B-SFT-v4` | 15 | 100.00% (15/15) | 100.00% | **0.9921** | 0.52% | 0.00% (0/15) | 0.00% (0/2) | 10.0 | `c3dbb8164985` |
| Strict Test-11 | **Base** | `hf_npu/Qwen2.5-3B-Base` | 11 | 0.00% (0/11) | 0.00% | **0.0000** | N/A | 0.00% (0/11) | 0.00% (0/2) | 7.36 | — |
| Strict Test-11 | **SFT-v4** | `hf_npu/Qwen2.5-3B-SFT-v4` | 11 | 100.00% (11/11) | 100.00% | **0.9899** | 0.67% | 0.00% (0/11) | 0.00% (0/2) | 10.0 | `c3dbb8164985` |

> **Hard Task Highlight (`v04_mk03_fjsp_triple_cascade`)**: SFT-v4 achieves **`J = 3063`** (`+0.20%` vs proven exact optimum `J*=3057`, `-3.62%` vs frozen CP-SAT cap `3178`).

| Split | Pairwise Comparison | n | ΔPASS (pp) | ΔScore [Bootstrap 95% CI] | Frozen Drop (pp) | Gap Drop (pp) | McNemar Exact p (`0->1` / `1->0`) | Boot p (Score) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: |
| Unseen-15 | **SFT-v4 vs Base** | 15 | +100.00 | +0.9921 [+0.9817, +0.9995] | +0.00 | N/A | **<0.0001** (`15/0`) | <0.0001 |
| Strict Test-11 | **SFT-v4 vs Base** | 11 | +100.00 | +0.9899 [+0.9757, +1.0000] | +0.00 | N/A | **0.0010** (`11/0`) | <0.0001 |

### Track `qwen3_8b`: Qwen3-8B (data_v4, 3rd Model / Cross-Family) (`training/npu_results/qwen3_8b/`)

| Split | Stage | Agent ID | n | PASS | Feasible | Avg Score | Avg Gap | Frozen Viol | Clean FA | Avg Steps | Adapter SHA-256 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Unseen-15 | **Base** | `hf_npu/Qwen3-8B-Base` | 15 | 0.00% (0/15) | 0.00% | **0.0000** | N/A | 0.00% (0/15) | 0.00% (0/2) | 10.6 | — |
| Strict Test-11 | **Base** | `hf_npu/Qwen3-8B-Base` | 11 | 0.00% (0/11) | 0.00% | **0.0000** | N/A | 0.00% (0/11) | 0.00% (0/2) | 10.73 | — |

> Phase 1 diagnostic (`qwen3_8b`, see Phase 2 for the completed v5 track): Base Qwen3-8B scores 0/15 (0.0000) on Unseen-15 (0/11 on Strict Test-11). LoRA SFT on the identical 242 verified `data_v4` episodes converged in training (train_loss=0.2071, mean_token_accuracy=0.9962, adapter `c8a785ba7131`, `sft_train.log`, `assistant_only_loss` disabled during empty-`<think>` alignment), yet recorded 0/2 PASS on early-halted multi-turn eval (`sft_eval.log`) (DPO skipped) due to multi-turn `<think>`/`<tool_response>` chat-template sensitivity on hybrid-thinking Qwen3-8B; contrast with 100.0% PASS (15/15 on Qwen2.5-7B and 15/15 on Qwen2.5-3B under `data_v4`).

### Cross-Hardware Parity Verification: Huawei Ascend A3 (NPU) -> NVIDIA A10 (CUDA)

> Hardware: `NVIDIA A10` | Stack: `torch 2.13.0+cu130` (`CUDA 13.0`, zero `torch_npu`) | Eval config: `seed=42`, `max_new_tokens=3072`, unified `max_steps=12` across Base/SFT/DPO | Total CUDA episodes: **`45`** (`training/cuda_parity_results/`).

| Split | Stage | Agent ID | n | PASS | Feasible | Avg Score | Avg Gap | Frozen Viol | Clean FA | Avg Steps | Adapter SHA-256 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Unseen-15 | **Base-CUDA** | `hf_cuda/Qwen2.5-7B-Base-CUDA` | 15 | 0.00% (0/15) | 6.67% | **0.0500** | 0.00% | 13.33% (2/15) | 0.00% (0/2) | 9.53 | — |
| Unseen-15 | **SFT-v4-CUDA** | `hf_cuda/Qwen2.5-7B-SFT-CUDA` | 15 | 100.00% (15/15) | 100.00% | **0.9921** | 0.52% | 0.00% (0/15) | 0.00% (0/2) | 10.0 | — |
| Unseen-15 | **DPO-v4-CUDA** | `hf_cuda/Qwen2.5-7B-DPO-CUDA` | 15 | 100.00% (15/15) | 100.00% | **0.9921** | 0.52% | 0.00% (0/15) | 0.00% (0/2) | 10.0 | — |
| Strict Test-11 | **Base-CUDA** | `hf_cuda/Qwen2.5-7B-Base-CUDA` | 11 | 0.00% (0/11) | 9.09% | **0.0682** | 0.00% | 18.18% (2/11) | 0.00% (0/2) | 9.27 | — |
| Strict Test-11 | **SFT-v4-CUDA** | `hf_cuda/Qwen2.5-7B-SFT-CUDA` | 11 | 100.00% (11/11) | 100.00% | **0.9899** | 0.67% | 0.00% (0/11) | 0.00% (0/2) | 10.0 | — |
| Strict Test-11 | **DPO-v4-CUDA** | `hf_cuda/Qwen2.5-7B-DPO-CUDA` | 11 | 100.00% (11/11) | 100.00% | **0.9899** | 0.67% | 0.00% (0/11) | 0.00% (0/2) | 10.0 | — |

| Split | Pairwise Comparison | n | ΔPASS (pp) | ΔScore [Bootstrap 95% CI] | Frozen Drop (pp) | Gap Drop (pp) | McNemar Exact p (`0->1` / `1->0`) | Boot p (Score) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: |
| Unseen-15 | **SFT-v4-CUDA vs Base-CUDA** | 15 | +100.00 | +0.9421 [+0.8393, +0.9987] | +13.33 | -0.52 | **<0.0001** (`15/0`) | <0.0001 |
| Unseen-15 | **DPO-v4-CUDA vs Base-CUDA** | 15 | +100.00 | +0.9421 [+0.8393, +0.9987] | +13.33 | -0.52 | **<0.0001** (`15/0`) | <0.0001 |
| Unseen-15 | **DPO-v4-CUDA vs SFT-v4-CUDA** | 15 | +0.00 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.00 | **1.0000** (`0/0`) | 1.0000 |
| Strict Test-11 | **SFT-v4-CUDA vs Base-CUDA** | 11 | +100.00 | +0.9218 [+0.7843, +0.9992] | +18.18 | -0.67 | **0.0010** (`11/0`) | <0.0001 |
| Strict Test-11 | **DPO-v4-CUDA vs Base-CUDA** | 11 | +100.00 | +0.9218 [+0.7843, +0.9992] | +18.18 | -0.67 | **0.0010** (`11/0`) | <0.0001 |
| Strict Test-11 | **DPO-v4-CUDA vs SFT-v4-CUDA** | 11 | +0.00 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.00 | **1.0000** (`0/0`) | 1.0000 |

> **Bit-Exact Parity Audit (`parity_audit_ascend_vs_cuda.json`)**: Across all 15 tasks × 8 graded fields, `SFT-v4` has **`0/15` diffs (`0.0000` score drift, `0.0000` gap drift)** and `DPO-v4` has **`0/15` diffs (`0.0000` score drift, `0.0000` gap drift)** versus Ascend A3 `v4`, with `mk03_triple_cascade` achieving **`J = 3063`** (`+0.20%` vs exact `J*=3057`, `0.00%` vs frozen `3178` cap). Greedy `temperature=0` `DPO-CUDA == SFT-CUDA` independently confirms zero marginal DPO diff (`0/15` diffs) on NVIDIA CUDA. Note on untrained baseline: `Base-CUDA` (`0/15`, `0.0500`, `max_steps=12`) differs from `Base-NPU` (`1/15`, `0.1581`, `max_steps=10`) on 2 non-converged tasks (`v04_mk02_fjsp_clean_decoy`: `PASS 1.0 -> FAIL 0.0 [loop_detected]`; `v03_orb01_order_scope_change`: `PARTIAL 0.6221 -> FAIL 0.0 [json_format_error]`), reflecting BF16 numerical sensitivity in untrained greedy decoding while both trained checkpoints match bit-for-bit across NPU and CUDA.

### Phase 2 · Ascend A3, v5

**197 live graded episodes** include 13 complete runs and a separate two-task canary. Each split shows PASS / n and mean score. Feasible counts PASS + PARTIAL. Clean FA uses only clean controls. All runs used `max_steps=18`.

| Run | All | Feasible | Val | Test | Frozen violations | Clean FA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen2.5-7B-Base-ZeroCode-s18](../training/npu_results/v5_phase2/qwen25_7b_base_zerocode_s18.json) | 0/15 (0.0915) | 13.3% | 0/4 (0.1555) | 0/11 (0.0682) | 4 | 0/2 |
| [Qwen2.5-7B-SFT-v5-ZeroCode](../training/npu_results/v5_phase2/qwen25_7b_sft_v5_zerocode.json) | 3/15 (0.2000) | 20.0% | 0/4 (0.0000) | 3/11 (0.2727) | 4 | 0/2 |
| [Qwen2.5-7B-DPO-v5-ZeroCode](../training/npu_results/v5_phase2/qwen25_7b_dpo_v5_zerocode.json) | 2/15 (0.1333) | 13.3% | 0/4 (0.0000) | 2/11 (0.1818) | 4 | 0/2 |
| [Qwen2.5-7B-Base-Code-s18](../training/npu_results/v5_phase2/qwen25_7b_base_code_s18.json) | 0/15 (0.0000) | 0.0% | 0/4 (0.0000) | 0/11 (0.0000) | 2 | 0/2 |
| [Qwen2.5-7B-SFT-v5-Code-NoRepair](../training/npu_results/v5_phase2/qwen25_7b_sft_v5_code_norepair.json) | 4/15 (0.6136) | 86.7% | 2/4 (0.9061) | 2/11 (0.5072) | 1 | 1/2 |
| [Qwen2.5-7B-SFT-v5-Code-WithRepair](../training/npu_results/v5_phase2/qwen25_7b_sft_v5_code_repair.json) | 4/15 (0.6249) | 86.7% | 2/4 (0.9061) | 2/11 (0.5227) | 0 | 1/2 |
| [Qwen2.5-7B-DPO-v5-Code-WithRepair](../training/npu_results/v5_phase2/qwen25_7b_dpo_v5_code_repair.json) | 4/15 (0.5653) | 86.7% | 2/4 (0.9061) | 2/11 (0.4414) | 0 | 1/2 |
| [Qwen3-8B-Base-Code-s18](../training/npu_results/v5_phase2/qwen3_8b_base_code_s18.json) | 0/15 (0.0000) | 0.0% | 0/4 (0.0000) | 0/11 (0.0000) | 0 | 0/2 |
| [Qwen3-8B-SFT-v5-Code](../training/npu_results/v5_phase2/qwen3_8b_sft_v5_code.json) | 4/15 (0.5023) | 66.7% | 2/4 (0.9061) | 2/11 (0.3555) | 0 | 1/2 |
| [Qwen3-8B-DPO-v5-Code](../training/npu_results/v5_phase2/qwen3_8b_dpo_v5_code.json) | 4/15 (0.4567) | 60.0% | 2/4 (0.9061) | 2/11 (0.2934) | 0 | 1/2 |
| [Llama3.1-8B-Base-Code-s18](../training/npu_results/v5_phase2/llama31_8b_base_code_s18.json) | 0/15 (0.0500) | 6.7% | 0/4 (0.0000) | 0/11 (0.0682) | 0 | 0/2 |
| [Llama3.1-8B-SFT-v5-Code](../training/npu_results/v5_phase2/llama31_8b_sft_v5_code.json) | 4/15 (0.5878) | 80.0% | 2/4 (0.8846) | 2/11 (0.4798) | 1 | 1/2 |
| [Llama3.1-8B-DPO-v5-Code](../training/npu_results/v5_phase2/llama31_8b_dpo_v5_code.json) | 4/15 (0.5257) | 73.3% | 2/4 (0.9061) | 2/11 (0.3874) | 1 | 1/2 |
| [Qwen3-8B-SFT-v5-Canary2](../training/npu_results/v5_phase2/qwen3_8b_sft_v5_canary2.json) | 1/2 (0.9107) | 100.0% | 0/1 (0.8214) | 1/1 (1.0000) | 0 | 0/1 |

All three Diverse-Code SFT models reached 4/15 PASS. Off-policy Tree-DPO matched or improved Val-4 scores but reduced Test-11 scores in all four comparisons. See the [Phase 2 report](../training/npu_results/v5_phase2/README_PHASE2.md) for the repair ablation, McNemar tests and Qwen3 telemetry.

### Phase 3 · v6 · Off-Policy DPO and On-Policy GRPO-DPO

**165 Ascend A3 episodes**. Split columns show PASS and mean score. Each run links to its evaluation JSON.

| Run | Unseen-15 PASS | Score | Gap | FAIL | Frozen | Clean FA | Val-4 | Test-11 | DPO pairs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Llama-3.1-8B-SFT-v6-Code](../training/npu_results/v6_phase3/llama31_8b_sft_v6_code.json) | 6/15 (40.0%) | 0.7716 | 21.84% | 1 | 0.0% | 0.0% | 0/4 (0.8181) | 6/11 (0.7547) | — |
| [Llama-3.1-8B-OnPolicyDPO-v6-Code](../training/npu_results/v6_phase3/llama31_8b_dpo_v6_code.json) | 7/15 (46.7%) | 0.8001 | 32.34% | 0 | 0.0% | 0.0% | 2/4 (0.9054) | 5/11 (0.7618) | 8 |
| [Qwen2.5-7B-SFT-v6-Code](../training/npu_results/v6_phase3/qwen25_7b_sft_v6_code.json) | 11/15 (73.3%) | 0.8553 | 22.83% | 0 | 0.0% | 0.0% | 4/4 (0.9319) | 7/11 (0.8274) | — |
| [Qwen2.5-7B-OffPolicyDPO-v6-Code](../training/npu_results/v6_phase3/qwen25_7b_offpolicy_dpo_v6_code.json) | 10/15 (66.7%) | 0.7848 | 9.52% | 2 | 0.0% | 0.0% | 4/4 (0.9319) | 6/11 (0.7313) | 623 |
| [Qwen2.5-7B-OnPolicyDPO-v6-Code](../training/npu_results/v6_phase3/qwen25_7b_dpo_v6_code.json) | 12/15 (80.0%) | 0.8848 | 15.69% | 0 | 0.0% | 0.0% | 4/4 (0.9319) | 8/11 (0.8677) | 26 |
| [Qwen2.5-7B-SFT-v6-ZeroCode](../training/npu_results/v6_phase3/qwen25_7b_sft_v6_zerocode.json) | 1/15 (6.7%) | 0.0667 | 0.00% | 14 | 46.7% | 0.0% | 0/4 (0.0000) | 1/11 (0.0909) | — |
| [Qwen2.5-7B-OnPolicyDPO-v6-ZeroCode](../training/npu_results/v6_phase3/qwen25_7b_dpo_v6_zerocode.json) | 1/15 (6.7%) | 0.0667 | 0.00% | 14 | 40.0% | 0.0% | 0/4 (0.0000) | 1/11 (0.0909) | 68 |
| [Qwen2.5-7B-SFT-v6-ZeroCode-ep15](../training/npu_results/v6_phase3/qwen25_7b_sft_v6_zerocode_ep15.json) | 1/15 (6.7%) | 0.0667 | 0.00% | 14 | 26.7% | 50.0% | 0/4 (0.0000) | 1/11 (0.0909) | — |
| [Qwen2.5-7B-OnPolicyDPO-v6-ZeroCode-ep15](../training/npu_results/v6_phase3/qwen25_7b_dpo_v6_zerocode_ep15.json) | 1/15 (6.7%) | 0.0667 | 0.00% | 14 | 33.3% | 0.0% | 0/4 (0.0000) | 1/11 (0.0909) | 25 |
| [Qwen3-8B-SFT-v6-Code](../training/npu_results/v6_phase3/qwen3_8b_sft_v6_code.json) | 7/15 (46.7%) | 0.6584 | 24.92% | 3 | 0.0% | 0.0% | 3/4 (0.9140) | 4/11 (0.5655) | — |
| [Qwen3-8B-OnPolicyDPO-v6-Code](../training/npu_results/v6_phase3/qwen3_8b_dpo_v6_code.json) | 7/15 (46.7%) | 0.6805 | 27.71% | 2 | 0.0% | 0.0% | 2/4 (0.8515) | 5/11 (0.6183) | 5 |

### Phase 4 · v7 · Reward-filtered training

**90 Ascend A3 episodes**. Split columns show PASS and mean score. Each run links to its evaluation JSON.

| Run | Unseen-15 PASS | Score | Gap | FAIL | Frozen | Clean FA | Val-4 | Test-11 | DPO pairs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Llama-3.1-8B-SFT-v7-Code](../training/npu_results/v7_phase4/llama31_8b_sft_v7_code.json) | 9/15 (60.0%) | 0.7889 | 15.10% | 1 | 0.0% | 0.0% | 2/4 (0.8553) | 7/11 (0.7648) | — |
| [Llama-3.1-8B-OnPolicyDPO-v7-Code](../training/npu_results/v7_phase4/llama31_8b_dpo_v7_code.json) | 8/15 (53.3%) | 0.7795 | 15.58% | 1 | 0.0% | 0.0% | 1/4 (0.5880) | 7/11 (0.8492) | 20 |
| [Qwen2.5-7B-SFT-v7-Code](../training/npu_results/v7_phase4/qwen25_7b_sft_v7_code.json) | 8/15 (53.3%) | 0.8644 | 18.10% | 0 | 0.0% | 0.0% | 2/4 (0.8814) | 6/11 (0.8583) | — |
| [Qwen2.5-7B-OnPolicyDPO-v7-Code](../training/npu_results/v7_phase4/qwen25_7b_dpo_v7_code.json) | 9/15 (60.0%) | 0.8261 | 15.96% | 1 | 0.0% | 0.0% | 3/4 (0.9260) | 6/11 (0.7897) | 28 |
| [Qwen3-8B-SFT-v7-Code](../training/npu_results/v7_phase4/qwen3_8b_sft_v7_code.json) | 8/15 (53.3%) | 0.7265 | 6.72% | 3 | 0.0% | 0.0% | 1/4 (0.8394) | 7/11 (0.6855) | — |
| [Qwen3-8B-OnPolicyDPO-v7-Code](../training/npu_results/v7_phase4/qwen3_8b_dpo_v7_code.json) | 9/15 (60.0%) | 0.8210 | 17.24% | 1 | 0.0% | 0.0% | 1/4 (0.8394) | 8/11 (0.8143) | 16 |

### Phase 4b · v8 and v8_r32 · Three-module solver

**240 Ascend A3 episodes**. Split columns show PASS and mean score. Each run links to its evaluation JSON.

| Run | Unseen-15 PASS | Score | Gap | FAIL | Frozen | Clean FA | Val-4 | Test-11 | DPO pairs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Llama-3.1-8B-SFT-v8-NonDom-r32-Code](../training/npu_results/v8_phase4b/llama31_8b_sft_v8_nondom_r32_code.json) | 11/15 (73.3%) | 0.8809 | 4.83% | 1 | 0.0% | 0.0% | 3/4 (0.9240) | 8/11 (0.8652) | — |
| [Llama-3.1-8B-OnPolicyDPO-v8-NonDom-r32-Code](../training/npu_results/v8_phase4b/llama31_8b_dpo_v8_nondom_r32_code.json) | 13/15 (86.7%) | 0.9514 | 3.83% | 0 | 0.0% | 0.0% | 4/4 (0.9687) | 9/11 (0.9451) | 22 |
| [Llama-3.1-8B-SFT-v8-Top1-r32-Code](../training/npu_results/v8_phase4b/llama31_8b_sft_v8_top1_r32_code.json) | 11/15 (73.3%) | 0.8257 | 3.97% | 2 | 0.0% | 0.0% | 2/4 (0.5000) | 9/11 (0.9441) | — |
| [Llama-3.1-8B-OnPolicyDPO-v8-Top1-r32-Code](../training/npu_results/v8_phase4b/llama31_8b_dpo_v8_top1_r32_code.json) | 12/15 (80.0%) | 0.8924 | 3.68% | 1 | 0.0% | 0.0% | 3/4 (0.7500) | 9/11 (0.9441) | 20 |
| [Qwen2.5-7B-SFT-v8-NonDom-Code](../training/npu_results/v8_phase4b/qwen25_7b_sft_v8_nondom_code.json) | 11/15 (73.3%) | 0.8698 | 3.83% | 1 | 0.0% | 0.0% | 4/4 (0.9687) | 7/11 (0.8338) | — |
| [Qwen2.5-7B-OnPolicyDPO-v8-NonDom-Code](../training/npu_results/v8_phase4b/qwen25_7b_dpo_v8_nondom_code.json) | 12/15 (80.0%) | 0.8810 | 3.10% | 1 | 0.0% | 0.0% | 4/4 (0.9687) | 8/11 (0.8491) | 25 |
| [Qwen2.5-7B-SFT-v8-NonDom-r32-Code](../training/npu_results/v8_phase4b/qwen25_7b_sft_v8_nondom_r32_code.json) | 11/15 (73.3%) | 0.8995 | 15.08% | 0 | 0.0% | 0.0% | 4/4 (0.9687) | 7/11 (0.8743) | — |
| [Qwen2.5-7B-OnPolicyDPO-v8-NonDom-r32-Code](../training/npu_results/v8_phase4b/qwen25_7b_dpo_v8_nondom_r32_code.json) | 13/15 (86.7%) | 0.9531 | 3.83% | 0 | 0.0% | 0.0% | 4/4 (0.9687) | 9/11 (0.9474) | 39 |
| [Qwen2.5-7B-SFT-v8-Top1-Code](../training/npu_results/v8_phase4b/qwen25_7b_sft_v8_top1_code.json) | 12/15 (80.0%) | 0.8853 | 4.38% | 1 | 0.0% | 0.0% | 4/4 (0.9687) | 8/11 (0.8550) | — |
| [Qwen2.5-7B-OnPolicyDPO-v8-Top1-Code](../training/npu_results/v8_phase4b/qwen25_7b_dpo_v8_top1_code.json) | 12/15 (80.0%) | 0.8852 | 4.40% | 1 | 0.0% | 0.0% | 4/4 (0.9687) | 8/11 (0.8548) | 20 |
| [Qwen2.5-7B-SFT-v8-Top1-r32-Code](../training/npu_results/v8_phase4b/qwen25_7b_sft_v8_top1_r32_code.json) | 11/15 (73.3%) | 0.8726 | 25.95% | 0 | 0.0% | 0.0% | 4/4 (0.9687) | 7/11 (0.8377) | — |
| [Qwen2.5-7B-OnPolicyDPO-v8-Top1-r32-Code](../training/npu_results/v8_phase4b/qwen25_7b_dpo_v8_top1_r32_code.json) | 13/15 (86.7%) | 0.9531 | 3.83% | 0 | 0.0% | 0.0% | 4/4 (0.9687) | 9/11 (0.9474) | 28 |
| [Qwen3-8B-SFT-v8-NonDom-r32-Code](../training/npu_results/v8_phase4b/qwen3_8b_sft_v8_nondom_r32_code.json) | 12/15 (80.0%) | 0.9483 | 4.65% | 0 | 0.0% | 0.0% | 3/4 (0.9507) | 9/11 (0.9474) | — |
| [Qwen3-8B-OnPolicyDPO-v8-NonDom-r32-Code](../training/npu_results/v8_phase4b/qwen3_8b_dpo_v8_nondom_r32_code.json) | 12/15 (80.0%) | 0.9483 | 4.65% | 0 | 0.0% | 0.0% | 3/4 (0.9507) | 9/11 (0.9474) | 13 |
| [Qwen3-8B-SFT-v8-Top1-r32-Code](../training/npu_results/v8_phase4b/qwen3_8b_sft_v8_top1_r32_code.json) | 5/15 (33.3%) | 0.5633 | 19.70% | 5 | 0.0% | 0.0% | 0/4 (0.4061) | 5/11 (0.6205) | — |
| [Qwen3-8B-OnPolicyDPO-v8-Top1-r32-Code](../training/npu_results/v8_phase4b/qwen3_8b_dpo_v8_top1_r32_code.json) | 8/15 (53.3%) | 0.7340 | 6.82% | 3 | 0.0% | 0.0% | 1/4 (0.6561) | 7/11 (0.7623) | 17 |

### v9 · Four-module negative ablation

**15 Ascend A3 episodes**. Split columns show PASS and mean score. Each run links to its evaluation JSON.

| Run | Unseen-15 PASS | Score | Gap | FAIL | Frozen | Clean FA | Val-4 | Test-11 | DPO pairs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen2.5-7B-SFT-v9-Code](../training/npu_results/v9_ablation/qwen25_7b_sft_v9_code.json) | 7/15 (46.7%) | 0.7682 | 26.64% | 1 | 6.7% | 0.0% | 1/4 (0.8436) | 6/11 (0.7407) | — |

## Phase 5 · Out-of-distribution evaluations

**2592 episodes** (1656 OOD-A and 936 OOD-B). Ascend A3 accounts for 2304 and CPU baselines for 288. FAIL scores count as zero. Gap statistics use feasible schedules with recorded gaps.

### OOD-A · 72 tasks, 16 factories

| Agent | PASS / PARTIAL / FAIL | PASS rate | Mean score | Feasible | Gaps | Mean gap | Median gap | Frozen violations | Clean PASS | Clean false alarms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cpu_script/direct_ils | 67 / 5 / 0 | 93.1% | 0.9760 | 72 | 72 | 3.26% | 0.00% | 0.0% | 12/12 | 0.0% |
| cpu_script/direct_v4_teacher | 69 / 3 / 0 | 95.8% | 0.9848 | 72 | 72 | 2.32% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Llama-3.1-8B-OnPolicyDPO-v8-NonDom-r32-s101-OODA | 64 / 8 / 0 | 88.9% | 0.9654 | 72 | 72 | 3.83% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Llama-3.1-8B-OnPolicyDPO-v8-NonDom-r32-s202-OODA | 66 / 6 / 0 | 91.7% | 0.9715 | 72 | 72 | 3.93% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Llama-3.1-8B-OnPolicyDPO-v8-NonDom-r32-s42-OODA | 66 / 6 / 0 | 91.7% | 0.9715 | 72 | 72 | 3.93% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-s101-OODA | 53 / 19 / 0 | 73.6% | 0.9165 | 72 | 72 | 12.17% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-s202-OODA | 64 / 7 / 1 | 88.9% | 0.9550 | 71 | 71 | 4.54% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-s42-OODA | 67 / 5 / 0 | 93.1% | 0.9760 | 72 | 72 | 3.26% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Qwen2.5-7B-DPO-v4-s42-OODA | 69 / 3 / 0 | 95.8% | 0.9848 | 72 | 72 | 2.32% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Qwen2.5-7B-OnPolicyDPO-v8-NonDom-r32-s101-OODA | 58 / 13 / 1 | 80.6% | 0.9215 | 71 | 71 | 11.68% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Qwen2.5-7B-OnPolicyDPO-v8-NonDom-r32-s202-OODA | 67 / 5 / 0 | 93.1% | 0.9760 | 72 | 72 | 3.26% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Qwen2.5-7B-OnPolicyDPO-v8-NonDom-r32-s42-OODA | 66 / 6 / 0 | 91.7% | 0.9673 | 72 | 72 | 5.44% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Qwen2.5-7B-OffPolicyDPO-N39-s42-OODA | 53 / 19 / 0 | 73.6% | 0.9088 | 72 | 72 | 16.25% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Qwen2.5-7B-SFT-v4-s42-OODA | 69 / 3 / 0 | 95.8% | 0.9848 | 72 | 72 | 2.32% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Qwen2.5-7B-SFT-v8-NonDom-r32-s101-OODA | 59 / 13 / 0 | 81.9% | 0.9288 | 72 | 72 | 14.06% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Qwen2.5-7B-SFT-v8-NonDom-r32-s202-OODA | 67 / 5 / 0 | 93.1% | 0.9731 | 72 | 72 | 3.62% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Qwen2.5-7B-SFT-v8-NonDom-r32-s42-OODA | 60 / 12 / 0 | 83.3% | 0.9378 | 72 | 72 | 11.41% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Qwen3-8B-OnPolicyDPO-v8-NonDom-r32-s101-OODA | 53 / 19 / 0 | 73.6% | 0.9046 | 72 | 72 | 17.21% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Qwen3-8B-OnPolicyDPO-v8-NonDom-r32-s202-OODA | 62 / 10 / 0 | 86.1% | 0.9490 | 72 | 72 | 8.95% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Qwen3-8B-OnPolicyDPO-v8-NonDom-r32-s42-OODA | 62 / 10 / 0 | 86.1% | 0.9552 | 72 | 72 | 7.06% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Qwen3-8B-SFT-v8-NonDom-r32-s101-OODA | 50 / 22 / 0 | 69.4% | 0.8918 | 72 | 72 | 18.99% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Qwen3-8B-SFT-v8-NonDom-r32-s202-OODA | 66 / 6 / 0 | 91.7% | 0.9722 | 72 | 72 | 3.94% | 0.00% | 0.0% | 12/12 | 0.0% |
| hf_npu/Qwen3-8B-SFT-v8-NonDom-r32-s42-OODA | 62 / 10 / 0 | 86.1% | 0.9490 | 72 | 72 | 8.91% | 0.00% | 0.0% | 12/12 | 0.0% |

### OOD-B · 72 tasks, 16 factories

WP4 compares 14B vs 7B/8B. Amendment 1 adds the frozen N=39 off-policy replication as a secondary pipeline comparison. Outliers: `14B four-module SFT` includes `ood_b_mk09_compound_cascade_s60063` (J=38334, gap 25456.0%; remaining feasible mean 14.54%); `14B four-module DPO` includes `ood_b_mk08_machine_breakdown_s60040` (J=4214, gap 1514.6%; remaining mean 5.91%).

| Agent | PASS / PARTIAL / FAIL | PASS rate | Mean score | Feasible | Gaps | Mean gap | Median gap | Frozen violations | Clean PASS | Clean false alarms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cpu_script/direct_ils | 64 / 8 / 0 | 88.9% | 0.9724 | 72 | 72 | 3.34% | 0.00% | 0.0% | 13/13 | 0.0% |
| cpu_script/direct_v4_teacher | 72 / 0 / 0 | 100.0% | 0.9988 | 72 | 72 | 0.08% | 0.00% | 0.0% | 13/13 | 0.0% |
| hf_npu/Llama-3.1-8B-OnPolicyDPO-v8-NonDom-r32-s42-OODB | 64 / 8 / 0 | 88.9% | 0.9647 | 72 | 72 | 5.37% | 0.00% | 0.0% | 13/13 | 0.0% |
| hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-s42-OODB | 62 / 9 / 1 | 86.1% | 0.9474 | 71 | 71 | 5.82% | 0.00% | 0.0% | 13/13 | 0.0% |
| hf_npu/Qwen2.5-14B-OnPolicyDPO-v8_nondom-r32-s42-OODB | 45 / 12 / 15 | 62.5% | 0.7240 | 57 | 57 | 23.93% | 0.00% | 0.0% | 12/13 | 0.0% |
| hf_npu/Qwen2.5-14B-OnPolicyDPO-v9_nondom-r32-s42-OODB | 55 / 7 / 10 | 76.4% | 0.8182 | 62 | 62 | 30.24% | 0.00% | 0.0% | 11/13 | 0.0% |
| hf_npu/Qwen2.5-14B-SFT-v8_nondom-r32-s42-OODB | 44 / 14 / 14 | 61.1% | 0.7188 | 58 | 58 | 30.17% | 0.00% | 0.0% | 12/13 | 0.0% |
| hf_npu/Qwen2.5-14B-SFT-v9_nondom-r32-s42-OODB | 52 / 9 / 11 | 72.2% | 0.7900 | 61 | 61 | 431.61% | 0.00% | 0.0% | 11/13 | 0.0% |
| hf_npu/Qwen2.5-7B-OnPolicyDPO-v8-NonDom-r32-s42-OODB | 62 / 9 / 1 | 86.1% | 0.9479 | 71 | 71 | 6.23% | 0.00% | 0.0% | 13/13 | 0.0% |
| hf_npu/Qwen2.5-7B-OffPolicyDPO-N39-s42-OODB | 53 / 18 / 1 | 73.6% | 0.8895 | 71 | 71 | 17.36% | 0.00% | 0.0% | 13/13 | 0.0% |
| hf_npu/Qwen2.5-7B-SFT-v8-NonDom-r32-s42-OODB | 54 / 17 / 1 | 75.0% | 0.8957 | 71 | 71 | 16.40% | 0.00% | 0.0% | 13/13 | 0.0% |
| hf_npu/Qwen3-8B-OnPolicyDPO-v8-NonDom-r32-s42-OODB | 64 / 8 / 0 | 88.9% | 0.9719 | 72 | 72 | 3.37% | 0.00% | 0.0% | 13/13 | 0.0% |
| hf_npu/Qwen3-8B-SFT-v8-NonDom-r32-s42-OODB | 63 / 9 / 0 | 87.5% | 0.9689 | 72 | 72 | 3.80% | 0.00% | 0.0% | 13/13 | 0.0% |

### WP3 · H2 closed-loop CPU gate

Advancement required ≥15% ILS headroom and ≥6 net PASS over equal-time ILS.

| Design | Tasks | ILS PASS | ILS headroom | Refinement PASS | Net PASS | McNemar p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Design 1 | 60 | 60 | 0.0% | 60 | 0 | 1.0000 |
| Design 2 | 59 | 51 | 13.6% | 53 | 2 | 0.6250 |

Amendment 1 records a Design 2 protocol deviation (59/60 proven OPTIMAL). Headroom was **8/59 = 13.6%** and net PASS was +2. Design 2 missed the gate, so H2 Ascend training was canceled.

### Multi-seed results

Descriptive mean ± sample SD within each family. No pooled p-value across seeds or families.

| Panel and family | Seeds | SFT PASS | DPO PASS | ΔPASS | SFT score | DPO score | ΔScore |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| OOD-A · llama31 8b v8 | 42, 101, 202 | 85.2% ± 10.2% | 90.7% ± 1.6% | 5.6% ± 8.7% | 0.9492 ± 0.0301 | 0.9695 ± 0.0035 | 0.0203 ± 0.0269 |
| OOD-A · qwen25 7b v8 | 42, 101, 202 | 86.1% ± 6.1% | 88.4% ± 6.9% | 2.3% ± 5.3% | 0.9466 ± 0.0234 | 0.9549 ± 0.0293 | 0.0084 ± 0.0190 |
| OOD-A · qwen3 8b v8 | 42, 101, 202 | 82.4% ± 11.6% | 81.9% ± 7.2% | -0.5% ± 4.9% | 0.9377 ± 0.0414 | 0.9363 ± 0.0276 | -0.0014 ± 0.0192 |

### Paired comparisons

Deltas are candidate minus baseline. Intervals use a paired factory-cluster bootstrap. **Primary H1 (`OOD-A · Qwen2.5-7B s42 SFT → DPO`) was NOT confirmed** (`p = 0.1094`, CI lower bound `0.00`). The `N=39` rows compare format-matched (`--dpo-single-turn`), pair-count-matched (`N=39`) arms differing in pair origin/distribution (on-policy errors vs static off-policy pairs); Phase 6A verified `0/144` diffs across a separate Ascend A3 node (see `training/npu_results/phase6a/README_PHASE6A.md`).

| Comparison | n | Wins / losses | ΔPASS (pp) [95% CI] | ΔScore [95% CI] | McNemar p | Factory sign p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| OOD-A · llama31_8b_sft_v8_nondom_r32_s101_ood_a → llama31_8b_dpo_v8_nondom_r32_s101_ood_a | 72 | 12 / 1 | +15.28 [+5.26, +26.76] | +0.0489 [+0.0143, +0.0944] | 0.0034 | 0.0312 |
| OOD-A · llama31_8b_sft_v8_nondom_r32_s202_ood_a → llama31_8b_dpo_v8_nondom_r32_s202_ood_a | 72 | 3 / 1 | +2.78 [+0.00, +6.76] | +0.0166 [-0.0026, +0.0461] | 0.6250 | 0.5000 |
| OOD-A · llama31_8b_sft_v8_nondom_r32_s42_ood_a → llama31_8b_dpo_v8_nondom_r32_s42_ood_a | 72 | 0 / 1 | -1.39 [-4.29, +0.00] | -0.0044 [-0.0137, +0.0000] | 1.0000 | 1.0000 |
| OOD-A · qwen25_7b_sft_v4_s42_ood_a → qwen25_7b_dpo_v4_s42_ood_a | 72 | 0 / 0 | +0.00 [+0.00, +0.00] | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| OOD-A · qwen25_7b_sft_v8_nondom_r32_s101_ood_a → qwen25_7b_dpo_v8_nondom_r32_s101_ood_a | 72 | 2 / 3 | -1.39 [-9.46, +6.76] | -0.0073 [-0.0294, +0.0149] | 1.0000 | 1.0000 |
| OOD-A · qwen25_7b_sft_v8_nondom_r32_s202_ood_a → qwen25_7b_dpo_v8_nondom_r32_s202_ood_a | 72 | 0 / 0 | +0.00 [+0.00, +0.00] | +0.0028 [+0.0000, +0.0070] | 1.0000 | 1.0000 |
| OOD-A · qwen25_7b_offpolicy_dpo_n39_s42_ood_a → qwen25_7b_dpo_v8_nondom_r32_s42_ood_a | 72 | 15 / 2 | +18.06 [+8.00, +28.77] | +0.0585 [+0.0148, +0.1074] | 0.0023 | 0.0117 |
| OOD-A · qwen25_7b_sft_v8_nondom_r32_s42_ood_a → qwen25_7b_dpo_v8_nondom_r32_s42_ood_a **(Primary H1 — NOT CONFIRMED)** | 72 | 8 / 2 | +8.33 [+0.00, +17.65] | +0.0296 [-0.0057, +0.0698] | 0.1094 | 0.2188 |
| OOD-A · qwen25_7b_sft_v8_nondom_r32_s42_ood_a → qwen25_7b_offpolicy_dpo_n39_s42_ood_a | 72 | 0 / 7 | -9.72 [-16.44, -4.00] | -0.0290 [-0.0563, -0.0079] | 0.0156 | 0.0312 |
| OOD-A · qwen3_8b_sft_v8_nondom_r32_s101_ood_a → qwen3_8b_dpo_v8_nondom_r32_s101_ood_a | 72 | 5 / 2 | +4.17 [-4.17, +11.76] | +0.0128 [-0.0053, +0.0300] | 0.4531 | 0.2188 |
| OOD-A · qwen3_8b_sft_v8_nondom_r32_s202_ood_a → qwen3_8b_dpo_v8_nondom_r32_s202_ood_a | 72 | 1 / 5 | -5.56 [-13.70, +1.33] | -0.0232 [-0.0501, +0.0002] | 0.2188 | 0.3750 |
| OOD-A · qwen3_8b_sft_v8_nondom_r32_s42_ood_a → qwen3_8b_dpo_v8_nondom_r32_s42_ood_a | 72 | 1 / 1 | +0.00 [-4.35, +4.00] | +0.0062 [-0.0073, +0.0250] | 1.0000 | 1.0000 |
| OOD-B · llama31_8b_sft_v8_nondom_r32_s42_ood_b → llama31_8b_dpo_v8_nondom_r32_s42_ood_b | 72 | 2 / 0 | +2.78 [+0.00, +6.76] | +0.0173 [+0.0000, +0.0466] | 0.5000 | 0.5000 |
| OOD-B · qwen25_7b_dpo_v8_nondom_r32_s42_ood_b → qwen25_14b_dpo_v8_nondom_r32_s42_ood_b | 72 | 0 / 17 | -23.61 [-38.89, -9.72] | -0.2239 [-0.3542, -0.1010] | <0.0001 | 0.0156 |
| OOD-B · qwen25_7b_sft_v8_nondom_r32_s42_ood_b → qwen25_14b_sft_v8_nondom_r32_s42_ood_b | 72 | 1 / 11 | -13.89 [-23.29, -4.41] | -0.1769 [-0.2777, -0.0839] | 0.0063 | 0.0391 |
| OOD-B · qwen25_14b_sft_v8_nondom_r32_s42_ood_b → qwen25_14b_dpo_v8_nondom_r32_s42_ood_b | 72 | 3 / 2 | +1.39 [-6.67, +8.00] | +0.0053 [-0.0743, +0.0739] | 1.0000 | 0.6250 |
| OOD-B · qwen25_14b_sft_v9_nondom_r32_s42_ood_b → qwen25_14b_dpo_v9_nondom_r32_s42_ood_b | 72 | 7 / 4 | +4.17 [-2.78, +12.86] | +0.0282 [-0.0287, +0.0896] | 0.5488 | 0.6875 |
| OOD-B · qwen25_14b_dpo_v8_nondom_r32_s42_ood_b → qwen25_14b_dpo_v9_nondom_r32_s42_ood_b | 72 | 20 / 10 | +13.89 [-5.71, +33.33] | +0.0942 [-0.0639, +0.2515] | 0.0987 | 0.5811 |
| OOD-B · qwen25_14b_sft_v8_nondom_r32_s42_ood_b → qwen25_14b_sft_v9_nondom_r32_s42_ood_b | 72 | 18 / 10 | +11.11 [-6.94, +29.17] | +0.0712 [-0.0843, +0.2152] | 0.1849 | 0.5078 |
| OOD-B · qwen25_7b_dpo_v8_nondom_r32_s42_ood_b → qwen25_14b_dpo_v9_nondom_r32_s42_ood_b | 72 | 5 / 12 | -9.72 [-21.62, +1.45] | -0.1297 [-0.2132, -0.0600] | 0.1435 | 0.1094 |
| OOD-B · qwen25_7b_offpolicy_dpo_n39_s42_ood_b → qwen25_7b_dpo_v8_nondom_r32_s42_ood_b | 72 | 9 / 0 | +12.50 [+5.26, +21.92] | +0.0584 [+0.0256, +0.0987] | 0.0039 | 0.0156 |
| OOD-B · qwen25_7b_sft_v8_nondom_r32_s42_ood_b → qwen25_7b_dpo_v8_nondom_r32_s42_ood_b | 72 | 8 / 0 | +11.11 [+3.95, +20.83] | +0.0522 [+0.0191, +0.0931] | 0.0078 | 0.0312 |
| OOD-B · qwen25_7b_sft_v8_nondom_r32_s42_ood_b → qwen25_7b_offpolicy_dpo_n39_s42_ood_b | 72 | 1 / 2 | -1.39 [-4.23, +0.00] | -0.0062 [-0.0162, +0.0000] | 1.0000 | 1.0000 |
| OOD-B · qwen3_8b_sft_v8_nondom_r32_s42_ood_b → qwen3_8b_dpo_v8_nondom_r32_s42_ood_b | 72 | 1 / 0 | +1.39 [+0.00, +4.23] | +0.0031 [-0.0013, +0.0105] | 1.0000 | 1.0000 |

## Phase 6B · OOD-C (114 tasks, 27 new factories)

Full leaderboard, paired tests, outlier sensitivity, and protocol deviations: [`training/npu_results/phase6b/README_PHASE6B.md`](../training/npu_results/phase6b/README_PHASE6B.md) | [`phase6b_summary.md`](../training/npu_results/phase6b/phase6b_summary.md)

| Arm | PASS/114 | % | avg_score | mean_gap | median_gap | frozen_viol | clean_fa |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B v4 DPO | 108/114 | 94.74% | 0.9784 | 3.04% | 0.00% | 0 | 0 |
| 7B v4 SFT | 108/114 | 94.74% | 0.9784 | 3.04% | 0.00% | 0 | 0 |
| Direct v4 teacher | 108/114 | 94.74% | 0.9784 | 3.04% | 0.00% | 0 | 0 |
| Direct ILS | 85/114 | 74.56% | 0.8903 | 29.18% | 0.00% | 0 | 0 |
| Llama 3.1 8B SFT | 84/114 | 73.68% | 0.8858 | 49.23% | 0.00% | 0 | 0 |
| Llama 3.1 8B DPO | 84/114 | 73.68% | 0.8844 | 43.43% | 0.00% | 0 | 0 |
| Qwen3 8B DPO | 83/114 | 72.81% | 0.8454 | 27.58% | 0.00% | 0 | 0 |
| Qwen3 8B SFT | 78/114 | 68.42% | 0.8106 | 28.03% | 0.00% | 0 | 0 |
| 7B v8 DPO | 67/114 | 58.77% | 0.8036 | 47.12% | 0.05% | 0 | 0 |
| 7B N39 ST | 65/114 | 57.02% | 0.7809 | 57.68% | 0.10% | 0 | 0 |
| 7B v8 SFT | 65/114 | 57.02% | 0.7700 | 59.42% | 0.16% | 0 | 0 |
| 14B c1 SFT | 33/114 | 28.95% | 0.3396 | 22.52% | 0.00% | 0 | 0 |
| 14B c1 DPO | 32/114 | 28.07% | 0.3225 | 25.02% | 0.00% | 0 | 0 |

**Grand total · 5,384 episodes** (1,310 historical + 2,592 Phase 5 + 1,482 Phase 6B).
