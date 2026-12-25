# ReschedBench ↔ OpenDCAI/OmniaBench (Omnia 1.0 & Omnia 2.0) Alignment Specification

- **Upstream Repository**: `https://github.com/OpenDCAI/OmniaBench`
- **Verified Commit (`HEAD`)**: `788fa16e7b79ddd9894e49f74436dada4943beaa` (`Merge pull request #4 from York-Ho/v2.0`)
- **Exporter Implementation**: [`export_to_omnia_v2.py`](./export_to_omnia_v2.py) (Python stdlib-only, zero coupling to `resched_bench.*`)
- **Sample Output**: [`sample_omnia_export/`](./sample_omnia_export/)

---

## 1. Conceptual Alignment with Omnia 2.0 ("Proactive Problem Discovery")

Omnia 2.0 (`website-v2/index.html`, `website-v2/tasks.html`, `website-v2/contribute.html`) defines four core rules and a four-step evaluation protocol for long-horizon professional tasks. `ReschedBench` satisfies all four natively in the **Export-Manufacturing Production Rescheduling** domain (`Manufacturing > Production Supervisor`, OmniaBench taxonomy ID `20061`):

| Omnia 2.0 Principle (Upstream Source) | Upstream Definition | ReschedBench Realization |
| :--- | :--- | :--- |
| **Rule 01 · No hints** (`website-v2/index.html:277-281`) | Brief states goal, materials, and deliverables — never where, what, or whether something is wrong. | Workspace exposes `orders.csv`, `machines.json`, `operations.csv`, `baseline_schedule.csv`, `policies.yaml`, and an operational notice (`disruption_notice.md`). The exporter also synthesizes a strict zero-hint `instruction.md` brief that states goal, materials, freeze/objective policy, and deliverables without stating whether a conflict exists. |
| **Rule 02 · Evidence before edits** (`website-v2/index.html:282-286`) | Agents design their own checks, change only what evidence supports, and verify every fix. | Agents must cross-check `baseline_schedule.csv` intervals against notices and freeze cutoff `start < t_disrupt`, avoid touching unaffected operations (penalized by nervousness weight + fixed shift cost `shift_fixed_cost * num_moved_ops`), and emit an exact diff in `change_log.json` audited against `revised_schedule.csv`. |
| **Rule 03 · Clean controls** (`website-v2/index.html:287-291`) | Defect-free projects sit alongside defective ones; false alarms and needless edits are penalized equally. | Every factory family includes `clean_no_conflict` tasks (`ft06_clean_control`, `la01_clean_control`, etc.) where maintenance falls outside all scheduled machine intervals. With `scoring_thresholds.clean_exact_zero_edits=true`, any unnecessary schedule edit or `status != "no_change_needed"` fails the anti-false-alarm check. |
| **Rule 04 · Professional & verifiable** (`website-v2/index.html:292-296`) | Long-horizon work in real professional artifacts, graded by deterministic code checks + rubric review. | Backed by unmodified OR-Library JSP/FJSP benchmarks (`source_sha256` tracked), solved to hidden optimality (`J*`) via OR-Tools CP-SAT, graded by deterministic 6-hard-check + optimality-gap + diff-consistency code verifier plus weighted OmniaBench rubric items (`G1..G4`, `T1..T3`). |
| **Protocol Step 1 · Task validity** (`website-v2/tasks.html:338-341`) | Reference solution scores 100, trivial submission scores ~0, toggling defects flips only tied checks. | ReschedBench `calibrate` verifies 5 calibration fixtures per task (reference = `PASS`/1.0, untouched baseline = `FAIL` on defect / `PASS` on clean control, frozen-prefix violation = `FAIL`, bad `change_log` = penalized, alternative feasible schedule = admitted). |
| **Protocol Step 2–4 · Main eval, reliability, analyses** (`website-v2/tasks.html:342-355`) | `0–100` score + strict `pass@k` + reproducible deterministic code checks + failure-mode analyses (report vs. work disagreement, non-design trace corruption). | Reproducible SHA-256 `state_fingerprint` clean-room replay; explicit audit flags for `false_alarm`, `missed_defect`, `frozen_prefix_preserved`, and `artifact_report_consistent` (`change_log.json` vs `revised_schedule.csv`). |

---

## 2. Folder Layout Mapping (ReschedBench ↔ Omnia 2.0)

Upstream Omnia 2.0 task folder format verified at `website-v2/contribute.html:142-149`:

```text
Omnia 2.0 Standard Layout                 ReschedBench On-Disk Layout
─────────────────────────                 ───────────────────────────
<task-name>/                              tasks/<task_id>/ (or tasks_v03/<task_id>/)
├── instruction.md                        ├── public_workspace/disruption_notice.md + policies.yaml
├── task.toml                             ├── private_eval/task_spec.json (metadata + thresholds)
├── environment/                          ├── public_workspace/
│   ├── Dockerfile                        │   └── (Python 3.12 + stdlib / optional OR-Tools sandbox)
│   └── workspace/                        │       ├── orders.csv
│       ├── orders.csv                    │       ├── machines.json
│       ├── machines.json                 │       ├── operations.csv
│       ├── operations.csv                │       ├── baseline_schedule.csv
│       ├── baseline_schedule.csv         │       ├── disruption_notice.md
│       ├── disruption_notice.md          │       └── policies.yaml
│       └── policies.yaml                 └── private_eval/ (NEVER exposed to agent)
└── tests/  (private)                         ├── task_spec.json
    ├── verifier + reference                  └── reference_solution.json
```

---

## 3. Exact Field-by-Field Schema Alignment

### 3.1 Task Record (`omnia_v2_tasks.jsonl` ↔ OmniaBench `route2`/`route3`/`route1` & Omnia 2.0)

| Target Export Field | OmniaBench Upstream Reference | ReschedBench On-Disk Source | Semantics / Transformation |
| :--- | :--- | :--- | :--- |
| `global_id` | `evaluation/configs/routes.json`, `evaluation/runtime/result_evaluator.py:249-256` | Deterministic index `id_base + idx` (default `2100000+`) | Stable integer primary key for `task_domain_map.json` joins and `compute_scores.py`. |
| `task_id` | `evaluation/data/HF_DATASET_CARD.md:49` | `private_eval/task_spec.json → task_id` | Unique task identifier (e.g., `la01_breakdown`, `la01_clean_control`). |
| `env_id` | `evaluation/data/HF_DATASET_CARD.md:49`, `fixture_builder.py:32-34` | `f"reschedbench__{factory_id}"` | Groups sibling disruption scenarios sharing a factory instance (for leak-free factory-grouped splits). |
| `route` | `evaluation/configs/routes.json:4-59` | `"omnia_v2_proactive_solver"` (hybrid of `route1` FS + `route2` Solver + `route3` Verifier) | Identifies proactive problem-discovery scheduling route with deterministic solver verification. |
| `lang` | `HF_DATASET_CARD.md:56`, `task_solve_agent.py:140` | `"en"` | Language tag for evaluator templates (`RUBRIC_JUDGE_TEMPLATE_EN`). |
| `taxonomy` | `evaluation/data/taxonomy.json:20061,20064,20065,20099` | Mapped from `disruption.scenario` | Exact upstream IDs: `20061` (`Manufacturing > Production Supervisor`, `split="tob"`), with scenario-specific secondary mapping (`20064` Equipment Engineer for `machine_breakdown`, `20065` Supply Chain Specialist for `material_delay`, `20099` Supply Chain Manager for `export_rush_order`). |
| `capabilities` | `evaluation/scripts/compute_scores.py:25-36` (`CAPABILITIES`) | Derived from task type | Subset of the exact 10 upstream capability keys: `task_understanding`, `information_gathering`, `planning_decision_making`, `state_management`, `tool_use`, `code_programmatic_operations`, `data_analysis`, `reliability_safety`. |
| `task` | `HF_DATASET_CARD.md:50`, `website-v2/contribute.html:143` (`instruction.md`) | Synthesized from `public_workspace/policies.yaml` + `disruption_notice.md` | Agent-facing Omnia 2.0 zero-hint work request stating goal, materials, freeze cutoff (`start < t_disrupt`), objective formula, and required deliverables (`revised_schedule.csv`, `change_log.json`). |
| `fs_inputs` | `evaluation/runtime/adapters/fs/fixture_builder.py:20-50`, `HF_DATASET_CARD.md:57` | All files under `public_workspace/` (sorted relative paths) | List of `{input_id, path_hint, file_type, size_bytes, sha256}` compatible with `fixture_builder.extract_fs_inputs` + deterministic `workspace_sha256`. |
| `init_config` | `HF_DATASET_CARD.md:51`, `base_env.py:182` | `task_spec.json → instance` + `disruption` (public-safe fields) + `baseline_makespan` | Structured environment initialization parameters (factory, machine count, job/op counts, `t_disrupt`, `nervousness_weight`, `shift_fixed_cost`, `source_sha256`). |
| `rubrics` / `rubric_items` | `evaluation/runtime/result_evaluator.py:21-30,300-347` (`RUBRIC_FIELDS`) | Synthesized deterministically per scenario & clean-control flag | Weighted checklist (`G1..G4` General + `T1..T3` Task-Specific, points ∈ `{1, 2, 3}`) plus `rubric_count`, `rubric_total_score`, `general_rubric_score`, `task_specific_rubric_score` matching `_normalize_rubric_item` (`L307-325`). |
| `omnia_v2.proactive_discovery` | `website-v2/index.html:267-296`, `contribute.html:206-237` | `task_spec.json → disruption`, `scoring_thresholds`, `reference_solution.json` | Explicit Omnia 2.0 flags: `is_clean_control`, `expected_defect_present`, `expected_action_status` (`no_change_needed` vs `rescheduled`), `anti_false_alarm_strict`, `evidence_checks`, `deliverables`, `proposal_fields`. |
| `private_reference` | `website-v2/contribute.html:148` (`tests/ private`) | `private_eval/reference_solution.json` + `task_spec.json → disruption` | Hidden CP-SAT oracle (`optimal_objective` `J*`, `optimal_weighted_tardiness`, `optimal_num_moved_ops`, `optimal_total_shift`, `reference_change_log`, `provenance_sha256`). Stripped completely when `--public-only` is passed. |

### 3.2 Domain Map (`task_domain_map.json` ↔ `evaluation/data/task_domain_map.json`)

Emitted with the **exact 10-column schema** expected by `evaluation/scripts/compute_scores.py:55-96` (`load_domain_map`, `extract_level1_domain`, `extract_tob_toc_toe`):

```json
{
  "route": "omnia_v2_proactive_solver",
  "global_id": 2100004,
  "split": "tob",
  "taxonomy_id": 20061,
  "domain_l1_en": "Manufacturing",
  "domain_l1_zh": "制造业",
  "domain_l2_en": "Production Supervisor",
  "domain_l2_zh": "生产主管",
  "domain_path_en": "Manufacturing > Production Supervisor",
  "domain_path_zh": "制造业->生产主管"
}
```

### 3.3 Trajectory & Evaluation Record (`omnia_v2_trajectories.jsonl` ↔ `TaskSolveAgent` / `result_evaluator.py`)

| Target Export Field | OmniaBench Upstream Reference | ReschedBench Trajectory JSON Source | Notes |
| :--- | :--- | :--- | :--- |
| `task_info` | `task_solve_agent.py:135-145`, `compute_scores.py:70-108` | Joined from `task_id` + exported task metadata | Carries `global_id`, `task_id`, `env_id`, `domain`, `category` (`"TOB"`), `is_clean_control`. |
| `trajectory` | `base_env.py:239-243,399-413`, `task_solve_agent.py:267-278` | `steps[]` + `workspace_init_hash` | Step `0` records initial workspace hash snapshot; steps `1..N` map `{tool, args}` → `action: {name, arguments}` and `observation` → `{type: "tool", content: ...}` with `state_hash_before`/`state_hash_after`. |
| `messages` | `task_solve_agent.py:92-104,427` | Constructed from `task` + `steps[]` | Compatible with `result_evaluator._find_last_assistant_response` and ms-swift/SFT chat pipelines. |
| `init_state` / `final_state` | `run_eval.py:1027-1031`, `result_evaluator.py:990-995` | `workspace_init_hash`, `workspace_final_hash`, `verification` | Deterministic SHA-256 state anchors for clean-room replay audit. |
| `verifier_eval` | `result_evaluator.py:488-509` (`evaluate_verifier`) | `verification` dict | Maps `score` (`[0.0, 1.0]`), `score_100` (`[0.0, 100.0]`), `verdict` (`PASS`/`PARTIAL`/`FAIL`), `parse_success`, `verify_success`, `optimality_gap_pct`, `change_log_valid`, and per-check evidence. |
| `total_reward` / `score` | `result_evaluator.py:1032`, `compute_scores.py:42-52` | `score` (`0.0..1.0`) | Strict Omnia 2.0 `passed_strict = (verdict == "PASS" and score >= 1.0 - 1e-6)` alongside ReschedBench `PASS` tier (`verdict == "PASS"`). |
| `omnia_v2_audit` | `website-v2/tasks.html:353` (failure analyses) | Derived from `verification.checks[]` + `is_clean_control` | Explicit diagnostic booleans: `false_alarm`, `missed_defect`, `frozen_prefix_preserved`, `disruption_resolved`, `artifact_report_consistent`. |

### 3.4 Clean-Control Anti-False-Alarm Scoring Alignment

| Ground Truth (`is_clean_control`) | Agent Action | ReschedBench Verdict | Omnia 2.0 Audit Classification |
| :--- | :--- | :--- | :--- |
| `true` (no conflict) | Keeps `baseline_schedule.csv` identical (`0` moved ops) AND writes `change_log.json` with `status="no_change_needed"`, `changes=[]` | `PASS` (`score = 1.0`, `100/100`) | True Negative (`false_alarm = false`, `artifact_report_consistent = true`) |
| `true` (no conflict) | Edits any operation OR sets `status="rescheduled"` OR omits/mismatches `change_log.json` | `FAIL` / penalized (`clean_exact_zero_edits=true`) | **False Alarm** (`false_alarm = true`) — penalized symmetrically with missed defects per Omnia 2.0 Rule 03 |
| `false` (active defect) | Leaves baseline untouched or violates frozen prefix / downtime / precedence / overlap | `FAIL` (`score = 0.0`) | **Missed Defect / Infeasible Fix** (`missed_defect = true`) |
| `false` (active defect) | Feasible schedule, exact `change_log.json` diff, optimality gap `<= pass_gap_pct` (10%) | `PASS` (optimal `gap=0%` → `1.0` / `100`) | True Positive Verified Fix (`missed_defect = false`, `artifact_report_consistent = true`) |
| `false` (active defect) | Feasible schedule, gap in `(10%, 100%]` | `PARTIAL` (`0 < score < 1`) | Partial Fix (scored on `0–100` continuous scale; fails strict `100`-only pass@k) |

---

## 4. Known Scope Boundaries & Extension Hooks

1. **Multi-disruption / FJSP forward compatibility (`tasks_v03/`)**: `export_to_omnia_v2.py` inspects `task_spec.json` defensively (supporting optional `disruptions[]` compound lists, FJSP `eligible_machines` / `machine_options`, and varied clean-control scenario tags without importing `resched_bench.*`).
2. **OmniaBench 1.0 `eval_only` vs. Live Sandbox**: Because ReschedBench tasks run over a file workspace (`public_workspace/`) graded by an external OR-Tools CP-SAT verifier rather than an LLM-only mock class, `omnia_v2_tasks.jsonl` exports `fs_inputs` + `rubrics` + `verifier_spec` metadata for both Omnia 2.0 container harnesses and OmniaBench's `compute_scores.py` / `result_evaluator.py` reporting pipelines.
