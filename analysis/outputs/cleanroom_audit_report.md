# ReschedBench Independent 3-Gate Clean-Room Audit Report

> Overall Status: **PASS** | Read-only audit across `31` tasks (`tasks/` + `tasks_v03/`)

## Gate Summary

| Gate | Scope | Status | Key Metric |
| :--- | :--- | :---: | :--- |
| **Gate 1**: Public vs Private Leakage Scan | 31 tasks | **PASS** | 0 hard leaks, 1 soft notes |
| **Gate 2**: Deterministic Reset Fingerprints | 31 tasks × 3 dirty cycles + snapshot/restore | **PASS** | 31/31 exact SHA-256 match |
| **Gate 3**: Factory Inventory & Split Isolation | 24 `tasks_v03/` tasks (10 factories) | **PASS** | 0 errors, 1 warnings |

## Gate 1 Details: Public vs Private Leakage Scan

- Checked every file inside `public_workspace/` against `ALLOWED_PUBLIC_FILES`, 8 forbidden path/engine terms (`private_eval`, `ortools`, `cp_sat`, etc.), 15 forbidden answer/schema keys, `provenance_sha256`, labeled optimal scores, `reference_change_log`, and serialized `reference_schedule` diffs.
- Result: **31/31 PASS**, **0 hard leaks**, **1 soft informational notes**.

### Soft Informational Notes
- `v03_la01_order_scope_change`: optimal_is_baseline_subset_zero_moves@baseline_schedule.csv

## Gate 2 Details: Deterministic Workspace Reset Fingerprint Consistency

- For every task, verified `compute_dir_fingerprint(public_workspace) == initial reset == 3 dirty-then-reset cycles == snapshot/restore`.
- Result: **31/31 bit-for-bit identical**.

## Gate 3 Details: Factory-Source Inventory & Leakage-Free Split Audit (`tasks_v03/`)

- Total `tasks_v03/` tasks: **24** across **10** unique source factories (zero SHA-256 aliasing).
- Scenario distribution: `clean_no_conflict`=4, `compound_cascade`=4, `export_rush_order`=4, `machine_breakdown`=4, `material_delay`=4, `order_scope_change`=4

### Source Factory Inventory

| Factory | Source Path | Size | Type | SHA-256 (prefix) | Raw Match | Tasks | Scenarios |
| :--- | :--- | :---: | :---: | :--- | :---: | ---: | :--- |
| `abz5` | `data/orlib_raw/abz5` | 10x10 | JSP | `bd8afe85d188` | YES | 2 | export_rush_order, material_delay |
| `ft06` | `data/orlib_raw/ft06` | 6x6 | JSP | `fee212360082` | YES | 4 | clean_no_conflict, compound_cascade, export_rush_order, material_delay |
| `ft10` | `data/orlib_raw/ft10` | 10x10 | JSP | `eff0a40841b2` | YES | 2 | clean_no_conflict, machine_breakdown |
| `la01` | `data/orlib_raw/la01` | 10x5 | JSP | `37a1de180c91` | YES | 3 | compound_cascade, machine_breakdown, order_scope_change |
| `la02` | `data/orlib_raw/la02` | 10x5 | JSP | `dc608b07a2ce` | YES | 2 | export_rush_order, material_delay |
| `la03` | `data/orlib_raw/la03` | 10x5 | JSP | `80d0b6b1fd83` | YES | 2 | clean_no_conflict, compound_cascade |
| `la04` | `data/orlib_raw/la04` | 10x5 | JSP | `7e012cda44a4` | YES | 3 | clean_no_conflict, material_delay, order_scope_change |
| `la06` | `data/orlib_raw/la06` | 15x5 | JSP | `5b717141d149` | YES | 2 | export_rush_order, machine_breakdown |
| `mk01` | `data/fjsp_raw/mk01.txt` | 10x6 | FJSP | `449ada8093e0` | YES | 2 | machine_breakdown, order_scope_change |
| `orb01` | `data/orlib_raw/orb01` | 10x10 | JSP | `a8cdf6a75255` | YES | 2 | compound_cascade, order_scope_change |

### Verified Disjoint Train / Val / Test Split (Factory- & SHA-256-Grouped)

| Split | Factories | Tasks | FJSP | Scenarios Covered |
| :--- | :--- | ---: | :---: | :--- |
| `train` | `abz5`, `ft06`, `la01`, `la02`, `la03`, `la04` | 16 | NO | clean_no_conflict:3, compound_cascade:3, export_rush_order:3, machine_breakdown:1, material_delay:4, order_scope_change:2 |
| `val` | `la06`, `orb01` | 4 | NO | compound_cascade:1, export_rush_order:1, machine_breakdown:1, order_scope_change:1 |
| `test` | `ft10`, `mk01` | 4 | YES | clean_no_conflict:1, machine_breakdown:2, order_scope_change:1 |

### Legacy Split Manifest Audit (`demo_outputs/bench_split_manifest.json`)
- Status: **PASS** | `train=['ft06']` | `heldout=['la01', 'la02']` (disjoint).

### Governance Warnings
- cross_suite_factory_overlap: legacy tasks/ shares ['ft06', 'la01', 'la02'] with tasks_v03/ — do NOT mix legacy tasks/ train with tasks_v03/ val/test unless grouped by factory_id.
