# Disruption Notice — Dual Blackout (M1, M2) + 2 Delayed Lots + Rush J_RUSH + Order J13 Cancelled

- **Notification time (`t_disrupt`)**: `t = 431`
- **Machine breakdown**: `M1` stopped (prelim `[468, 501)`); `M2` also has a confirmed lockout. Verify in `maintenance_log.json`.
- **Material delay**: lot `LOT-003` (ceramic thermal insulator) for `J01` / `op_idx = 1` is delayed. Forwarder quoted `t = 481`; check `inventory_lots.csv`.
- **Material delay**: lot `LOT-031` (ceramic thermal insulator) for `J09` / `op_idx = 0` is delayed. Forwarder quoted `t = 493`; check `inventory_lots.csv`.
- **Order cancellation**: the buyer withdrew `J13` (`EXP-LA10-202713`). Apply the `cancellation_rule` in `policies.yaml`.
- **Vessel advanced**: slot `SLOT-05` now closes at `t = 869` (previously `981`). Check `shipping_slots.csv`.
- **LC amendment**: `J12` has a new `due_date` of `869` (previously `945`).
- **New export rush order**: `J_RUSH` (`EXP-LA10-RUSH99`, region `EU-Rotterdam-LC`)
  - Release time: `t >= 431`; LC ship deadline (`due_date`): `626`; tardiness weight: `6`; vessel slot: `SLOT-13`
  - `op_idx = 0`: machine `M1`, duration `47`
  - `op_idx = 1`: machine `M2`, duration `48`
  - `op_idx = 2`: machine `M3`, duration `52`
- **Source type**: Synthesized Expert-Tier v0.4 event layered over OR-Library `la10`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 431` is **FROZEN**. Cross-check `maintenance_log.json`, `inventory_lots.csv`, `shipping_slots.csv`, and `baseline_schedule.csv` carefully, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
