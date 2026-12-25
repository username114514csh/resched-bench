# Disruption Notice — Dual Blackout (M5, M9) + 2 Delayed Lots + Urgent 3-Op Rush J_RUSH

- **Notification time (`t_disrupt`)**: `t = 322`
- **Machine breakdown**: `M5` failed; initial estimate `[372, 403)`. Check `maintenance_log.json` for confirmed windows.
- **Maintenance blackout**: `M9` has a confirmed interlock lockout; check `maintenance_log.json`.
- **Material delay**: lot `LOT-001` (export-grade wiring harness) for `J00` / `op_idx = 3` is held at customs. Forwarder initially quoted `t = 386`; verify authoritative ETA in `inventory_lots.csv`.
- **Material delay**: lot `LOT-021` (export-grade wiring harness) for `J02` / `op_idx = 6` is held at customs. Forwarder initially quoted `t = 407`; verify authoritative ETA in `inventory_lots.csv`.
- **New export rush order**: `J_RUSH` (`EXP-ORB02-RUSH99`, region `EU-Rotterdam-LC`)
  - Release time: `t >= 322`; LC ship deadline (`due_date`): `515`; tardiness weight: `6`; vessel slot: `SLOT-10`
  - `op_idx = 0`: machine `M5`, duration `52`
  - `op_idx = 1`: machine `M9`, duration `45`
  - `op_idx = 2`: machine `M1`, duration `51`
- **Source type**: Synthesized Expert-Tier v0.4 event layered over OR-Library `orb02`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 322` is **FROZEN**. Cross-check `maintenance_log.json`, `inventory_lots.csv`, `shipping_slots.csv`, and `baseline_schedule.csv` carefully, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
