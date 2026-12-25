# Disruption Notice — Dual Blackout (M0, M2) + 2 Delayed Lots + Urgent 3-Op Rush J_RUSH

- **Notification time (`t_disrupt`)**: `t = 166`
- **Machine breakdown**: `M0` failed; initial estimate `[185, 206)`. Check `maintenance_log.json` for confirmed windows.
- **Maintenance blackout**: `M2` has a confirmed interlock lockout; check `maintenance_log.json`.
- **Material delay**: lot `LOT-021` (export-grade wiring harness) for `J04` / `op_idx = 3` is held at customs. Forwarder initially quoted `t = 204`; verify authoritative ETA in `inventory_lots.csv`.
- **Material delay**: lot `LOT-022` (CNC carbide tooling insert) for `J00` / `op_idx = 2` is held at customs. Forwarder initially quoted `t = 225`; verify authoritative ETA in `inventory_lots.csv`.
- **Vessel advanced**: slot `SLOT-01` now closes at `t = 266` (previously `342`). Check `shipping_slots.csv`.
- **LC amendment**: `J08` has a new `due_date` of `266` (previously `305`).
- **New export rush order**: `J_RUSH` (`EXP-LA05-RUSH99`, region `EU-Rotterdam-LC`)
  - Release time: `t >= 166`; LC ship deadline (`due_date`): `335`; tardiness weight: `6`; vessel slot: `SLOT-10`
  - `op_idx = 0`: machine `M0`, duration `51`
  - `op_idx = 1`: machine `M2`, duration `47`
  - `op_idx = 2`: machine `M1`, duration `41`
- **Source type**: Synthesized Expert-Tier v0.4 event layered over OR-Library `la05`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 166` is **FROZEN**. Cross-check `maintenance_log.json`, `inventory_lots.csv`, `shipping_slots.csv`, and `baseline_schedule.csv` carefully, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
