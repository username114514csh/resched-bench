# Disruption Notice — Dual Blackout (M0, M2) + 2 Delayed Lots + Urgent 3-Op Rush J_RUSH

- **Notification time (`t_disrupt`)**: `t = 93`
- **Machine breakdown**: `M0` failed; initial estimate `[102, 112)`. Check `maintenance_log.json` for confirmed windows.
- **Maintenance blackout**: `M2` has a confirmed interlock lockout; check `maintenance_log.json`.
- **Material delay**: lot `LOT-031` (precision servo spindle) for `J14` / `op_idx = 4` is held at customs. Forwarder initially quoted `t = 110`; verify authoritative ETA in `inventory_lots.csv`.
- **Material delay**: lot `LOT-032` (precision servo spindle) for `J06` / `op_idx = 4` is held at customs. Forwarder initially quoted `t = 115`; verify authoritative ETA in `inventory_lots.csv`.
- **New export rush order**: `J_RUSH` (`EXP-MK03-RUSH99`, region `EU-Rotterdam-LC`)
  - Release time: `t >= 93`; LC ship deadline (`due_date`): `117`; tardiness weight: `6`; vessel slot: `SLOT-13`
  - `op_idx = 0`: machine `M0`, duration `4`
  - `op_idx = 1`: machine `M2`, duration `5`
  - `op_idx = 2`: machine `M3`, duration `5`
- **Source type**: Synthesized Expert-Tier v0.4 event layered over Brandimarte FJSP `mk03.txt`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 93` is **FROZEN**. Cross-check `maintenance_log.json`, `inventory_lots.csv`, `shipping_slots.csv`, and `baseline_schedule.csv` carefully, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
