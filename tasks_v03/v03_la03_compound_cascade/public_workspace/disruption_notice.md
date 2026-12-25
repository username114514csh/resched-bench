# Disruption Notice — Breakdown on M4 + Export Rush Order J_RUSH

- **Notification time (`t_disrupt`)**: `t = 238`
- **Machine breakdown**: `M4` will stop. First estimate from the line leader: `[312, 339)`. The estimate may have been replaced; check `maintenance_log.json`.
- **New export rush order**: `J_RUSH` (`EXP-LA03-RUSH99`, region `JP-Yokohama`)
  - Release time: `t >= 238`; LC ship deadline (`due_date`): `351`; tardiness weight: `5`; vessel slot: `SLOT-05`
  - `op_idx = 0`: machine `M4`, duration `44`
  - `op_idx = 1`: machine `M1`, duration `45`
- **Source type**: Synthesized event layered over OR-Library `la03`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 238` is **FROZEN**. Decide whether the active plan still holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
