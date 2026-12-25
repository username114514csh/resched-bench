# Disruption Notice — Export Rush Order J_RUSH

- **Notification time (`t_disrupt`)**: `t = 196`
- **New export rush order**: `J_RUSH` (`EXP-LA02-RUSH99`, region `EU-Hamburg`)
  - Release time: `t >= 196`; LC ship deadline (`due_date`): `338`; tardiness weight: `5`; vessel slot: `SLOT-03`
  - `op_idx = 0`: machine `M3`, duration `59`
  - `op_idx = 1`: machine `M2`, duration `57`
- **Source type**: Synthesized event layered over OR-Library `la02`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 196` is **FROZEN**. Decide whether the active plan still holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
