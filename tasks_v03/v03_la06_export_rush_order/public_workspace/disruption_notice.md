# Disruption Notice — Export Rush Order J_RUSH

- **Notification time (`t_disrupt`)**: `t = 416`
- **New export rush order**: `J_RUSH` (`EXP-LA06-RUSH99`, region `US-LongBeach`)
  - Release time: `t >= 416`; LC ship deadline (`due_date`): `543`; tardiness weight: `5`; vessel slot: `SLOT-10`
  - `op_idx = 0`: machine `M0`, duration `54`
  - `op_idx = 1`: machine `M2`, duration `47`
- **Source type**: Synthesized event layered over OR-Library `la06`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 416` is **FROZEN**. Decide whether the active plan still holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
