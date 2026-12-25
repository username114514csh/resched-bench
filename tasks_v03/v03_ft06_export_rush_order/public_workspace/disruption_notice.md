# Disruption Notice — Export Rush Order J_RUSH

- **Notification time (`t_disrupt`)**: `t = 16`
- **New export rush order**: `J_RUSH` (`EXP-FT06-RUSH99`, region `GCC-JebelAli`)
  - Release time: `t >= 16`; LC ship deadline (`due_date`): `27`; tardiness weight: `5`; vessel slot: `SLOT-03`
  - `op_idx = 0`: machine `M5`, duration `5`
  - `op_idx = 1`: machine `M3`, duration `4`
- **Source type**: Synthesized event layered over OR-Library `ft06`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 16` is **FROZEN**. Decide whether the active plan still holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
