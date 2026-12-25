# Disruption Notice — Export Rush Order J_RUSH

- **Notification time (`t_disrupt`)**: `t = 556`
- **New export rush order**: `J_RUSH` (`EXP-ABZ5-RUSH99`, region `US-LongBeach`)
  - Release time: `t >= 556`; LC ship deadline (`due_date`): `768`; tardiness weight: `5`; vessel slot: `SLOT-06`
  - `op_idx = 0`: machine `M9`, duration `88`
  - `op_idx = 1`: machine `M5`, duration `85`
- **Source type**: Synthesized event layered over OR-Library `abz5`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 556` is **FROZEN**. Decide whether the active plan still holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
