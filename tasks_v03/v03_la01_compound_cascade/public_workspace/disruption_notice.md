# Disruption Notice — Breakdown on M3 + Export Rush Order J_RUSH

- **Notification time (`t_disrupt`)**: `t = 199`
- **Machine breakdown**: `M3` will stop. First estimate from the line leader: `[226, 262)`. The estimate may have been replaced; check `maintenance_log.json`.
- **New export rush order**: `J_RUSH` (`EXP-LA01-RUSH99`, region `ASEAN-Haiphong`)
  - Release time: `t >= 199`; LC ship deadline (`due_date`): `318`; tardiness weight: `5`; vessel slot: `SLOT-01`
  - `op_idx = 0`: machine `M3`, duration `40`
  - `op_idx = 1`: machine `M0`, duration `51`
- **Source type**: Synthesized event layered over OR-Library `la01`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 199` is **FROZEN**. Decide whether the active plan still holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
