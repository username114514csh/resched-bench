# Disruption Notice — Operations Bulletin

- **Notification time (`t_disrupt`)**: `t = 179`
- **Maintenance**: work on `M3` is booked for `[657, 705)`.
- **Maintenance**: a vibration check on `M1` was requested for `[440, 488)`; see `maintenance_log.json` for its status.
- **Material**: lot `LOT-010` for `J06` / `op_idx = 4` has a changed ETA of `t = 238` (previously `268`).
- **Vessel**: slot `SLOT-06` now closes at `t = 685` (previously `637`).
- **Source type**: Synthesized event layered over OR-Library `la03`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 179` is **FROZEN**. Decide whether the active plan still holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
