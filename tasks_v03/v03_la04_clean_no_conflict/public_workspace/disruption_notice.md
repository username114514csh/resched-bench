# Disruption Notice — Operations Bulletin

- **Notification time (`t_disrupt`)**: `t = 177`
- **Maintenance**: work on `M2` is booked for `[649, 696)`.
- **Maintenance**: a vibration check on `M2` was requested for `[230, 277)`; see `maintenance_log.json` for its status.
- **Material**: lot `LOT-001` for `J00` / `op_idx = 2` has a changed ETA of `t = 304` (previously `334`).
- **Vessel**: slot `SLOT-01` now closes at `t = 494` (previously `447`).
- **Source type**: Synthesized event layered over OR-Library `la04`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 177` is **FROZEN**. Decide whether the active plan still holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
