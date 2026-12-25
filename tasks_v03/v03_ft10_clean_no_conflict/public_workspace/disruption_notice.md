# Disruption Notice — Operations Bulletin

- **Notification time (`t_disrupt`)**: `t = 432`
- **Maintenance**: work on `M0` is booked for `[1057, 1134)`.
- **Maintenance**: a vibration check on `M6` was requested for `[734, 811)`; see `maintenance_log.json` for its status.
- **Material**: lot `LOT-003` for `J01` / `op_idx = 5` has a changed ETA of `t = 463` (previously `511`).
- **Vessel**: slot `SLOT-07` now closes at `t = 1076` (previously `999`).
- **Source type**: Synthesized event layered over OR-Library `ft10`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 432` is **FROZEN**. Decide whether the active plan still holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
