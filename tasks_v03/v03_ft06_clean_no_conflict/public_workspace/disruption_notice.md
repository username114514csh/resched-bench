# Disruption Notice — Operations Bulletin

- **Notification time (`t_disrupt`)**: `t = 16`
- **Maintenance**: work on `M2` is booked for `[61, 67)`.
- **Maintenance**: a vibration check on `M5` was requested for `[38, 44)`; see `maintenance_log.json` for its status.
- **Material**: lot `LOT-008` for `J05` / `op_idx = 2` has a changed ETA of `t = 9` (previously `12`).
- **Vessel**: slot `SLOT-03` now closes at `t = 50` (previously `46`).
- **Source type**: Synthesized event layered over OR-Library `ft06`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 16` is **FROZEN**. Decide whether the active plan still holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
