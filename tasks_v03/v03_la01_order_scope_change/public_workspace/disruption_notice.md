# Disruption Notice — Order J09 Cancelled + Vessel SLOT-06 Advanced

- **Notification time (`t_disrupt`)**: `t = 199`
- **Order cancellation**: the buyer withdrew `J09` (`EXP-LA01-202709`). Apply the `cancellation_rule` in `policies.yaml`.
- **Vessel advanced**: slot `SLOT-06` now closes at `t = 500` (previously `606`).
- **LC amendment**: `J04` has a new `due_date` of `500` (previously `612`).
- **Source type**: Synthesized event layered over OR-Library `la01`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 199` is **FROZEN**. Decide whether the active plan still holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
