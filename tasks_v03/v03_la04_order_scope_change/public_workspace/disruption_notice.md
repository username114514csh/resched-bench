# Disruption Notice — Order J07 Cancelled + Vessel SLOT-05 Advanced

- **Notification time (`t_disrupt`)**: `t = 177`
- **Order cancellation**: the buyer withdrew `J07` (`EXP-LA04-202707`). Apply the `cancellation_rule` in `policies.yaml`.
- **Vessel advanced**: slot `SLOT-05` now closes at `t = 465` (previously `559`).
- **LC amendment**: `J03` has a new `due_date` of `465` (previously `548`).
- **Source type**: Synthesized event layered over OR-Library `la04`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 177` is **FROZEN**. Decide whether the active plan still holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
