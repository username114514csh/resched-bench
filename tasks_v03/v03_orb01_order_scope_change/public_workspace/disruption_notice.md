# Disruption Notice — Order J02 Cancelled + Vessel SLOT-08 Advanced

- **Notification time (`t_disrupt`)**: `t = 508`
- **Order cancellation**: the buyer withdrew `J02` (`EXP-ORB01-202702`). Apply the `cancellation_rule` in `policies.yaml`.
- **Vessel advanced**: slot `SLOT-08` now closes at `t = 769` (previously `956`).
- **LC amendment**: `J04` has a new `due_date` of `769` (previously `984`).
- **Source type**: Synthesized event layered over OR-Library `orb01`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 508` is **FROZEN**. Decide whether the active plan still holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
