# Disruption Notice — Order J04 Cancelled + Vessel SLOT-04 Advanced

- **Notification time (`t_disrupt`)**: `t = 18`
- **Order cancellation**: the buyer withdrew `J04` (`EXP-MK01-202704`). Apply the `cancellation_rule` in `policies.yaml`.
- **Vessel advanced**: slot `SLOT-04` now closes at `t = 36` (previously `43`).
- **LC amendment**: `J05` has a new `due_date` of `36` (previously `42`).
- **Source type**: Synthesized event layered over Brandimarte FJSP `mk01.txt`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 18` is **FROZEN**. Decide whether the active plan still holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
