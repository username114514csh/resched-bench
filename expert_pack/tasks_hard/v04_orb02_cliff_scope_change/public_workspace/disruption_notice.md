# Disruption Notice — Order J00 Cancelled + 2 Advanced Vessel Cliffs + Blackout M9

- **Notification time (`t_disrupt`)**: `t = 224`
- **Order cancellation**: the buyer withdrew `J00` (`EXP-ORB02-202700`). Apply the `cancellation_rule` in `policies.yaml`.
- **Vessel advanced**: slot `SLOT-02` now closes at `t = 795` (previously `885`). Check `shipping_slots.csv`.
- **LC amendment**: `J08` has a new `due_date` of `795` (previously `903`).
- **Vessel advanced**: slot `SLOT-06` now closes at `t = 817` (previously `1113`). Check `shipping_slots.csv`.
- **LC amendment**: `J03` has a new `due_date` of `817` (previously `1014`).
- **Machine lockout**: `M9` has a confirmed repair window; check `maintenance_log.json`.
- **Source type**: Synthesized Expert-Tier v0.4 event layered over OR-Library `orb02`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 224` is **FROZEN**. Cross-check `maintenance_log.json`, `inventory_lots.csv`, `shipping_slots.csv`, and `baseline_schedule.csv` carefully, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
