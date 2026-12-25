# Disruption Notice — URGENT MULTI-ALERT OPERATIONS ESCALATION (Verify Before Acting)

- **Notification time (`t_disrupt`)**: `t = 8`
- **Escalation Alert 1 (Breakdown Report)**: Shift email flagged a critical spindle stop on `M5` around `[8, 11)` and a bearing failure on `M1` around `[9, 12)`. **Preliminary report only — verify binding `CONFIRMED` entries in `maintenance_log.json` and exact overlap with `baseline_schedule.csv`!**
- **Escalation Alert 2 (In-Horizon Confirmed Calibration)**: `M2` has a `CONFIRMED` maintenance entry `[21, 23)` during the active shift — check whether any operation on `M2` actually overlaps this window.
- **Escalation Alert (Customs Hold)**: Forwarder warned lot `LOT-010` (automotive IGBT module, status `DELAYED`) for `J04` / `op_idx = 3` might slip to `t = 22`. Verify the authoritative `eta_time` in `inventory_lots.csv` against `baseline_schedule.csv`.
- **Escalation Alert (Customs Hold)**: Forwarder warned lot `LOT-014` (optical encoder assembly, status `DELAYED`) for `J06` / `op_idx = 4` might slip to `t = 34`. Verify the authoritative `eta_time` in `inventory_lots.csv` against `baseline_schedule.csv`.
- **Escalation Alert (Vessel Cut-Off)**: Port agent warned vessel `SLOT-07` (`MV Coral Frontier`) is under tight cut-off scrutiny; confirm authoritative `cutoff_time` in `shipping_slots.csv`.
- **Source type**: Synthesized Expert-Tier v0.4 event layered over Brandimarte FJSP `mk02.txt`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 8` is **FROZEN**. Cross-check `maintenance_log.json`, `inventory_lots.csv`, `shipping_slots.csv`, and `baseline_schedule.csv` carefully, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
