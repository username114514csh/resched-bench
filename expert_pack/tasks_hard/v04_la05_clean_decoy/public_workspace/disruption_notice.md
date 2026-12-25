# Disruption Notice — URGENT MULTI-ALERT OPERATIONS ESCALATION (Verify Before Acting)

- **Notification time (`t_disrupt`)**: `t = 177`
- **Escalation Alert 1 (Breakdown Report)**: Shift email flagged a critical spindle stop on `M0` around `[185, 232)` and a bearing failure on `M2` around `[187, 234)`. **Preliminary report only — verify binding `CONFIRMED` entries in `maintenance_log.json` and exact overlap with `baseline_schedule.csv`!**
- **Escalation Alert 2 (In-Horizon Confirmed Calibration)**: `M4` has a `CONFIRMED` maintenance entry `[379, 414)` during the active shift — check whether any operation on `M4` actually overlaps this window.
- **Escalation Alert (Customs Hold)**: Forwarder warned lot `LOT-007` (CNC carbide tooling insert, status `DELAYED`) for `J03` / `op_idx = 0` might slip to `t = 478`. Verify the authoritative `eta_time` in `inventory_lots.csv` against `baseline_schedule.csv`.
- **Escalation Alert (Customs Hold)**: Forwarder warned lot `LOT-008` (optical encoder assembly, status `DELAYED`) for `J03` / `op_idx = 1` might slip to `t = 537`. Verify the authoritative `eta_time` in `inventory_lots.csv` against `baseline_schedule.csv`.
- **Escalation Alert (Vessel Cut-Off)**: Port agent warned vessel `SLOT-01` (`MV Pacific Sovereign`) is under tight cut-off scrutiny; confirm authoritative `cutoff_time` in `shipping_slots.csv`.
- **Source type**: Synthesized Expert-Tier v0.4 event layered over OR-Library `la05`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 177` is **FROZEN**. Cross-check `maintenance_log.json`, `inventory_lots.csv`, `shipping_slots.csv`, and `baseline_schedule.csv` carefully, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
