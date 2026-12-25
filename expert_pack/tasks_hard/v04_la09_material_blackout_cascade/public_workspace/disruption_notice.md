# Disruption Notice — Triple Customs Material Hold + Dual Blackout (M1, M3)

- **Notification time (`t_disrupt`)**: `t = 361`
- **Material delay**: lot `LOT-031` (precision servo spindle) for `J01` / `op_idx = 1` is held at port customs. Forwarder preliminarily quoted `t = 418`; check authoritative ETA in `inventory_lots.csv`.
- **Material delay**: lot `LOT-032` (high-pressure valve manifold) for `J07` / `op_idx = 1` is held at port customs. Forwarder preliminarily quoted `t = 494`; check authoritative ETA in `inventory_lots.csv`.
- **Material delay**: lot `LOT-033` (precision servo spindle) for `J11` / `op_idx = 1` is held at port customs. Forwarder preliminarily quoted `t = 506`; check authoritative ETA in `inventory_lots.csv`.
- **Maintenance blackouts**: `M1` and `M3` have confirmed maintenance windows in `maintenance_log.json`.
- **Source type**: Synthesized Expert-Tier v0.4 event layered over OR-Library `la09`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 361` is **FROZEN**. Cross-check `maintenance_log.json`, `inventory_lots.csv`, `shipping_slots.csv`, and `baseline_schedule.csv` carefully, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
