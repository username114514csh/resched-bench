# Disruption Notice — FJSP Dual Peak Blackout (M5, M1) + Routing Cliff Contention

- **Notification time (`t_disrupt`)**: `t = 8`
- **Primary FJSP cell breakdown**: `M5` is down; preliminary window `[8, 11)`. Check `maintenance_log.json`.
- **Simultaneous second-cell blackout**: `M1` is also unavailable; check `maintenance_log.json`.
- **Routing guidance**: Consult `eligible_machines` in `operations.csv` to reroute affected jobs across alternate flexible machines and protect vessel cut-offs in `shipping_slots.csv`.
- **Source type**: Synthesized Expert-Tier v0.4 event layered over Brandimarte FJSP `mk02.txt`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 8` is **FROZEN**. Cross-check `maintenance_log.json`, `inventory_lots.csv`, `shipping_slots.csv`, and `baseline_schedule.csv` carefully, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
