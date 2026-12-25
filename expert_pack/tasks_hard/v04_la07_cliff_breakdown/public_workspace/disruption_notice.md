# Disruption Notice — Dual Bottleneck Breakdown (M0, M3) + Razor LC Vessel Cliffs

- **Notification time (`t_disrupt`)**: `t = 240`
- **Primary breakdown**: `M0` has suffered a spindle failure; line lead preliminarily estimated `[240, 275)`. Check `maintenance_log.json` for confirmed windows.
- **Secondary blackout**: `M3` requires a confirmed hydraulic safety lockout; see `maintenance_log.json`.
- **Export vessel cliffs**: Multiple shipments sit within 0-6 hours of vessel cut-off with steep container rollover penalties in `shipping_slots.csv`.
- **Source type**: Synthesized Expert-Tier v0.4 event layered over OR-Library `la07`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 240` is **FROZEN**. Cross-check `maintenance_log.json`, `inventory_lots.csv`, `shipping_slots.csv`, and `baseline_schedule.csv` carefully, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
