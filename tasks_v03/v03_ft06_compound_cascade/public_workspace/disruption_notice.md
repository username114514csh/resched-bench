# Disruption Notice — Breakdown on M3 + Customs Hold on LOT-004

- **Notification time (`t_disrupt`)**: `t = 16`
- **Machine breakdown**: `M3` will stop. First estimate from the line leader: `[17, 20)`. The estimate may have been replaced; check `maintenance_log.json`.
- **Material delay**: lot `LOT-004` (packaging film) for `J02` / `op_idx = 4` is held at customs. The forwarder first quoted `t = 32`; the live ETA is in `inventory_lots.csv`.
- **Source type**: Synthesized event layered over OR-Library `ft06`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 16` is **FROZEN**. Decide whether the active plan still holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
