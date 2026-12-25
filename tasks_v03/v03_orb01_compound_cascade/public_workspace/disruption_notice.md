# Disruption Notice — Breakdown on M4 + Customs Hold on LOT-015

- **Notification time (`t_disrupt`)**: `t = 508`
- **Machine breakdown**: `M4` will stop. First estimate from the line leader: `[577, 639)`. The estimate may have been replaced; check `maintenance_log.json`.
- **Material delay**: lot `LOT-015` (PCB controller) for `J00` / `op_idx = 1` is held at customs. The forwarder first quoted `t = 755`; the live ETA is in `inventory_lots.csv`.
- **Source type**: Synthesized event layered over OR-Library `orb01`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 508` is **FROZEN**. Decide whether the active plan still holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
