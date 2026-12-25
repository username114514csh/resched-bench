# Disruption Notice — 15x8 FJSP Urgent 3-Op Rush + Dual Blackout (M0, M2)

- **Notification time (`t_disrupt`)**: `t = 87`
- **New export rush order**: `J_RUSH` (`EXP-MK03-RUSH99`, region `EU-Rotterdam-LC`)
  - Release time: `t >= 87`; LC ship deadline (`due_date`): `112`; tardiness weight: `6`; vessel slot: `SLOT-13`
  - `op_idx = 0`: machine `M3`, duration `5`
  - `op_idx = 1`: machine `M5`, duration `5`
  - `op_idx = 2`: machine `M1`, duration `5`
- **Dual cell blackouts**: `M0` and `M2` have confirmed maintenance windows in `maintenance_log.json`.
- **FJSP routing contention**: Reroute eligible operations in `operations.csv` to prevent cascading vessel cut-off misses.
- **Source type**: Synthesized Expert-Tier v0.4 event layered over Brandimarte FJSP `mk03.txt`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 87` is **FROZEN**. Cross-check `maintenance_log.json`, `inventory_lots.csv`, `shipping_slots.csv`, and `baseline_schedule.csv` carefully, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
