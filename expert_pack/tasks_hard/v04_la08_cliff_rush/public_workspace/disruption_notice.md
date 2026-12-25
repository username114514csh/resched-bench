# Disruption Notice — Urgent 3-Op Rush J_RUSH + Blackout M0 + Tight Vessel Cliffs

- **Notification time (`t_disrupt`)**: `t = 310`
- **New export rush order**: `J_RUSH` (`EXP-LA08-RUSH99`, region `EU-Rotterdam-LC`)
  - Release time: `t >= 310`; LC ship deadline (`due_date`): `507`; tardiness weight: `6`; vessel slot: `SLOT-13`
  - `op_idx = 0`: machine `M4`, duration `49`
  - `op_idx = 1`: machine `M2`, duration `51`
  - `op_idx = 2`: machine `M3`, duration `54`
- **Confirmed maintenance lockout**: `M0` has a binding maintenance window in `maintenance_log.json`.
- **LC amendment**: `J12` has a new `due_date` of `832` (previously `866`).
- **LC amendment**: `J00` has a new `due_date` of `741` (previously `775`).
- **Source type**: Synthesized Expert-Tier v0.4 event layered over OR-Library `la08`

Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind of data. Every baseline operation with `start < 310` is **FROZEN**. Cross-check `maintenance_log.json`, `inventory_lots.csv`, `shipping_slots.csv`, and `baseline_schedule.csv` carefully, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.
