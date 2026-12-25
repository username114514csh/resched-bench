# Disruption Notice — Urgent Export Rush Order (LC Deadline Insertion)

- **Notification time (`t_disrupt`)**: `t = 16`
- **New export rush order**: `J_RUSH` (`EXP-FT06-RUSH99`, region `EU-Rotterdam-LC`)
- **Release time**: `t >= 16`
- **LC ship deadline (`due_date`)**: `t <= 28`
- **Tardiness penalty weight**: `5` per hour late
- **Routing**:
  - `op_idx = 0`: machine `M3`, duration `5`
  - `op_idx = 1`: machine `M4`, duration `5`
- **Source type**: Synthesized disruption layered over OR-Library `ft06`

All baseline operations with `start < 16` are **FROZEN**. Integrate `J_RUSH` into `revised_schedule.csv` (updating all rows including `J_RUSH`) and document every moved or added operation in `change_log.json`.
