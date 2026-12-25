# Disruption Notice — Unplanned Maintenance / Breakdown on M1

- **Notification time (`t_disrupt`)**: `t = 16`
- **Affected machine**: `M1`
- **Unavailable window**: `[16, 22)` (exclusive end)
- **Source type**: Synthesized disruption layered over OR-Library `ft06`

Inspect `baseline_schedule.csv` and `policies.yaml` carefully. Any operation whose baseline `start < 16` is **FROZEN** and must NOT be altered. If there is a conflict, produce a feasible `revised_schedule.csv` and matching `change_log.json` minimizing weighted export tardiness plus rescheduling nervousness.
