# Disruption Notice — Unplanned Maintenance / Breakdown on M2

- **Notification time (`t_disrupt`)**: `t = 199`
- **Affected machine**: `M2`
- **Unavailable window**: `[206, 232)` (exclusive end)
- **Source type**: Synthesized disruption layered over OR-Library `la01`

Inspect `baseline_schedule.csv` and `policies.yaml` carefully. Any operation whose baseline `start < 199` is **FROZEN** and must NOT be altered. If there is a conflict, produce a feasible `revised_schedule.csv` and matching `change_log.json` minimizing weighted export tardiness plus rescheduling nervousness.
