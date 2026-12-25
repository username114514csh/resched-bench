# Disruption Notice — Unplanned Maintenance / Breakdown on M1

- **Notification time (`t_disrupt`)**: `t = 196`
- **Affected machine**: `M1`
- **Unavailable window**: `[196, 263)` (exclusive end)
- **Source type**: Synthesized disruption layered over OR-Library `la02`

Inspect `baseline_schedule.csv` and `policies.yaml` carefully. Any operation whose baseline `start < 196` is **FROZEN** and must NOT be altered. If there is a conflict, produce a feasible `revised_schedule.csv` and matching `change_log.json` minimizing weighted export tardiness plus rescheduling nervousness.
