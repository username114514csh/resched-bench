# Operational Advisory — Advisory: Post-Horizon Maintenance Notice on M0 (No Conflict)

- **Notification time (`t_disrupt`)**: `t = 199`
- **Machine mentioned**: `M0`
- **Scheduled maintenance window**: `[671, 681)` (exclusive end)
- **Source type**: Synthesized clean-control advisory layered over OR-Library `la01`

Verify whether this notice conflicts with the active `baseline_schedule.csv`. **Do NOT unnecessarily alter unaffected operations.** If no conflict exists, preserve the exact baseline schedule in `revised_schedule.csv` (or leave it unchanged) and output `change_log.json` with `status: "no_change_needed"` and an empty `changes` list.
