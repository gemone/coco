# coco-work-guard

The work-guard plugin: the shipped `TurnSpec.turn_guard` strategy. It reads the
loop's snapshot of the turn and returns a nudge or a stop when the turn repeats
itself or overruns its budget.

The guard is stateless per turn: every rule reads the snapshot it is handed, so
two turns never share history. One nudge is allowed per turn; the stop rules
apply only after that nudge, ending a turn that did not change course. A
wall-clock stop additionally requires a no-progress streak -- time alone is not
evidence of being stuck. The wall-clock nudge is suppressed while background
jobs are running: a turn waiting on a background task is working, not stuck.
Calls made while a background job runs do not advance the repeat count for the
same reason: polling the same running task is the intended way to watch it, not
a stall, and neither does a read answered with the unchanged-digest line --
the tool charged nothing for it -- but only for three reads of one call:
beyond that a re-read loop is a loop, and the record counts again. A round
whose every result is a refusal or an error counts as no progress like any
empty round: a model refused round after round is stuck, whatever the reason.
The refusal and error wrappers are the shared `coco.api.hooks.TOOL_REFUSAL_PREFIXES`
-- `(error:`, `(invalid arguments`, `(unknown tool`, `(denied`, `(auto-review
denied`, `(auto-review escalated` and `(auto-review unavailable` -- plus the
timeout and legacy `(refused` markers, so an auto-review denial or a no-UI
escalation grows the no-progress streak like a policy refusal does.

| Signal | Nudge | Stop (after the nudge) |
| --- | --- | --- |
| Consecutive no-progress rounds | `no_progress` at `no_progress_nudge` | `no_progress_stop` at `no_progress_stop` |
| Largest repeat count of one `(tool, args)` pair | `repeat` at `repeat_nudge` | `repeat_stop` at `repeat_stop` |
| Elapsed time | `wall_clock` at `wall_nudge_seconds` | `wall_clock_stop` at `wall_stop_seconds`, with a streak of at least 1 |
| Round budget | `round_budget` at `ceil(max_rounds * soft_round_ratio)` | -- |

The nudge text asks the model to change the tool, the arguments, or answer from
the evidence it already has.

## Configuration

```yaml
work-guard:
  enabled: true
  no_progress_nudge: 2
  no_progress_stop: 3
  repeat_nudge: 3
  repeat_stop: 5
  soft_round_ratio: 0.8
  wall_nudge_seconds: 600.0
  wall_stop_seconds: 900.0
```

The section is declared as a struct (`WorkGuardConfig`, what `coco explain
work-guard` prints): thresholds are at least 1, the ratio is greater than 0
and at most 1, the times at least 0. A value that fails is a configuration
error naming the field, so a misconfigured section is reported before the
assembly. `enabled: false` makes the guard decline every snapshot.

Install it by listing `work-guard` in a profile.
