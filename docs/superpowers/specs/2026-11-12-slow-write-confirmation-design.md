# Slow write confirmation: sent, confirmed, failed

Status: implemented 2026-11-12 (Johan chose: a lost base is written once more). Changes how a
write to the pump setpoint or an LK thermostat is judged and reported, and closes a gap in the raise
limit. It does not change what is written or when.

## What happened

On 2026-11-11 at 14:13 UTC the heat shift started a sell window:

| Write | Theria's verdict | When it was on the device (InfluxDB) |
|---|---|---|
| pump `climate.room_temp_setpoint` 18 → 17 | **failed**: "read back 18.0 after 10 reads over 18s" | 14:13:41, about 40 s after the write |
| LK `climate.lk_vardagsrum_thermostat` 19.5 → 19 | **failed**: "read back 19.5, wrote 19.0" | between 14:23:30 and 14:28:31, 10–15 min |
| LK `climate.lk_bibliotek_thermostat` 19.5 → 19 | (confirmed) | at once |

Both values held for the whole window. On 4 Nov LK writes arrived after 3 min and 15 min, and a pump
write was reported failed the same way. The pump takes up to about 40 s over MQTT; the LK cloud polls
about every five minutes, so up to about 15 min. `read_until` waits about 18 s.

## What a slow read-back does today (all checked against the code by the review)

1. **False alarms**: an `error` in the log, a `failed` row in the action log, a problem in the debug export.
2. **Leaving active mode is refused**: `set_mode` → `_restore_all` takes a slow read-back for a failed
   restore, raises `SetpointRestoreError` (HTTP 502, "the mode stays active") and sets
   `_restore_failed`, which keeps the thermostat holds at normal.
3. **The raise limit is skipped**: `_last_raise_at` is set only on a confirmed raise. A raise sent at t
   and seen at t+15 min becomes `_last_written` with no raise time, so the next cycle may raise one
   more step: two steps 15 minutes apart where the rule is one per hour. The same happens when the
   write call raised but went through.
4. **The pump keeps one pending value**: a new write overwrites it, so an older value that arrives late
   reads as a hand change and pauses the pump for an hour.

## Design

### 1. The raise limit counts every attempted raise

`_last_raise_at` is set whenever a raise is attempted: confirmed, sent, or the call raised. If the raise
is lost, the next raise waits up to 55 min (`RAISE_INTERVAL`). That is the safe side and is intended.

### 2. Three outcomes for a write

- **wrote**: read back within the wait. Unchanged.
- **sent** (new): Home Assistant accepted the call, but the device did not show the value within the
  wait. Logged at `info`, not as an error.
- **failed**: the call raised, the setpoint could not be read, or a sent value was not seen within
  the device's grace time (point 4).

### 3. One row per device and event

The executors return the events of the cycle as a list (`device, action, detail`), and the service logs
each one as a row. This replaces "one row per executor from `result.action`", which cannot hold a
`confirmed` and a new write in the same cycle, or two thermostats with different outcomes. The cycle's
summary result for the trace stays, with precedence failed > sent > wrote > kept. A hand change in one
room no longer hides a `sent` in the other, because both are rows.

### 4. Pending values with a send time

Both executors keep pending values as a list of `(value, sent_at, announced)`. The pump moves from one
slot to a list like LK's, which also fixes point 4.

- `announced` is true for a value that got a `sent` row. Values put there by `expect_base` (start,
  shutdown) are not announced: they protect against false hand changes as today, and they never
  produce rows.
- Writing a value that is already pending keeps the earliest entry and adds no new row, so LK writing
  the same value again each cycle while the cloud is slow gives one `sent`, not one per cycle.
- When the device shows a pending value, that entry and the older ones are cleared. If the matched entry
  was announced, a `confirmed` row is logged ("19.0 arrived, sent 14:13").
- An announced entry that is not seen within its grace, **measured from `sent_at`**, gives one `failed`
  row and is then dropped. The pump's grace is 10 min (observed 40 s), the LK grace is the existing
  `PENDING_GRACE` of 1 h. Measuring from the send time means that a restart or mode change seconds after a
  write does not declare it lost.
- An entry cleared by a hand change, or passed by a newer value that arrived, gets no row. The promise
  is: every `sent` is followed by `confirmed`, `failed`, or a newer write to the same device.
- `export_state`/`load_state` keep the list with the times. An older state file (one float for the pump,
  lists without `announced` for LK) loads as entries sent "now" and not announced.

### 5. Leaving active mode

- A restore write that is `sent` counts as restored, for the pump and the thermostats. There is no
  longer wait: it would run under the service lock and block control and settings changes, and at
  shutdown the Supervisor does not wait for it.
- Only a call that raises, or a setpoint that cannot be read, fails the restore. Then the mode stays
  active and control retries, as today.
- `_restore_all` logs its events as rows; today a restore writes no rows at all.
- Shutdown (`stop`) is unchanged apart from the rows.

### 6. After leaving active: checking that the base arrived

Outside active mode no control cycle runs, so today nothing would notice a base value that the cloud
dropped. A thermostat could then keep the window's target: below normal after a sell, or **above
normal after a buy**, which keeps the floor heating on.

The cycle therefore checks announced pending values from a restore in every mode. It only reads: it logs
`confirmed`, or after the grace `failed`, and a failed restore sends the trouble notification
("Theria: base setpoint not on <device>") and sets `last_trouble`.

**For Johan to choose:** should a lost base also be written once more outside active mode? Recommended:
**yes, once**. Writing the base is what leaving active mode asked for, so this finishes that write and
starts no new control. If that is not wanted, the notification alone leaves it to you.

### 7. Debug export

- `key_findings` lists a `sent` that has no `confirmed` or `failed` yet.
- The new log lines contain "pump" or "LK thermostats", so `KEY_LOG_PATTERN` picks them up.

The frontend shows action strings as they are, so it needs no change.

## What does not change

- What is written and when: step size, ranges, windows, the hand-change pause, `MANUAL_PAUSE`.
- The 18 s wait inside a cycle.
- A pending value is still not taken for a hand change.

## Tests (behaviour)

- Pump not seen within the wait → `sent`, no error log. Seen next cycle → `confirmed`. Not seen within
  10 min of `sent_at` → `failed` once, then a new write.
- A restart 30 s after a `sent` → no `failed`.
- Slow raise sent at t and seen at t+15 → no further raise before t+55 min. The same when the call raised.
- Pump: 17 sent, then 18 sent, then 17 shows → no hand change, `confirmed` for 17.
- LK: the same value written for three cycles while the cloud is slow → one `sent`, one `confirmed`.
  Never seen → one `failed` after 1 h.
- `expect_base` values that expire → no rows.
- Mixed LK cycle (one wrote, one sent) and a hand change in one room with a sent in the other → rows for both.
- Leaving active with a slow read-back → mode changes, `sent` rows, `_restore_failed` False. Then:
  seen → `confirmed`; lost → `failed`, a notification, and one more write if Johan chooses that.
- Leaving active when `set_temperature` raises → as today.

The existing tests in `test_executor.py` and `test_lk_executor.py` that expect `failed` for a slow
read-back are changed to expect `sent`.

## Documentation

`docs/SOFTWARE_DESIGN.md`: the executors, the action-log kinds and the restore.
