"""Values written to a device and not yet seen on it, and the rows they give in the action log.

A write that Home Assistant accepted but the device did not show within the wait is *sent*: the pump
takes up to about 40 s over MQTT, the LK cloud up to about 15 min. It stays pending so that its late
arrival is not taken for a hand change. An announced value (one that got a `sent` row) is followed by
a `confirmed` row when it shows, or one `failed` row when it has not shown within the device's grace.
Values put there without a write of their own (the base expected at start and shutdown) give no rows.
Design: docs/superpowers/specs/2026-11-12-slow-write-confirmation-design.md
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

MATCH_C = 0.25  # a value this close to a pending one is that value


@dataclass(frozen=True)
class WriteEvent:
    """One row for the action log: a value sent, confirmed late, or not seen in time."""

    device: str
    action: str  # sent | confirmed | failed
    value_c: float
    detail: str


@dataclass
class Pending:
    value_c: float
    sent_at: datetime
    announced: bool  # got a `sent` row, so it ends with `confirmed` or `failed`
    reported: bool = False  # its `failed` row is written


class PendingWrites:
    """The pending values of one device, oldest first."""

    def __init__(self, device: str):
        self.device = device
        self._entries: list[Pending] = []

    def __bool__(self) -> bool:
        return bool(self._entries)

    def add(self, value_c: float, at: datetime, announced: bool) -> bool:
        """Remember a value; True when it needs a `sent` row. A value already announced and not yet
        reported keeps its first send time, so writing it again each cycle gives one row; a reported
        one, or one that was only expected (`expect_base`), starts over as sent now.
        """
        same = next((p for p in self._entries if _close(p.value_c, value_c)), None)
        if same is not None and not same.reported and (same.announced or not announced):
            return False
        if same is not None:
            self._entries.remove(same)
        self._entries.append(Pending(value_c, at, announced))
        return True

    def holds(self, value_c: float) -> bool:
        return any(_close(p.value_c, value_c) for p in self._entries)

    def seen(self, value_c: float) -> tuple[bool, list[WriteEvent]]:
        """The device shows `value_c`: whether it was pending, and its `confirmed` row. It and
        everything sent before it are cleared."""
        match = next(
            (i for i, p in enumerate(self._entries) if _close(p.value_c, value_c)), None
        )
        if match is None:
            return False, []
        entry = self._entries[match]
        del self._entries[: match + 1]
        if not entry.announced:
            return True, []
        return True, [
            WriteEvent(
                self.device,
                "confirmed",
                entry.value_c,
                f"{entry.value_c} arrived, sent {entry.sent_at:%H:%M}",
            )
        ]

    def overdue(
        self, now: datetime, grace: timedelta, keep: timedelta | None
    ) -> list[WriteEvent]:
        """A `failed` row for each announced value not seen within `grace` of its sending (once),
        and drop values older than `keep` (None: keep them until they show or are passed)."""
        events = []
        for p in self._entries:
            if p.announced and not p.reported and now - p.sent_at > grace:
                p.reported = True
                minutes = round(grace.total_seconds() / 60)
                events.append(
                    WriteEvent(
                        self.device,
                        "failed",
                        p.value_c,
                        f"{p.value_c} sent {p.sent_at:%H:%M}, not seen within {minutes} min",
                    )
                )
        if keep is not None:
            self._entries = [p for p in self._entries if now - p.sent_at <= keep]
        return events

    def clear(self) -> None:
        self._entries = []

    def export(self) -> list[list[Any]]:
        return [
            [p.value_c, p.sent_at.isoformat(), p.announced, p.reported]
            for p in self._entries
        ]

    def load(self, saved: Any, now: datetime) -> None:
        """From `export`, or from an older state file: one float (the pump), or [value, time] pairs
        (LK). Values from older files count as sent now and not announced."""
        self._entries = []
        if saved is None:
            return
        if isinstance(saved, (int, float)):
            self._entries = [Pending(float(saved), now, False)]
            return
        for item in saved:
            if len(item) == 4:
                value, at, announced, reported = item
                self._entries.append(
                    Pending(
                        float(value),
                        datetime.fromisoformat(at),
                        bool(announced),
                        bool(reported),
                    )
                )
            else:
                value, at = item
                self._entries.append(
                    Pending(float(value), datetime.fromisoformat(at), False)
                )


def _close(a: float, b: float) -> bool:
    return abs(a - b) < MATCH_C
