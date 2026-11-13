from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from core.theria.plan.executor import PlanExecutor, SafetyMonitor
from core.theria.plan.plan_model import HourPlan, Plan
from core.theria.plan.room_model import RoomState
from core.theria.plan.snapshot import PlanSnapshot

NOW = datetime(2026, 11, 3, 12, 20, tzinfo=UTC)


def snapshot(rts_by_hour, computed_at=NOW):
    hours = [
        HourPlan(
            start=datetime(2026, 11, 3, 12, tzinfo=UTC) + timedelta(hours=i),
            rts_c=rts,
            price_sek_per_kwh=1.0,
            floor_c=18.0,
            flow_target_c=35.0,
            energy_kwh=2.0,
            room_c_end=19.9,
            slab_c_end=25.0,
            energy_cost_sek=2.0,
            reason={},
        )
        for i, rts in enumerate(rts_by_hour)
    ]
    return PlanSnapshot(
        computed_at=computed_at,
        mode="active",
        plan=Plan(hours, hours, 0.0, 0.0, 0),
        outdoor_bias_c=0.0,
        initial=RoomState(19.9, 25.0, 0.0),
        model_status={},
    )


class FakeHA:
    def __init__(self, setpoint=18.0):
        self.setpoint = setpoint
        self.writes = []
        self.fail_write = False
        self.ignore_write = False
        self.lag = 0  # reads that still show the old value after a write
        self._pending: tuple[float, int] | None = None

    def get_climate_state(self, entity_id):
        if self._pending is not None:
            value, reads_left = self._pending
            if reads_left > 0:
                self._pending = (value, reads_left - 1)
                return {"target_temperature": self.setpoint}
            self.setpoint, self._pending = value, None
        return {"target_temperature": self.setpoint}

    def set_temperature(self, entity_id, temperature):
        if self.fail_write:
            raise RuntimeError("HA is down")
        self.writes.append(temperature)
        if self.ignore_write:
            return
        if self.lag:
            self._pending = (temperature, self.lag)
        else:
            self.setpoint = temperature


@pytest.fixture
def make(settings):
    def _make(setpoint=18.0, clock=None, **changes):
        ha = FakeHA(setpoint)
        current = [NOW]
        executor = PlanExecutor(
            ha,
            replace(settings, **changes),
            now=clock or (lambda: current[0]),
            sleep=lambda _: None,
        )
        return executor, ha, current

    return _make


def test_it_writes_the_setpoint_of_the_current_plan_hour(make):
    executor, ha, _ = make(18.0)
    result = executor.execute(snapshot([17.5, 18.0]))
    assert ha.writes == [17.5] and result.action == "wrote" and result.written_c == 17.5


def test_lowering_is_not_rate_limited_but_stays_in_the_setpoint_range(make):
    executor, ha, _ = make(18.0)
    executor.execute(snapshot([12.0]))
    assert ha.writes == [executor._s.rts_min_c]


def test_the_plan_may_move_the_setpoint_as_far_as_the_range_allows(make):
    executor, ha, _ = make(18.0)
    executor.execute(snapshot([16.0]))
    assert ha.writes == [16.0]


def test_the_whole_range_can_be_raised_in_one_step_by_default(make):
    executor, ha, _ = make(18.0)
    executor.execute(snapshot([20.0]))
    assert ha.writes == [20.0]


def test_raising_is_limited_per_hour_by_the_setting(make):
    executor, ha, current = make(18.0, max_rts_step_per_hour_c=1.0)
    executor.execute(snapshot([20.0]))
    assert ha.writes == [19.0]
    current[0] += timedelta(minutes=15)
    assert executor.execute(snapshot([20.0], current[0])).action == "kept"
    current[0] += timedelta(minutes=50)
    executor.execute(snapshot([20.0], current[0]))
    assert ha.writes == [19.0, 20.0]


def test_nothing_is_written_when_the_setpoint_already_is_right(make):
    executor, ha, _ = make(17.5)
    assert executor.execute(snapshot([17.5])).action == "kept"
    assert ha.writes == []


def test_without_a_fresh_plan_it_goes_back_to_the_base(make):
    executor, ha, _ = make(17.0)
    result = executor.execute(snapshot([16.0], NOW - timedelta(hours=2)))
    assert (
        ha.writes == [18.0] and result.action == "fallback" and "plan" in result.reason
    )


def test_before_the_first_plan_nothing_is_written(make):
    executor, ha, _ = make(17.0)
    result = executor.execute(None)
    assert result.action == "kept" and "no plan yet" in result.reason
    assert ha.writes == []


def test_a_manual_change_is_respected_for_an_hour(make):
    executor, ha, current = make(18.0)
    executor.execute(snapshot([17.0]))
    ha.setpoint = 20.0  # Johan turned it up by hand
    current[0] += timedelta(minutes=15)
    result = executor.execute(snapshot([17.0], current[0]))
    assert result.action == "paused" and ha.writes == [17.0]
    current[0] += timedelta(minutes=30)
    assert executor.execute(snapshot([17.0], current[0])).action == "paused"
    current[0] += timedelta(minutes=30)
    ha.setpoint = 20.0
    assert executor.execute(snapshot([17.0], current[0])).action == "wrote"


def test_a_write_that_is_not_seen_within_the_wait_is_sent_not_failed(make):
    executor, ha, _ = make(18.0)
    ha.ignore_write = True
    result = executor.execute(snapshot([17.0]))
    assert result.action == "sent" and "read back" in result.reason
    assert [(e.action, e.value_c) for e in executor.events] == [("sent", 17.0)]


def test_a_write_that_is_not_confirmed_says_how_long_it_waited(make):
    executor, ha, _ = make(18.0)
    ha.ignore_write = True
    result = executor.execute(snapshot([17.0]))
    assert "read back 18.0 after 10 reads over 18s" in result.reason


def test_a_failing_home_assistant_does_not_raise(make):
    executor, ha, _ = make(18.0)
    ha.fail_write = True
    result = executor.execute(snapshot([17.0]))
    assert result.action == "failed" and "HA is down" in result.reason


def test_restore_base_writes_the_base_setpoint(make):
    executor, ha, _ = make(16.5)
    assert executor.restore_base().action == "wrote" and ha.writes == [18.0]
    assert executor.restore_base().action == "kept"


class FakeStates:
    def __init__(self, aux="0"):
        self.values = {"sensor.add_heat_status": aux}

    def get_state(self, entity_id):
        return {"state": self.values[entity_id]}


def test_the_electric_heater_running_while_the_setpoint_is_raised_is_trouble(settings):
    monitor = SafetyMonitor(FakeStates(aux="1"), settings)
    assert monitor.check(raised=True) is None
    assert "electric heater" in monitor.check(raised=True)
    quiet = SafetyMonitor(FakeStates(aux="1"), settings)
    assert [quiet.check(raised=False) for _ in range(4)] == [
        None
    ] * 4  # cold-weather use


def test_trouble_clears_when_the_condition_ends(settings):
    states = FakeStates(aux="1")
    monitor = SafetyMonitor(states, settings)
    monitor.check(raised=True)
    states.values["sensor.add_heat_status"] = "0"
    assert monitor.check(raised=True) is None
    states.values["sensor.add_heat_status"] = "1"
    assert monitor.check(raised=True) is None  # the count starts over


def test_trouble_is_reported_once_and_the_count_starts_over(settings):
    monitor = SafetyMonitor(FakeStates(aux="1"), settings)
    assert [monitor.check(raised=True) for _ in range(2)][-1] is not None
    assert monitor.check(raised=True) is None  # not repeated every cycle


def test_a_pump_that_takes_a_few_reads_to_confirm_is_not_a_failure(make):
    executor, ha, _ = make(18.0)
    ha.lag = 4  # the first four reads still show the old setpoint
    result = executor.execute(snapshot([17.0]))
    assert result.action == "wrote" and ha.setpoint == 17.0
    assert (
        executor.execute(snapshot([17.0])).action == "kept"
    )  # not seen as a hand change


def test_a_pump_that_does_not_confirm_within_the_wait_has_sent_the_value(make):
    executor, ha, _ = make(18.0)
    ha.lag = 1000
    result = executor.execute(snapshot([17.0]))
    assert result.action == "sent" and "read back 18.0" in result.reason


def slow_pump_failing_once(make, plan=18.0):
    """The executor has held 17.0; the pump is too slow to confirm the write of `plan` in time."""
    executor, ha, current = make(17.0)
    assert executor.execute(snapshot([17.0])).action == "kept"
    ha.lag = 1000
    assert executor.execute(snapshot([plan])).action == "sent"
    ha.lag, ha._pending = 0, None
    return executor, ha, current


def test_a_pump_that_accepts_after_the_wait_is_not_taken_for_a_hand_change(make):
    executor, ha, _current = slow_pump_failing_once(make)
    ha.setpoint = 18.0  # the pump took the value 15 seconds too late
    assert executor.execute(snapshot([18.0])).action == "kept"


def test_a_lost_raise_is_tried_again_once_the_hour_is_over(make):
    executor, _ha, current = slow_pump_failing_once(make)  # still 17.0 on the pump
    assert executor.execute(snapshot([18.0])).reason == "waiting to raise again"
    current[0] += timedelta(minutes=56)
    assert executor.execute(snapshot([18.0], current[0])).action == "wrote"


def test_a_lowering_that_never_took_effect_is_simply_tried_again(make):
    executor, _ha, _current = slow_pump_failing_once(
        make, plan=16.0
    )  # still 17.0 on the pump
    assert executor.execute(snapshot([16.0])).action == "wrote"


def test_a_value_that_is_neither_the_old_nor_the_pending_one_is_still_a_hand_change(
    make,
):
    executor, ha, _current = slow_pump_failing_once(make)
    ha.setpoint = 19.5
    assert executor.execute(snapshot([18.0])).action == "paused"


def test_what_was_still_pending_survives_a_restart(make):
    executor, _ha, _current = slow_pump_failing_once(make)
    saved = executor.export_state()
    again, _ha2, _ = make(18.0)  # the pump accepted the value while the add-on was down
    again.load_state(saved)
    assert again.execute(snapshot([18.0])).action == "kept"


# ---- a write the pump shows late: sent, then confirmed or failed (design 2026-11-12)


def sent_17(make, **changes):
    """The pump at 18.0 is asked for 17.0 and does not show it within the wait."""
    executor, ha, current = make(18.0, **changes)
    ha.ignore_write = True
    assert executor.execute(snapshot([17.0])).action == "sent"
    ha.ignore_write = False
    return executor, ha, current


def test_a_sent_value_that_arrives_is_confirmed_once(make):
    executor, ha, current = sent_17(make)
    ha.setpoint = 17.0  # arrived after 40 s
    current[0] += timedelta(minutes=15)
    result = executor.execute(snapshot([17.0], current[0]))
    assert result.action == "kept"
    assert [(e.action, e.value_c) for e in executor.events] == [("confirmed", 17.0)]
    current[0] += timedelta(minutes=15)
    executor.execute(snapshot([17.0], current[0]))
    assert executor.events == []


def test_a_sent_value_not_seen_within_ten_minutes_has_failed_and_is_written_again(make):
    executor, ha, current = sent_17(make)
    current[0] += timedelta(minutes=15)
    result = executor.execute(snapshot([17.0], current[0]))
    assert [(e.action, e.value_c) for e in executor.events] == [("failed", 17.0)]
    assert ha.writes == [17.0, 17.0] and result.action == "wrote"


def test_a_value_lost_again_and_again_fails_each_time(make):
    executor, ha, current = sent_17(make)
    ha.ignore_write = True
    actions = []
    for _ in range(4):
        current[0] += timedelta(minutes=15)
        executor.execute(snapshot([17.0], current[0]))
        actions += [e.action for e in executor.events]
    assert actions == ["failed", "sent"] * 4


def test_a_restart_just_after_a_send_does_not_call_it_lost(make):
    executor, _ha, current = sent_17(make)
    saved = executor.export_state()
    again, ha2, current2 = make(18.0)
    current2[0] = current[0] + timedelta(seconds=30)
    again.load_state(saved)
    ha2.ignore_write = True
    again.execute(snapshot([17.0], current2[0]))
    assert [e.action for e in again.events] == []


def test_a_raise_that_shows_late_still_starts_the_hour(make):
    executor, ha, current = make(18.0, max_rts_step_per_hour_c=1.0)
    ha.ignore_write = True
    assert executor.execute(snapshot([20.0])).action == "sent"
    ha.ignore_write = False
    ha.setpoint = 19.0  # the raise arrived late
    current[0] += timedelta(minutes=15)
    result = executor.execute(snapshot([20.0], current[0]))
    assert result.action == "kept" and ha.writes == [19.0]


def test_a_raise_whose_call_errored_still_starts_the_hour(make):
    executor, ha, current = make(18.0, max_rts_step_per_hour_c=1.0)
    ha.fail_write = True
    assert executor.execute(snapshot([20.0])).action == "failed"
    ha.fail_write = False
    ha.setpoint = 19.0  # the call went through all the same
    current[0] += timedelta(minutes=15)
    assert executor.execute(snapshot([20.0], current[0])).action == "kept"
    assert ha.setpoint == 19.0


def test_an_older_value_arriving_after_a_newer_was_sent_is_not_a_hand_change(make):
    executor, ha, current = sent_17(make)
    ha.ignore_write = True
    current[0] += timedelta(minutes=5)
    assert executor.execute(snapshot([16.5], current[0])).action == "sent"
    ha.ignore_write = False
    ha.setpoint = 17.0  # the first value arrives after the second was sent
    current[0] += timedelta(minutes=3)
    result = executor.execute(snapshot([16.5], current[0]))
    assert result.action == "wrote" and ha.setpoint == 16.5
    assert [(e.action, e.value_c) for e in executor.events] == [("confirmed", 17.0)]


def test_the_base_expected_at_shutdown_never_gives_rows(make):
    executor, _ha, current = make(17.0)
    executor.execute(snapshot([17.0]))
    executor.expect_base()
    current[0] += timedelta(hours=3)
    executor.execute(snapshot([17.0], current[0]))
    assert [e.action for e in executor.events] == []


def test_a_slow_restore_has_sent_the_base(make):
    executor, ha, _ = make(16.5)
    ha.ignore_write = True
    assert executor.restore_base().action == "sent"


def test_outside_active_mode_a_sent_base_is_checked_without_writing(make):
    executor, ha, current = make(16.5)
    ha.ignore_write = True
    executor.restore_base()
    ha.ignore_write = False
    current[0] += timedelta(minutes=15)
    executor.check_pending()
    assert [e.action for e in executor.events] == ["failed"] and ha.writes == [18.0]
    current[0] += timedelta(minutes=15)
    executor.check_pending()
    assert executor.events == []  # reported once


def test_outside_active_mode_a_base_that_arrived_is_confirmed(make):
    executor, ha, current = make(16.5)
    ha.ignore_write = True
    executor.restore_base()
    ha.setpoint = 18.0
    current[0] += timedelta(minutes=15)
    executor.check_pending()
    assert [e.action for e in executor.events] == ["confirmed"]


def test_a_slow_restore_of_the_base_expected_at_shutdown_still_gives_a_sent_row(make):
    executor, ha, _ = make(16.5)
    executor.expect_base()
    ha.ignore_write = True
    assert executor.restore_base().action == "sent"
    assert [(e.action, e.value_c) for e in executor.events] == [("sent", 18.0)]
