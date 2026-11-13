"""Writes the devices show late: sent, confirmed or failed (design 2026-11-12-slow-write-confirmation)."""

from datetime import timedelta

from core.theria.plan.executor import PlanExecutor
from core.theria.plan.lk_executor import LKExecutor

from .test_service_active import WritableHA, make, run_cycle

PUMP = "climate.room_temp_setpoint"


class SlowHA(WritableHA):
    """Accepts writes to the entities in `slow` but shows them only on `deliver`."""

    def __init__(self, ha: WritableHA):
        self.__dict__.update(ha.__dict__)
        self.slow: set[str] = set()
        self.held: dict[str, float] = {}

    def set_temperature(self, entity_id, temperature):
        if entity_id in self.slow:
            (
                self.lk_writes if entity_id.startswith("climate.lk") else self.writes
            ).append(temperature)
            self.held[entity_id] = temperature
            return
        super().set_temperature(entity_id, temperature)

    def deliver(self, entity_id):
        value = self.held.pop(entity_id)
        if entity_id.startswith("climate.lk"):
            self.lk[entity_id] = value
        else:
            self.setpoint = value


def slow_service(settings, setpoint=17.0):
    service, plain, notifier, _, current = make(settings, setpoint=setpoint)
    ha = SlowHA(plain)
    now = lambda: current[0]  # noqa: E731
    service._ha = ha
    service._executor = PlanExecutor(ha, settings, now=now, sleep=lambda _: None)
    service._lk = LKExecutor(ha, settings, now=now, sleep=lambda _: None)
    return service, ha, notifier, current


def rows(service, action):
    return [e for e in service.action_log() if e["action"] == action]


def test_a_slow_pump_write_in_active_mode_is_a_sent_row_not_a_failure(settings):
    service, ha, _, _ = slow_service(settings, setpoint=18.0)
    service.set_mode("active", confirm=True)
    ha.slow.add(PUMP)
    service.run_once()
    service._control()
    assert ha.writes and not rows(service, "failed")
    assert [e["kind"] for e in rows(service, "sent")] == ["pump"]


def test_leaving_active_mode_with_slow_thermostats_is_not_refused(settings):
    service, ha, _, _ = slow_service(settings)
    service.set_mode("active", confirm=True)
    ha.slow.update(settings.room_thermostat_entities)
    service.set_mode("shadow")
    assert service.mode == "shadow" and not service._restore_failed
    assert {e["kind"] for e in rows(service, "sent")} == {"lk"}


def test_a_base_that_arrives_after_leaving_active_mode_is_confirmed(settings):
    service, ha, notifier, current = slow_service(settings)
    service.set_mode("active", confirm=True)
    ha.slow.add(PUMP)
    service.set_mode("shadow")
    ha.deliver(PUMP)
    writes = list(ha.writes)
    current[0] += timedelta(minutes=15)
    run_cycle(service)
    assert [e["kind"] for e in rows(service, "confirmed")] == ["pump"]
    assert ha.writes == writes and not notifier.created


def test_a_base_lost_after_leaving_active_mode_is_reported_and_written_once_more(
    settings,
):
    service, ha, notifier, current = slow_service(settings)
    service.set_mode("active", confirm=True)
    ha.slow.add(PUMP)
    service.set_mode("shadow")
    assert ha.writes == [18.0]
    for _ in range(4):  # an hour: the pump's value is lost each time
        current[0] += timedelta(minutes=15)
        run_cycle(service)
    assert ha.writes == [18.0, 18.0]  # once more, not again and again
    assert [e["kind"] for e in rows(service, "failed")] == ["pump", "pump"]
    assert len(notifier.created) == 2
    assert "pump" in service.execution_status()["last_trouble"]
