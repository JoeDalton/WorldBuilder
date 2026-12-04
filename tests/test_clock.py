"""The demos' and tests' game clock (world_builder.clock): SpaceFlight's
GameTimeManager's signature, with a time scale and a set time."""

import pytest

from world_builder.clock import RealTimeClock


class _Source:
    """A frame clock driven by hand: its time and the last frame's step."""

    def __init__(self) -> None:
        self.now = 100.0
        self.dt = 0.0

    def advance(self, dt: float) -> None:
        self.now += dt
        self.dt = dt


def _clock(**kwargs) -> tuple[RealTimeClock, _Source]:
    source = _Source()
    clock = RealTimeClock(
        time_source=lambda: source.now, step_source=lambda: source.dt, **kwargs
    )
    return clock, source


def test_starts_at_its_start_and_follows_real_time():
    clock, source = _clock(start=5.0)
    assert clock.get_current_time() == pytest.approx(5.0)
    source.advance(2.0)
    assert clock.get_current_time() == pytest.approx(7.0)
    assert clock.get_time_step() == pytest.approx(2.0)


def test_scale_speeds_time_up_without_a_jump():
    clock, source = _clock()
    source.advance(10.0)
    before = clock.get_current_time()
    clock.scale = 60.0
    assert clock.get_current_time() == pytest.approx(before)  # continuous
    source.advance(1.0)
    assert clock.get_current_time() == pytest.approx(before + 60.0)
    assert clock.get_time_step() == pytest.approx(60.0)


def test_pause_freezes_and_resume_goes_on_from_there():
    clock, source = _clock()
    source.advance(3.0)
    clock.pause()
    assert clock.is_paused
    source.advance(50.0)
    assert clock.get_current_time() == pytest.approx(3.0)
    assert clock.get_time_step() == 0.0
    clock.resume()
    source.advance(1.0)
    assert clock.get_current_time() == pytest.approx(4.0)


def test_set_time_jumps_and_a_frozen_clock_stays():
    clock, source = _clock(scale=0.0)
    clock.set_time(1234.5)
    source.advance(10.0)
    assert clock.get_current_time() == pytest.approx(1234.5)
    assert clock.get_time_step() == 0.0


def test_pause_twice_and_resume_unpaused_are_harmless():
    clock, source = _clock()
    clock.pause()
    clock.pause()
    source.advance(5.0)
    clock.resume()
    clock.resume()
    assert clock.get_current_time() == pytest.approx(0.0)


def test_negative_scale_is_refused():
    with pytest.raises(ValueError):
        _clock(scale=-1.0)
