"""The cloud tiers' pure logic: footprint, fade and the near-body choice."""

import numpy as np
import pytest

from world_builder.clouds.cloud import CloudSettings
from world_builder.clouds.tiers import TierChooser, deck_fade, slab_footprint

R = 600_000.0
SLAB = (1000.0, 2000.0)
FEATURE = 4000.0


def test_footprint_zero_inside_the_slab():
    cam = np.array([0.0, 0.0, R + 1500.0])
    assert slab_footprint(cam, R, SLAB, 1e-3, FEATURE) == 0.0


def test_footprint_follows_distance_and_pixel_angle():
    near = slab_footprint(np.array([0.0, 0.0, R + 103_000.0]), R, SLAB, 1e-3, FEATURE)
    far = slab_footprint(np.array([0.0, 0.0, R + 203_000.0]), R, SLAB, 1e-3, FEATURE)
    assert near == pytest.approx(100_000.0 * 1e-3 / FEATURE)
    assert far == pytest.approx(2 * near)
    wide = slab_footprint(np.array([0.0, 0.0, R + 103_000.0]), R, SLAB, 2e-3, FEATURE)
    assert wide == pytest.approx(2 * near)


def test_footprint_below_the_slab():
    cam = np.array([R + 500.0, 0.0, 0.0])
    assert slab_footprint(cam, R, SLAB, 1e-3, FEATURE) == pytest.approx(
        500.0 * 1e-3 / FEATURE
    )


def test_fade_ends():
    assert deck_fade(0.5, 0.6, 1.0) == 0.0
    assert deck_fade(1.1, 0.6, 1.0) == 1.0
    values = [deck_fade(f, 0.6, 1.0) for f in np.linspace(0.6, 1.0, 20)]
    assert all(a <= b for a, b in zip(values, values[1:]))
    assert 0.0 < deck_fade(0.8, 0.6, 1.0) < 1.0


def test_tiers_choose_the_nearest_under_warm():
    assert TierChooser(1.3).choose([1.2, 0.6, 0.9], 0.0) == 1


def test_tiers_none_when_all_far():
    assert TierChooser(1.3).choose([1.4, 5.0], 0.0) is None
    assert TierChooser(1.3).choose([], 0.0) is None


def test_tiers_hold_between_two_bodies():
    """Two bodies in range, each in turn more than 1.2x nearer: the hold
    allows a swap every 2 s at most (and hysteresis none at 1.15/1.18)."""
    chooser = TierChooser(1.3)
    picks = []
    for i in range(300):
        flip = i % 2
        picks.append(chooser.choose([1.15 + 0.03 * flip, 1.18 - 0.03 * flip], i / 60))
    assert sum(a != b for a, b in zip(picks, picks[1:])) == 0
    chooser = TierChooser(1.3)
    picks = []
    for i in range(300):  # 5 s
        flip = i % 2
        picks.append(chooser.choose([0.9 + 0.3 * flip, 1.2 - 0.3 * flip], i / 60))
    assert sum(a != b for a, b in zip(picks, picks[1:])) <= 3


def test_tiers_leave_and_enter_are_immediate():
    """Leaving past hysteresis and entering from none are never held (a
    teleport right after a change)."""
    chooser = TierChooser(1.3)
    assert chooser.choose([1.2, 9.0], 0.0) == 0
    assert chooser.choose([9.0, 9.0], 0.1) is None  # left at once
    assert chooser.choose([9.0, 0.3], 0.2) == 1  # entered at once
    assert chooser.choose([0.3, 9.0], 0.3) == 0  # 1 out of range: at once


def test_tiers_hysteresis_keeps_a_slightly_nearer_rival():
    chooser = TierChooser(1.3)
    assert chooser.choose([1.15, 1.18], 0.0) == 0
    assert chooser.choose([1.15, 1.0], 10.0) == 0  # 1.15x nearer: stay


def test_tiers_leave_after_hysteresis():
    """Taken under ``march_warm`` (1.3), released past 1.2 times it (1.56),
    both past the fade's end (1.0)."""
    chooser = TierChooser(1.3)
    assert chooser.choose([1.2, 5.0], 0.0) == 0
    assert chooser.choose([1.5, 5.0], 5.0) == 0  # under 1.2 * warm
    assert chooser.choose([1.6, 5.0], 5.1) is None
    # the rival is more than 1.2x nearer, after the hold
    chooser = TierChooser(1.3)
    assert chooser.choose([1.2, 5.0], 0.0) == 0
    assert chooser.choose([1.2, 0.9], 1.0) == 0  # held
    assert chooser.choose([1.2, 0.9], 2.5) == 1


def test_settings_reject_unordered_fade():
    """``deck_fade_start < deck_fade_end < march_warm``: the march is built
    past the fade's end, while the decks still draw alone."""
    with pytest.raises(ValueError):
        CloudSettings(deck_fade_start=1.0, deck_fade_end=0.8)
    with pytest.raises(ValueError):
        CloudSettings(march_warm=0.7)
    s = CloudSettings()
    assert s.deck_fade_start < s.deck_fade_end < s.march_warm
    assert (s.deck_fade_start, s.deck_fade_end, s.march_warm) == (0.6, 1.0, 1.3)
    CloudSettings(march_warm=1.5, deck_fade_start=0.6, deck_fade_end=0.97)


def test_fade_degenerate_ends_do_not_divide_by_zero():
    assert deck_fade(0.5, 0.8, 0.8) == 0.0
    assert deck_fade(0.9, 0.8, 0.8) == 1.0


@pytest.mark.parametrize(
    "name, value",
    [
        ("march_warm", 0.05),
        ("deck_fade_start", 4.0),
        ("deck_fade_end", 0.05),
        ("deck_fade_end", 10.0),
    ],
)
def test_single_knob_changes_never_break_the_order(name, value):
    """The knobs' ranges are disjoint (deck_fade_start 0.3-0.9, deck_fade_end
    0.95-1.25, march_warm 1.3-4.0): no single change breaks the order."""
    base = CloudSettings()
    changed = base.with_value(name, value)
    assert getattr(changed, name) != value  # clamped
    assert changed.deck_fade_start < changed.deck_fade_end < changed.march_warm
    out = CloudSettings.from_overrides(base, {name: value})
    assert out.deck_fade_start < out.deck_fade_end < out.march_warm
    for v in (0.0, 0.5, 1.0, 1.3, 10.0):
        s = base.with_value(name, v)
        assert s.deck_fade_start < s.deck_fade_end < s.march_warm
