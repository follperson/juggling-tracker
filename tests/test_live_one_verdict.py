"""A flight that live counting confirmed as a catch or as a drop does not count as the other one later."""

import pytest

from juggletrack.pipeline import realtime
from juggletrack.pipeline.realtime import RealtimeAnalyzer
from juggletrack.types import Arc, SessionResult

HAND = 0.7
HIGHER_HAND = 0.6


def _flight(i, launch, ends_at=HAND, missed=False):
    """A throw of 0.6 s between hands at HAND, seen until its fall reaches ``ends_at``."""
    apex, ay = launch + 0.3, 0.3 / 0.3**2
    return Arc(
        id=i, t_start=launch, t_end=apex + ((ends_at - 0.4) / ay) ** 0.5,
        ay=ay, by=-2 * ay * 0.3, cy=HAND, bx=0.5 if i % 2 else -0.5, cx=0.35 if i % 2 else 0.65,
        n_points=18, rmse=0.002, missed_fall_t=apex + 0.6 if missed else None,
    )


def _count(monkeypatch, flights, hand=lambda now: HAND, until=9.0):
    """Feed an analyzer whose every window finds ``flights(now)``."""
    analyzer = RealtimeAnalyzer()
    monkeypatch.setattr(realtime, "analyze_detections", lambda *_args, **_options: SessionResult(
        arcs=[a for a in flights(analyzer._now) if a.t_end <= analyzer._now],
        hand_line_y=hand(analyzer._now), meta={"t_last": analyzer._now},
    ))
    for frame in range(int(until * 30) + 1):
        analyzer.feed([], frame / 30)
    state = analyzer.finalize()
    records = [(r.catches, r.drops) for r in analyzer.run_records]
    return state.catches_total, state.drops_total, records


def _streak(last):
    return [_flight(i, 1.0 + 0.4 * i) for i in range(5)] + [last]


def test_a_low_catch_is_no_drop_once_later_throws_raise_the_hand_line(monkeypatch):
    low = _streak(_flight(5, 3.0, ends_at=0.78))
    assert _count(monkeypatch, lambda now: low) == (6, 0, [(6, 0)])
    # From 5.5 s the same flight ends far enough below the hands for a drop.
    assert _count(monkeypatch, lambda now: low, hand=lambda now: HAND if now < 5.5 else HIGHER_HAND) == (
        6, 0, [(6, 0)])


def test_a_seen_miss_is_no_catch_when_a_later_window_does_not_mark_it(monkeypatch):
    marked, unmarked = (_streak(_flight(5, 3.0, missed=m)) for m in (True, False))
    assert _count(monkeypatch, lambda now: marked) == (5, 1, [(5, 1)])
    assert _count(monkeypatch, lambda now: marked if now < 7.5 else unmarked) == (5, 1, [(5, 1)])


def test_a_fall_that_is_seen_after_the_catch_was_confirmed_is_still_a_drop(monkeypatch):
    marked, unmarked = (_streak(_flight(5, 3.0, missed=m)) for m in (True, False))
    catches, drops, _ = _count(monkeypatch, lambda now: unmarked if now < 5.5 else marked)
    assert (catches, drops) == (6, 1)


def test_a_catch_still_counts_after_a_drop_that_was_only_a_low_end(monkeypatch):
    """The drop cannot be taken back. Without the catch, the flight would be wrong twice."""
    low = _streak(_flight(5, 3.0, ends_at=0.78))
    catches, drops, _ = _count(monkeypatch, lambda now: low,
                               hand=lambda now: HIGHER_HAND if now < 7.5 else HAND)
    assert (catches, drops) == (6, 1)


@pytest.mark.parametrize("gap", [0.4, 0.8])
def test_a_miss_does_not_hide_the_next_catch_in_the_same_hand(monkeypatch, gap):
    flights = [_flight(i, 1.0 + 0.4 * i, missed=i == 5) for i in range(6)]
    flights += [_flight(7 + 2 * i, 3.0 + gap * (i + 1)) for i in range(3)]
    catches, drops, _ = _count(monkeypatch, lambda now: flights, until=10.0)
    assert (catches, drops) == (8, 1)
