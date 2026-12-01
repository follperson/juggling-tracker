"""Whole-recording color recovery retains the original run geometry and clock."""

import pytest

from juggletrack.analyze import AnalyzeConfig, analyze_detections
from juggletrack.events.catches import landing_catches, reported_catches
from juggletrack.pipeline.color_recovery import add_color_runs, uncovered_intervals
from juggletrack.types import ColorRecoveredRun, SessionResult
from tests.test_local_cascade import flights


def shifted_flights(seconds, height):
    return [d.model_copy(update={"t": round(d.t + seconds, 6), "frame_idx": d.frame_idx + round(seconds * 30),
                                 "y": d.y + height})
            for d in flights()]


def test_separate_visible_run_replays_at_its_own_hand_height():
    cfg = AnalyzeConfig()
    earlier = shifted_flights(1., .13)
    later = shifted_flights(9., -.08)
    base = analyze_detections(later, cfg)
    assert len(base.runs) == 1 and base.runs[0].catches > 0
    original = base.model_dump_json()
    original_events = reported_catches(base)
    intervals = uncovered_intervals(base, 12.)
    improved = add_color_runs(base, sorted(earlier + later, key=lambda d: d.t), intervals, cfg)
    assert base.model_dump_json() == original
    reopened = SessionResult.model_validate_json(improved.model_dump_json())
    local, old = reopened.runs
    assert isinstance(local, ColorRecoveredRun)
    assert local.hand_line_y == pytest.approx(.68, abs=.01)
    assert local.catches == 6
    assert old == base.runs[0] and reopened.hand_line_y == base.hand_line_y
    assert set(local.arc_ids).isdisjoint(old.arc_ids)
    assert [c for c in reported_catches(reopened) if c.arc_id in old.arc_ids] == original_events
    assert len(landing_catches(reopened)) == 6 + len(original_events)
    assert len({a.id for a in reopened.arcs}) == len(reopened.arcs)
    assert reopened.drops == base.drops


def test_covered_flights_or_falling_tracks_cannot_add_catches():
    cfg = AnalyzeConfig()
    points = shifted_flights(3., 0.)
    base = analyze_detections(points, cfg)
    gaps = uncovered_intervals(base, 7.)
    assert add_color_runs(base, points, gaps, cfg) is base
    assert add_color_runs(base, flights(falling=True), gaps, cfg) is base
