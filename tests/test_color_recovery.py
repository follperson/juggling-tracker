"""Whole-recording color recovery retains the original run geometry and clock."""

import math

import pytest

from juggletrack.analyze import AnalyzeConfig, analyze_detections
from juggletrack.arcs.local_cascade import LocalFlightGroup
from juggletrack.events.catches import hand_line_crossings, landing_catches, reported_catches
from juggletrack.pipeline.color_recovery import add_color_runs, uncovered_intervals
from juggletrack.types import Arc, ColorRecoveredRun, SessionResult, UncountedPart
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


@pytest.mark.parametrize("missing", [1, 2])
def test_a_part_stays_uncounted_until_color_recovery_finds_its_catches(missing):
    cfg = AnalyzeConfig()
    earlier, later = shifted_flights(1., .13), shifted_flights(9., -.08)
    found = analyze_detections(earlier, cfg).runs[0].catches
    part = UncountedPart(start_t=.8, end_t=3.2, catches=found + missing)
    other = UncountedPart(start_t=20., end_t=25., catches=6)
    base = analyze_detections(later, cfg).model_copy(update={"uncounted": [part, other]})
    points = sorted(earlier + later, key=lambda d: d.t)
    improved = add_color_runs(base, points, uncovered_intervals(base, 12.), cfg)
    assert len(improved.runs) == len(base.runs) + 1
    assert improved.uncounted == ([other] if missing == 1 else [part, other])


def test_covered_flights_or_falling_tracks_cannot_add_catches():
    cfg = AnalyzeConfig()
    points = shifted_flights(3., 0.)
    base = analyze_detections(points, cfg)
    gaps = uncovered_intervals(base, 7.)
    assert add_color_runs(base, points, gaps, cfg) is base
    assert add_color_runs(base, flights(falling=True), gaps, cfg) is base


def boundary_cohort(monkeypatch, start, launch_height_delta, landing_height_delta=0.):
    # Control the least-squares roundoff independently of the host's BLAS.
    # Perturb the first launch or last landing of six observed alternating flights.
    height_deltas = [launch_height_delta, 0., 0., 0., 0., landing_height_delta]
    arcs = tuple(Arc(id=i, t_start=start + i * .3, t_end=start + i * .3 + .5,
                     ay=2., by=-1., cy=.55 + height_deltas[i],
                     bx=.5 if i % 2 == 0 else -.5, cx=.35 if i % 2 == 0 else .65,
                     n_points=16, rmse=1e-16) for i in range(6))
    monkeypatch.setattr('juggletrack.pipeline.color_recovery.recover_local_flights',
                        lambda *args, **kwargs: [LocalFlightGroup(arcs, .55)])
    return hand_line_crossings(arcs[0], .55)[0]


@pytest.mark.parametrize('start', [0., 5.])
@pytest.mark.parametrize('height_delta', [-1e-14, 1e-14])
def test_recovery_keeps_witnessed_launch_at_gap_edge_despite_fit_roundoff(
    monkeypatch, start, height_delta,
):
    launch = boundary_cohort(monkeypatch, start, height_delta)
    assert (launch < start) == (height_delta < 0)
    result = add_color_runs(SessionResult(), shifted_flights(start, 0.),
                            [(start, start + 3.)], AnalyzeConfig())
    run, = result.runs
    assert run.start_t == start
    assert run.catches == len(run.arc_ids) == len(reported_catches(result)) == 6
    assert not result.drops


@pytest.mark.parametrize('height_delta', [-1e-6, 1e-6])
def test_recovery_preserves_real_launch_displacement_from_gap_edge(monkeypatch, height_delta):
    launch = boundary_cohort(monkeypatch, 0., height_delta)
    base = SessionResult()
    result = add_color_runs(base, flights(), [(0., 3.)], AnalyzeConfig())
    if launch < 0:
        # Even a sub-frame pre-gap launch cannot borrow a catch at the edge.
        assert result is base
    else:
        assert result.runs[0].start_t == launch > 0.


def test_recovery_still_excludes_landing_at_half_open_gap_end(monkeypatch):
    boundary_cohort(monkeypatch, 0., -1e-14)
    base = SessionResult()
    assert add_color_runs(base, flights(), [(0., 2.)], AnalyzeConfig()) is base


@pytest.mark.parametrize('start', [0., 5., 10000.])
@pytest.mark.parametrize('landing_delta', [-1e-14, 0., 1e-14])
def test_both_edge_roundoff_cannot_admit_an_exclusive_boundary_flight(
    monkeypatch, start, landing_delta,
):
    boundary_cohort(monkeypatch, start, -1e-14, landing_delta)
    base = SessionResult()
    assert add_color_runs(base, shifted_flights(start, 0.),
                          [(start, start + 2.)], AnalyzeConfig()) is base


@pytest.mark.parametrize('start', [0., 5., 10000.])
@pytest.mark.parametrize('upper_offset,accepted', [(1e-6, True), (-1e-6, False), (math.inf, True)])
def test_upper_boundary_keeps_real_interior_and_crossing_flights_distinct(
    monkeypatch, start, upper_offset, accepted,
):
    boundary_cohort(monkeypatch, start, -1e-14, 1e-14)
    base = SessionResult()
    result = add_color_runs(base, shifted_flights(start, 0.),
                            [(start, start + 2. + upper_offset)], AnalyzeConfig())
    assert bool(result.runs) == accepted
    if accepted:
        assert result.runs[0].start_t == start
        assert result.runs[0].catches == len(result.runs[0].arc_ids) == 6
    else:
        assert result is base


@pytest.mark.parametrize('steps', [-2, -1, 1, 2])
def test_later_source_time_addition_roundoff_uses_only_two_ulps(monkeypatch, steps):
    start = 10000.
    # At this source time one ULP exceeds the absolute near-zero tolerance.
    # Inject the representable timestamp addition error independently of BLAS.
    original = math.nextafter(start, math.inf if steps > 0 else -math.inf, steps=abs(steps))
    boundary_cohort(monkeypatch, original, 0.)
    result = add_color_runs(SessionResult(), shifted_flights(start, 0.),
                            [(start, start + 3.)], AnalyzeConfig())
    assert result.runs[0].start_t == start


def test_later_source_time_tolerance_does_not_expand_to_relative_time(monkeypatch):
    start = 10000.
    original = math.nextafter(start, -math.inf, steps=3)
    boundary_cohort(monkeypatch, original, 0.)
    base = SessionResult()
    assert add_color_runs(base, shifted_flights(start, 0.),
                          [(start, start + 3.)], AnalyzeConfig()) is base


@pytest.mark.parametrize('steps', [-3, -2, -1, 0, 1, 2, 3])
def test_later_exclusive_end_requires_clearance_beyond_two_ulps(monkeypatch, steps):
    start = 10000.
    boundary_cohort(monkeypatch, start, -1e-14)
    hi = math.nextafter(start + 2., math.inf if steps > 0 else -math.inf, steps=abs(steps))
    result = add_color_runs(SessionResult(), shifted_flights(start, 0.),
                            [(start, hi)], AnalyzeConfig())
    assert bool(result.runs) == (steps > 2)


@pytest.mark.parametrize('estimate', [False, True])
def test_verified_decoded_eof_keeps_last_source_frame_inclusive(monkeypatch, estimate):
    from juggletrack.video.reader import DecodedSpan

    boundary_cohort(monkeypatch, 0., -1e-14)
    span = DecodedSpan(61, 0., 2.)
    base = SessionResult(meta=span.metadata())
    cfg = AnalyzeConfig(estimate_contact_times=estimate)
    result = add_color_runs(base, flights(), uncovered_intervals(base, span.end_exclusive_t), cfg)
    run, = result.runs
    assert run.end_t == span.last_t
    assert run.catches == len(reported_catches(result)) == 6
    assert result.meta['color_recovered_catches'] == 6
    assert result.meta['decoded_last_t'] == 2.


@pytest.mark.parametrize('metadata', [
    {},
    {'decoded_last_t': 'unknown', 'decoded_end_exclusive_t': math.nextafter(2., math.inf)},
    {'decoded_last_t': 2., 'decoded_end_exclusive_t': 3.},
    {'decoded_last_t': 3., 'decoded_end_exclusive_t': math.nextafter(3., math.inf)},
])
def test_only_verified_eof_marker_gets_inclusive_source_semantics(monkeypatch, metadata):
    boundary_cohort(monkeypatch, 0., -1e-14)
    base = SessionResult(meta=metadata)
    assert add_color_runs(base, flights(), [(0., math.nextafter(2., math.inf))],
                          AnalyzeConfig()) is base


def test_decoded_eof_still_rejects_a_landing_after_last_source_frame(monkeypatch):
    from juggletrack.video.reader import DecodedSpan

    boundary_cohort(monkeypatch, 0., -1e-14, -1e-6)
    span = DecodedSpan(61, 0., 2.)
    base = SessionResult(meta=span.metadata())
    assert add_color_runs(base, flights(), uncovered_intervals(base, span.end_exclusive_t),
                          AnalyzeConfig()) is base
