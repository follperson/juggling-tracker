"""Streaks filmed from different distances or heights in one recording."""
import pytest

import juggletrack.analyze as analyze
from juggletrack.analyze import analyze_detections
from juggletrack.arcs.extract import extract_arcs
from juggletrack.arcs.parts import times_between_parts
from juggletrack.events.catches import landing_catches
from juggletrack.sim import CascadeParams, simulate_cascade
from juggletrack.types import Arc, OwnHeightRun, SessionResult, run_hand_line

FPS = 30.0
NEAR = CascadeParams()
# Half as far away: gravity, throws and the way between the hands look twice as large.
CLOSE = CascadeParams(g=4.0, hand_sep=.36, hand_y=.8, period_s=.3, dwell_s=.2, floor_y=.98)
TILTED = CascadeParams(hand_y=.4, floor_y=.67)
HIGH_THROWS = CascadeParams(period_s=.55, dwell_s=.3)


def _streak(params, throws=14, drop=None, seed=1):
    return simulate_cascade(n_throws=throws, fps=FPS, params=params, noise=.002, dropout=.05,
                            drop_at_throw=drop, seed=seed).detections


def _after(first, second, pause=4.0):
    """Both streaks in one recording, the second one after a pause."""
    frames = max(d.frame_idx for d in first) + round(pause * FPS)
    return first + [d.model_copy(update={"frame_idx": d.frame_idx + frames, "t": d.t + frames / FPS})
                    for d in second]


def _counts(result):
    return [(run.catches, run.end_reason) for run in result.runs]


def _alone(*streaks):
    return [count for dets in streaks for count in _counts(analyze_detections(dets))]


@pytest.mark.parametrize("first, second", [
    (NEAR, CLOSE), (CLOSE, NEAR), (NEAR, TILTED), (TILTED, NEAR)])
def test_a_streak_from_another_place_is_counted_as_if_alone(first, second):
    a, b = _streak(first), _streak(second, throws=20, drop=19, seed=2)
    joined = analyze_detections(_after(a, b))
    (first_catches, _), (second_catches, ending) = _alone(a, b)
    # The first streak ends in the middle of the recording, not with the video.
    assert _counts(joined) == [(first_catches, "stop"), (second_catches, ending)]
    assert first_catches >= 12 and ending == "drop"


def test_joined_parts_agree_with_their_flights():
    joined = analyze_detections(_after(_streak(NEAR, drop=13), _streak(CLOSE, throws=20, drop=19, seed=2)))
    assert joined.meta["parts"] == 2
    assert [arc.id for arc in joined.arcs] == list(range(len(joined.arcs)))
    for run, drop in zip(joined.runs, joined.drops, strict=True):
        missed = joined.arcs[drop.arc_id]
        assert missed.id in run.arc_ids and missed.t_start < drop.t < missed.t_end
        assert run.end_t == drop.t
        assert all(run.start_t - 1 < joined.arcs[i].t_start < run.end_t + 1 for i in run.arc_ids)
    assert [c.arc_id for c in joined.catches] == [c.arc_id for c in landing_catches(joined)]
    heights = [run_hand_line(run, joined.hand_line_y) for run in joined.runs]
    assert heights == pytest.approx([NEAR.hand_y, CLOSE.hand_y], abs=.05)


def test_saved_parts_keep_their_hand_heights():
    joined = analyze_detections(_after(_streak(NEAR), _streak(CLOSE, throws=20, seed=2)))
    assert isinstance(joined.runs[0], OwnHeightRun)
    read = SessionResult.model_validate_json(joined.model_dump_json())
    assert landing_catches(read) == landing_catches(joined)
    assert read.model_dump() == joined.model_dump()


def _flights(dets):
    flights = []
    extract_arcs(dets, before_gravity=flights)
    return flights


def _caught(*streaks):
    """The catches that each streak shows on its own, on the clock of the recording."""
    return [c.t for dets in streaks for c in landing_catches(analyze_detections(dets))]


def test_a_change_needs_missing_catches_and_values_that_do_not_fit():
    near = _streak(NEAR)
    moved = _after(near, _streak(CLOSE, throws=20, seed=2))
    pause = max(d.t for d in near) + 2
    # The longer streak sets the shared gravity, so the count has only its catches.
    second = [d for d in moved if d.t > pause]
    assert times_between_parts(_flights(moved), _caught(second)) == [pytest.approx(pause, abs=.5)]
    # The count has every catch.
    assert times_between_parts(_flights(moved), _caught(near, second)) == []
    # The count lacks a streak, but not because of values that do not fit it.
    same = _after(near, _streak(NEAR, throws=20, seed=2))
    assert times_between_parts(_flights(same), _caught([d for d in same if d.t > pause])) == []


def test_other_movements_in_the_pause_do_not_hide_the_change():
    near = _streak(NEAR)
    moved = _after(near, _streak(CLOSE, throws=20, seed=2), pause=8.0)
    end = max(d.t for d in near)
    carried = [
        Arc(id=0, t_start=end + .5 + k, t_end=end + 1 + k, ay=ay, by=-.5 * ay, cy=.6, bx=0, cx=.4,
            n_points=15, rmse=.002)
        for k, ay in enumerate([.2, .9, .4, 2.5, .1, .6, 1.4])]
    second = _caught([d for d in moved if d.t > end + 4])
    cut, = times_between_parts([*_flights(moved), *carried], second)
    assert end < cut < end + 8


def test_a_short_try_stays_with_the_nearer_streak():
    near, short, close = _streak(NEAR), _streak(NEAR, throws=5, seed=3), _streak(CLOSE, throws=20, seed=2)
    with_try = _after(near, short, pause=3.0)
    moved = _after(with_try, close, pause=8.0)
    end = max(d.t for d in with_try)
    cut, = times_between_parts(_flights(moved), _caught([d for d in moved if d.t > end + 4]))
    assert end < cut < end + 8


@pytest.mark.parametrize("second", [NEAR, HIGH_THROWS])
def test_one_place_is_counted_as_a_whole(second, monkeypatch):
    dets = _after(_streak(NEAR), _streak(second, throws=20, drop=19, seed=2), pause=20.0)
    result = analyze_detections(dets)
    assert "parts" not in result.meta and len(result.runs) == 2
    monkeypatch.setattr(analyze, "times_between_parts", lambda flights, caught: [])
    assert analyze_detections(dets) == result


def test_parts_that_count_no_more_change_nothing(monkeypatch):
    dets = _after(_streak(NEAR), _streak(NEAR, throws=20, seed=2))
    whole = analyze_detections(dets)
    pause = (whole.runs[0].end_t + whole.runs[1].start_t) / 2
    monkeypatch.setattr(analyze, "times_between_parts", lambda flights, caught: [pause])
    assert analyze_detections(dets) == whole


@pytest.mark.parametrize("options", [{"whole_recording": False}, {"recover_merged_flights": False}])
def test_live_windows_and_enrollment_are_never_cut(options, monkeypatch):
    def fail(flights, caught):
        raise AssertionError("cut")

    monkeypatch.setattr(analyze, "times_between_parts", fail)
    analyze_detections(_after(_streak(NEAR), _streak(CLOSE, throws=20, seed=2)), **options)
