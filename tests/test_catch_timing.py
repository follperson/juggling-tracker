"""Reviewed contact coverage is an optional, independent timing denominator."""
import math

import pytest

from juggletrack.eval.catch_timing import evaluate_catch_timing, score_catch_windows
from juggletrack.eval.labels import ReviewedCatchWindow, VideoLabels
from juggletrack.types import Arc, CatchEvent, Run, SessionResult


def window(catches=(), start=0, end=4):
    return ReviewedCatchWindow(start_t=start, end_t=end, catches=[
        {"earliest_t": a, "latest_t": b} for a, b in catches
    ])


def prediction(t, arc_id=0):
    return CatchEvent(t=t, x=.5, arc_id=arc_id)


def test_overlapping_brackets_use_maximum_cardinality_not_nearest_time():
    # Taking the broad first bracket for t=1 would incorrectly lose t=3.
    result = score_catch_windows([prediction(1), prediction(3, 1)],
                                [window([(0, 3), (1, 1)])])
    assert (result["tp"], result["fp"], result["fn"]) == (2, 0, 0)
    assert [m["reference_index"] for m in result["windows"][0]["matches"]] == [1, 0]


def test_simultaneous_contacts_are_distinct_and_bounds_are_inclusive():
    result = score_catch_windows([prediction(1, 3), prediction(1, 7), prediction(2, 9)],
                                [window([(1, 1), (1, 1), (1.5, 2)])])
    assert result["tp"] == 3
    assert [m["arc_id"] for m in result["windows"][0]["matches"]] == [3, 7, 9]


def test_only_reviewed_half_open_coverage_counts_without_tolerance():
    result = score_catch_windows(
        [prediction(.9), prediction(1), prediction(1.99), prediction(2), prediction(3)],
        [window([(1.01, 1.02)], start=1, end=2)],
    )
    assert (result["tp"], result["fp"], result["fn"]) == (0, 2, 1)
    assert result["windows"][0]["misses"] == [
        {"reference_index": 0, "earliest_t": 1.01, "latest_t": 1.02}]
    assert result["precision"] == 0 and result["recall"] == 0


def test_empty_reviewed_negative_is_not_missing_timing():
    negative = score_catch_windows([prediction(1)], [window()])
    assert (negative["tp"], negative["fp"], negative["fn"]) == (0, 1, 0)
    assert negative["precision"] == 0 and negative["recall"] is None
    empty = score_catch_windows([], [window()])
    assert empty["precision"] is None and empty["recall"] is None
    assert empty["reviewed_seconds"] == 4


@pytest.mark.parametrize("bad", [
    {"start_t": -1, "end_t": 2, "catches": []},
    {"start_t": 2, "end_t": 2, "catches": []},
    {"start_t": 3, "end_t": 2, "catches": []},
    {"start_t": 0, "end_t": math.inf, "catches": []},
    {"start_t": math.nan, "end_t": 2, "catches": []},
    {"start_t": 0, "end_t": 2},  # exhaustive list must be explicit
    {"start_t": 0, "end_t": 2, "catches": [{"earliest_t": 1, "latest_t": .9}]},
    {"start_t": 0, "end_t": 2, "catches": [{"earliest_t": 1, "latest_t": 2}]},
    {"start_t": 1, "end_t": 2, "catches": [{"earliest_t": .9, "latest_t": 1}]},
    {"start_t": 0, "end_t": 2, "catches": [{"earliest_t": 1, "latest_t": math.nan}]},
])
def test_rejects_invalid_coverage_and_contact_bounds(bad):
    with pytest.raises(ValueError):
        ReviewedCatchWindow.model_validate(bad)


def test_overlapping_coverage_rejected_but_adjacent_windows_allowed():
    with pytest.raises(ValueError, match="overlap"):
        VideoLabels(video="v", catch_windows=[window(start=1, end=3), window(start=0, end=2)])
    VideoLabels(video="v", catch_windows=[window(start=1, end=2), window(start=0, end=1)])
    with pytest.raises(ValueError, match="overlap"):
        score_catch_windows([prediction(1)], [window([(1, 1)]), window([(1, 1)])])


def test_only_surviving_run_arcs_supply_predictions():
    def arc(i):
        return Arc(id=i, t_start=0, t_end=2, ay=1, by=-2, cy=.65,
                   bx=0, cx=.5, n_points=20, rmse=0)
    session = SessionResult(
        arcs=[arc(1), arc(2)], hand_line_y=.65,
        runs=[Run(start_t=0, end_t=2, catches=1, throws=1, arc_ids=[2])],
    )
    result = evaluate_catch_timing(session, [window([(2, 2), (2, 2)])])
    assert (result["tp"], result["fp"], result["fn"]) == (1, 0, 1)
    assert result["windows"][0]["matches"][0]["arc_id"] == 2
    session.runs[0].catches = 2
    with pytest.raises(ValueError, match="disagree"):
        evaluate_catch_timing(session, [window([(2, 2)])])
    session.runs = []
    result = evaluate_catch_timing(session, [window([(2, 2)])])
    assert (result["tp"], result["fp"], result["fn"]) == (0, 0, 1)


def timed_session(crossings, reported=None):
    from juggletrack.types import TimedCatch
    arcs = [Arc(id=i, t_start=t - 2, t_end=t, ay=1, by=-2, cy=.65,
                bx=0, cx=.5, n_points=20, rmse=0) for i, t in enumerate(crossings)]
    return SessionResult(
        arcs=arcs, hand_line_y=.65,
        runs=[Run(start_t=0, end_t=10, catches=len(arcs), throws=len(arcs),
                  arc_ids=[a.id for a in arcs])],
        catches=None if reported is None else [
            TimedCatch(t=r, crossing_t=c, crossing_x=.5, x=.5, arc_id=i,
                       timing_source="ball_motion")
            for i, (c, r) in enumerate(zip(crossings, reported))],
    )


def compare(crossings, reported, windows, **kwargs):
    from juggletrack.eval.catch_timing import compare_catch_clocks
    return compare_catch_clocks(timed_session(crossings, reported), windows, **kwargs)


def test_dual_clock_uses_frozen_associations_and_signed_original_bracket_errors():
    result = compare([2, 3], [3, 2], [window([(1.9, 2.1), (2.9, 3.1)])],
                     diagnostic_tolerance_s=.95)
    pairs = result["windows"][0]["matches"]
    assert [p["arc_id"] for p in pairs] == [0, 1]
    assert [p["reported"]["direction"] for p in pairs] == ["late", "early"]
    assert pairs[0]["reported"]["signed_error_s"] == pytest.approx(.9)
    assert not pairs[0]["reported"]["inside_bracket"]
    assert pairs[0]["reported"]["within_diagnostic_tolerance"]
    assert result["clocks"]["crossing"]["inside_bracket"] == 2
    strict = compare([2, 3], [3, 2], [window([(1.9, 2.1), (2.9, 3.1)])])
    assert strict["clocks"]["reported"]["within_diagnostic_tolerance"] == 0
    assert result["associated_pairs"] == strict["associated_pairs"] == 2


def test_sparse_repeated_overlapping_candidates_do_not_double_match():
    result = compare([2, 2, 3.5], [2, 2, 3.5],
                     [window([(1, 3), (2, 2), (3.8, 3.9)])],
                     association_tolerance_s=0)
    assert result["associated_pairs"] == 2
    assert result["extra_reports"] == result["missed_references"] == 1
    pairs = result["windows"][0]["matches"]
    assert len({p["arc_id"] for p in pairs}) == len({p["reference_index"] for p in pairs}) == 2


def test_boundary_crossings_are_retained_and_negative_windows_are_scored():
    result = compare([1.9, 2, 3, 4], [2.1, 1.9, 3.1, 3.9],
                     [window([(2.1, 2.2)], start=2, end=3), window(start=3, end=4)])
    assert result["associated_pairs"] == 1
    assert result["extra_reports"] == 1
    assert [e["arc_id"] for e in result["outside_reviewed_windows"]] == [0, 3]
    assert result["outside_reviewed_windows"][0]["reported_window_index"] == 0
    assert result["windows"][0]["matches"][0]["reported_window_index"] is None
    assert result["windows"][1]["extra_reports"][0]["arc_id"] == 2


def test_legacy_sessions_fall_back_to_identical_clocks_and_zero_counts_stay_explicit():
    result = compare([2], None, [window([(2, 2)])])
    assert result["clocks"]["crossing"] == result["clocks"]["reported"]
    empty = compare([], None, [window()])
    assert empty["associated_pairs"] == empty["extra_reports"] == empty["missed_references"] == 0
    assert empty["clocks"]["reported"]["inside_bracket"] == 0


@pytest.mark.parametrize("value", [-1, math.inf, math.nan])
@pytest.mark.parametrize("key", ["diagnostic_tolerance_s", "association_tolerance_s"])
def test_dual_clock_rejects_invalid_tolerances(value, key):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        compare([], None, [], **{key: value})


def test_dual_clock_rejects_nonfinite_reported_times():
    with pytest.raises(ValueError, match="finite"):
        compare([2], [math.nan], [window()])


def test_asymmetric_brackets_use_distance_to_nearest_endpoint_not_midpoint():
    result = compare([1, 2], [.9, 2.3], [window([(1, 1.2), (2, 2.25)])],
                     diagnostic_tolerance_s=.06)
    first, second = result["windows"][0]["matches"]
    assert first["reported"]["signed_error_s"] == pytest.approx(-.1)
    assert second["reported"]["signed_error_s"] == pytest.approx(.05)
    assert not first["reported"]["within_diagnostic_tolerance"]
    assert second["reported"]["within_diagnostic_tolerance"]


def test_diagnostic_tolerance_cannot_admit_an_unassociated_report():
    result = compare([2], [1], [window([(1, 1)])], association_tolerance_s=.1,
                     diagnostic_tolerance_s=10)
    assert result["associated_pairs"] == 0
    assert result["extra_reports"] == result["missed_references"] == 1


def test_block_alignment_matches_dense_reference_objective_and_stable_ties():
    import random
    from juggletrack.eval.catch_timing import _associate_clocks
    from juggletrack.eval.labels import CatchBracket
    from juggletrack.types import TimedCatch

    def dense(preds, refs, tolerance):
        n, m = len(preds), len(refs)
        costs = [[(0, 0.)] * (m + 1) for _ in range(n + 1)]
        paths = [[[] for _ in range(m + 1)] for _ in range(n + 1)]
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                t, b = preds[i - 1][1].crossing_t, refs[j - 1][1]
                distance = max(b.earliest_t - t, t - b.latest_t, 0.)
                options = [(costs[i - 1][j], paths[i - 1][j]),
                           (costs[i][j - 1], paths[i][j - 1])]
                if distance <= tolerance:
                    count, total = costs[i - 1][j - 1]
                    options.insert(0, ((count - 1, total + distance),
                                       paths[i - 1][j - 1] + [(i - 1, j - 1)]))
                costs[i][j], paths[i][j] = min(options, key=lambda x: x[0])
        return paths[n][m]

    rng = random.Random(610)
    for _ in range(400):
        times = sorted(rng.choice([0, .25, .5, 1, 2, 4]) for _ in range(rng.randrange(8)))
        preds = [(i, TimedCatch(t=t, crossing_t=t, crossing_x=.5, x=.5,
                               arc_id=i, timing_source="hand_line")) for i, t in enumerate(times)]
        brackets = [CatchBracket(earliest_t=(a := rng.choice([0, .5, 1, 3])),
                                 latest_t=a + rng.choice([0, .25, 1, 3]))
                    for _ in range(rng.randrange(8))]
        refs = sorted(enumerate(brackets), key=lambda p: (
            (p[1].earliest_t + p[1].latest_t) / 2, p[1].earliest_t, p[1].latest_t, p[0]))
        tolerance = rng.choice([0, .125, .5])
        actual = _associate_clocks(preds, refs, tolerance)
        expected = dense(preds, refs, tolerance)
        def objective(pairs):
            return (-len(pairs), sum(max(refs[j][1].earliest_t - preds[i][1].crossing_t,
                                        preds[i][1].crossing_t - refs[j][1].latest_t, 0.)
                                     for i, j in pairs))
        assert objective(actual) == objective(expected)
        assert actual == _associate_clocks(preds, refs, tolerance)
        # A single admission component retains the previous dense tie rule exactly.
        if refs and max(b.earliest_t for _, b in refs) <= min(b.latest_t for _, b in refs):
            assert actual == expected


def test_long_sparse_window_alignment_stays_bounded():
    import tracemalloc
    from juggletrack.eval.catch_timing import _associate_clocks
    from juggletrack.eval.labels import CatchBracket
    from juggletrack.types import TimedCatch
    n = 4000
    preds = [(i, TimedCatch(t=i, crossing_t=i, crossing_x=.5, x=.5,
                           arc_id=i, timing_source="hand_line")) for i in range(n)]
    refs = [(i, CatchBracket(earliest_t=i, latest_t=i)) for i in range(n)]
    tracemalloc.start()
    try:
        assert _associate_clocks(preds, refs, .14) == [(i, i) for i in range(n)]
        assert tracemalloc.get_traced_memory()[1] < 8_000_000
    finally:
        tracemalloc.stop()
    assert _associate_clocks(preds, [], .14) == []
    assert _associate_clocks([], refs, .14) == []


def test_dense_and_disconnected_duplicate_ties_are_explicit():
    dense = compare([2, 2], [2, 2], [window([(2, 2)])], association_tolerance_s=0)
    assert dense["windows"][0]["matches"][0]["arc_id"] == 1
    assert dense["windows"][0]["extra_reports"][0]["arc_id"] == 0
    # A later disconnected component does not change the first block's tie.
    split = compare([2, 2, 3], [2, 2, 3], [window([(2, 2), (3, 3)])],
                    association_tolerance_s=0)
    assert [p["arc_id"] for p in split["windows"][0]["matches"]] == [1, 2]
