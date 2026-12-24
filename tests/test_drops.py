import pytest

from juggletrack.analyze import analyze_detections
from juggletrack.arcs.extract import extract_arcs
from juggletrack.events.catches import derive_events, hand_line_crossings
from juggletrack.events.drops import detect_drops
from juggletrack.events.handline import estimate_hand_line
from juggletrack.events.runs import segment_runs
from juggletrack.sim import CascadeParams, simulate_cascade
from juggletrack.types import Arc, Run


def pipeline(dets):
    arcs = extract_arcs(dets)
    hl = estimate_hand_line(arcs)
    throws, catches = derive_events(arcs, hl)
    runs = segment_runs(arcs, throws, catches, hl)
    drops, runs = detect_drops(arcs, runs, hl)
    return arcs, hl, drops, runs


def test_drop_detected_with_signals():
    r = simulate_cascade(n_throws=20, fps=30.0, drop_at_throw=8, seed=1)
    _, _, drops, runs = pipeline(r.detections)
    assert len(drops) == 1
    d = drops[0]
    assert len(d.signals) >= 2
    assert "floor_descent" in d.signals
    assert d.t == pytest.approx(r.missed_catch_t, abs=0.1)
    assert runs[0].end_reason == "drop"


def test_clean_stop_is_not_a_drop():
    r = simulate_cascade(n_throws=12, fps=30.0, seed=1)
    _, _, drops, runs = pipeline(r.detections)
    assert drops == []
    assert runs[0].end_reason == "stop"


def test_noisy_clean_run_no_false_drops():
    r = simulate_cascade(n_throws=14, fps=30.0, noise=0.004, dropout=0.15, seed=6)
    _, _, drops, runs = pipeline(r.detections)
    assert drops == []
    assert runs and runs[0].end_reason == "stop"


def _make_floor_candidate(arc_id: int, t_start: float, duration: float = 1.31) -> Arc:
    """A hand-crafted flight arc thrown from hand_line=0.65 with g=2.0 (ay=1.0).

    It would normally return to the hand line at dt=1.1 (a catch), but its
    fitted window is extended past that (by default to dt=1.31) so it keeps
    falling past the hand line toward the floor: with the default duration,
    y_at(t_end) ~= 0.925 (well past hand_line + floor_margin=0.75) with
    positive (downward) terminal velocity. This is exactly the shape that
    makes floor_descent fire in detect_drops.
    """
    return Arc(
        id=arc_id, t_start=t_start, t_end=t_start + duration,
        ay=1.0, by=-1.1, cy=0.65, bx=0.0, cx=0.5,
        n_points=10, rmse=0.01,
    )


def test_continuing_pattern_suppresses_collapse_signal():
    """floor_descent alone (1 of 3 signals) must not become a drop when the
    juggler actually kept the pattern going: a genuine new throw starting
    ~1 period after the candidate's falling hand-line crossing suppresses
    periodicity_collapse, so len(signals) stays at 1 and no DropEvent fires.
    """
    hand_line = 0.65
    period = 0.45
    cand = _make_floor_candidate(1, t_start=10.0)
    _, miss_t = hand_line_crossings(cand, hand_line)

    # A normal juggling arc (rises well above hand_line, so `stays_low` is
    # false and it can never be mistaken for a bounce) that starts shortly
    # after the miss and is caught cleanly -- the pattern continuing.
    continuing = Arc(
        id=2, t_start=miss_t + period, t_end=miss_t + period + 1.1,
        ay=1.0, by=-1.1, cy=0.65, bx=0.0, cx=0.55,
        n_points=10, rmse=0.01,
    )
    run = Run(
        start_t=cand.t_start, end_t=miss_t, catches=1, throws=2,
        arc_ids=[cand.id, continuing.id], period_s=period, end_reason="stop", event_rules=2,
    )

    drops, runs = detect_drops([cand, continuing], [run], hand_line)

    assert drops == []
    assert runs[0].end_reason == "stop"


def test_dead_pattern_fires_collapse_signal():
    """Same floor candidate as above, but with no arc starting after the
    miss: the pattern died, so periodicity_collapse joins floor_descent and
    a DropEvent fires with both signals.
    """
    hand_line = 0.65
    period = 0.45
    cand = _make_floor_candidate(1, t_start=10.0)
    _, miss_t = hand_line_crossings(cand, hand_line)

    run = Run(
        start_t=cand.t_start, end_t=miss_t, catches=0, throws=1,
        arc_ids=[cand.id], period_s=period, end_reason="stop", event_rules=2,
    )

    drops, runs = detect_drops([cand], [run], hand_line)

    assert len(drops) == 1
    d = drops[0]
    assert d.arc_id == cand.id
    assert d.t == pytest.approx(miss_t)
    assert "floor_descent" in d.signals
    assert "periodicity_collapse" in d.signals
    assert runs[0].end_reason == "drop"


def test_pre_miss_arc_does_not_suppress_collapse():
    """periodicity_collapse must key off *when* the other arc starts, not
    merely whether one exists in the run. A ball already in flight before
    the miss (thrown pre-drop, landing shortly after due to reaction
    latency) is an artifact of the drop itself -- its mere presence must
    not suppress periodicity_collapse. A mutant that suppresses on
    `any(a.id != cand.id for a in run_arcs)` (ignoring timing entirely)
    would pass this arc through and wrongly cancel the signal.
    """
    hand_line = 0.65
    period = 0.45
    cand = _make_floor_candidate(1, t_start=10.0)
    _, miss_t = hand_line_crossings(cand, hand_line)

    # A normal juggling arc (rises well above hand_line, caught cleanly at
    # the hand line so it is not itself a floor candidate) that was already
    # airborne 0.45s *before* the candidate's miss -- i.e. its t_start
    # precedes miss_t, so it falls outside the (miss_t, miss_t +
    # collapse_factor*period] window the real check requires.
    pre_miss = Arc(
        id=2, t_start=miss_t - 0.45, t_end=miss_t - 0.45 + 1.1,
        ay=1.0, by=-1.1, cy=0.65, bx=0.0, cx=0.55,
        n_points=10, rmse=0.01,
    )
    run = Run(
        start_t=cand.t_start, end_t=miss_t, catches=1, throws=2,
        arc_ids=[cand.id, pre_miss.id], period_s=period, end_reason="stop", event_rules=2,
    )

    drops, runs = detect_drops([cand, pre_miss], [run], hand_line)

    assert len(drops) == 1
    d = drops[0]
    assert d.arc_id == cand.id
    assert "floor_descent" in d.signals
    assert "periodicity_collapse" in d.signals
    assert runs[0].end_reason == "drop"


def test_late_arc_outside_window_does_not_suppress_collapse():
    """Same idea as the pre-miss case, but for the other edge of the
    window: an arc starting *after* miss_t + collapse_factor*period has
    closed (default collapse_factor=1.5, period=0.45 -> window closes at
    miss_t + 0.675) is too late to count as the pattern continuing, so it
    must not suppress periodicity_collapse either. Only an arc starting
    strictly inside (miss_t, miss_t + collapse_factor*period] is evidence
    the juggler kept going.
    """
    hand_line = 0.65
    period = 0.45
    cand = _make_floor_candidate(1, t_start=10.0)
    _, miss_t = hand_line_crossings(cand, hand_line)

    late = Arc(
        id=2, t_start=miss_t + 0.9, t_end=miss_t + 0.9 + 1.1,
        ay=1.0, by=-1.1, cy=0.65, bx=0.0, cx=0.55,
        n_points=10, rmse=0.01,
    )
    run = Run(
        start_t=cand.t_start, end_t=miss_t, catches=1, throws=2,
        arc_ids=[cand.id, late.id], period_s=period, end_reason="stop", event_rules=2,
    )

    drops, runs = detect_drops([cand, late], [run], hand_line)

    assert len(drops) == 1
    d = drops[0]
    assert d.arc_id == cand.id
    assert "floor_descent" in d.signals
    assert "periodicity_collapse" in d.signals
    assert runs[0].end_reason == "drop"


def test_dead_band_arc_is_drop_candidate():
    """Regression for the floor_margin dead band between catches.py and
    drops.py. Before FLOOR_MARGIN was unified, catches.py gated catches at
    floor_margin=0.10 and drops.py gated drop-candidacy at floor_margin=0.12.
    An arc ending strictly between those two margins below the hand line
    (here ~0.107 below, i.e. y_end = hand_line + 0.107) failed *both* gates:
    the catch gate (0.107 > 0.10, so no catch) and the drop-candidacy gate
    (0.107 is not > 0.12, so detect_drops's `end_y <= hand_line +
    floor_margin` short-circuit treated it as "caught, not dropped" and
    skipped it) -- yielding neither a CatchEvent nor a DropEvent: a silent
    misclassification.

    With both gates unified to FLOOR_MARGIN=0.10, 0.107 > 0.10 clears the
    drop-candidacy gate, so this now correctly yields a DropEvent
    (floor_descent + periodicity_collapse) and still no catch.
    """
    hand_line = 0.65
    period = 0.45
    cand = _make_floor_candidate(1, t_start=10.0, duration=1.19)
    assert cand.y_at(cand.t_end) == pytest.approx(0.7571, abs=1e-4)

    throws, catches = derive_events([cand], hand_line)
    assert len(throws) == 1
    assert catches == []

    run = Run(
        start_t=cand.t_start, end_t=cand.t_end, catches=0, throws=1,
        arc_ids=[cand.id], period_s=period, end_reason="stop", event_rules=2,
    )
    drops, runs = detect_drops([cand], [run], hand_line)

    assert len(drops) == 1
    d = drops[0]
    assert d.arc_id == cand.id
    assert "floor_descent" in d.signals
    assert "periodicity_collapse" in d.signals
    assert runs[0].end_reason == "drop"


def test_opt_in_diagnostics_expose_unowned_continuation_without_changing_events():
    """Another run's throw explains a collapse discrepancy, not prop survival."""
    cand = _make_floor_candidate(1, t_start=10.0)
    _, miss_t = hand_line_crossings(cand, 0.65)
    other = cand.model_copy(update={
        "id": 2, "t_start": miss_t + 0.2, "t_end": miss_t + 1.3,
    })
    run = Run(start_t=10.0, end_t=12.0, catches=0, throws=1,
              arc_ids=[1], period_s=0.45, event_rules=2)
    expected = detect_drops([cand, other], [run], 0.65)
    diagnostics = []
    actual = detect_drops([cand, other], [run], 0.65, diagnostics=diagnostics)
    assert actual == expected
    assert len(actual[0]) == 1
    assert len(diagnostics) == 1
    d = diagnostics[0]
    assert d.run_continuation_ids == ()
    assert d.global_continuation_ids == (2,)
    assert d.emitted
    assert d.signals == ("floor_descent", "periodicity_collapse")
    assert d.endpoint_y > d.floor_threshold_y


def test_diagnostics_include_suppressed_candidates_and_preserve_existing_entries():
    cand = _make_floor_candidate(1, t_start=10.0)
    _, miss_t = hand_line_crossings(cand, 0.65)
    other = cand.model_copy(update={
        "id": 2, "t_start": miss_t + 0.2, "t_end": miss_t + 1.3,
    })
    run = Run(start_t=10.0, end_t=13.0, catches=1, throws=2,
              arc_ids=[1, 2], period_s=0.45, event_rules=2)
    diagnostics = []
    detect_drops([cand, other], [run], 0.65, diagnostics=diagnostics)
    first = diagnostics[0]
    assert first.run_continuation_ids == (2,)
    assert first.global_continuation_ids == (2,)
    assert first.signals == ("floor_descent",)
    assert not first.emitted
    count = len(diagnostics)
    detect_drops([cand, other], [run], 0.65, diagnostics=diagnostics)
    assert len(diagnostics) == 2 * count
    assert diagnostics[0] == first


@pytest.mark.parametrize("past_hand, expected", [(0.004, []), (0.20, [3])])
def test_drop_needs_observed_descent_past_peer_hand_height(past_hand, expected):
    # Tracking the peers late biases the shared hand line upward. Their
    # landings still locate the hand at 0.65. A last flight that ends there
    # within the fit error looks like an ordinary catch, even on a dead run.
    peers = []
    for i in range(3):
        flight = _make_floor_candidate(i, float(i), duration=1.1)
        start = flight.t_start + 0.3
        peers.append(flight.model_copy(update={
            "t_start": start, "by": flight.vy_at(start), "cy": flight.y_at(start),
        }))
    candidate = _make_floor_candidate(3, 3.0, duration=1.1 + past_hand)
    arcs = [*peers, candidate]
    run = Run(start_t=0, end_t=candidate.t_end, catches=3, throws=4,
              arc_ids=[a.id for a in arcs], period_s=1.0, event_rules=2)
    diagnostics = []
    drops, _ = detect_drops(arcs, [run], hand_line=0.53, diagnostics=diagnostics)

    assert [d.arc_id for d in drops] == expected
    if drops:
        assert drops[0].t == pytest.approx(4.1)
    # The trace explains the decision whether or not it became a drop.
    traced = next(d for d in diagnostics if d.arc_id == 3)
    assert traced.emitted == bool(expected)
    assert traced.miss_line_y == pytest.approx(0.65)
    assert detect_drops(arcs, [run], hand_line=0.53)[0] == drops


def test_a_saved_run_is_judged_by_the_drop_rules_that_counted_it():
    """The same dead run, whose last flight ends at its peers' landing height:
    a drop at the session's hand line, and an ordinary catch at theirs."""
    arcs = [_make_floor_candidate(i, float(i), duration=1.1) for i in range(4)]
    run = Run(start_t=0, end_t=4.1, catches=0, throws=4,
              arc_ids=[a.id for a in arcs], period_s=1.0)
    assert [d.arc_id for d in detect_drops(arcs, [run], hand_line=0.53)[0]] == [3]
    current = run.model_copy(update={"event_rules": 2})
    assert detect_drops(arcs, [current], hand_line=0.53)[0] == []


def test_a_throw_released_just_before_the_miss_does_not_hide_the_drop():
    candidate = _make_floor_candidate(0, 0.0)
    candidate = candidate.model_copy(update={"n_points": 40})
    _, miss = hand_line_crossings(candidate, 0.65)
    following = _make_floor_candidate(1, miss - 0.004, duration=1.1)
    run = Run(start_t=0, end_t=following.t_end, catches=1, throws=2,
              arc_ids=[0, 1], period_s=0.45, event_rules=2)

    drops, _ = detect_drops([candidate, following], [run], hand_line=0.65)
    assert [d.arc_id for d in drops] == [0]


@pytest.mark.parametrize("seed", range(4))
def test_a_ball_that_lands_without_a_bounce_is_a_drop(seed):
    """The other hand throws almost as the ball falls past, and there is no
    bounce to confirm the fall."""
    params = CascadeParams(period_s=0.3, dwell_s=0.285, restitution=0.05, g=2.4 / 0.615**2)
    clip = simulate_cascade(n_throws=16, params=params, noise=0.002, dropout=0.05,
                            seed=seed, drop_at_throw=6 + seed)
    drops = analyze_detections(clip.detections).drops
    assert any(d.t == pytest.approx(clip.missed_catch_t, abs=0.05) for d in drops)


@pytest.mark.parametrize("first_fall", [0, 1])
def test_several_falls_do_not_move_the_estimated_hands_to_the_floor(first_fall):
    arcs = [
        _make_floor_candidate(i, i * 0.2, duration=1.31 if i >= first_fall else 1.1)
        for i in range(4)
    ]
    hand_line = estimate_hand_line(arcs)
    throws, catches = derive_events(arcs, hand_line)
    runs = segment_runs(arcs, throws, catches, hand_line)
    drops, _ = detect_drops(arcs, runs, hand_line)

    assert [d.arc_id for d in drops] == list(range(first_fall, 4))
    assert [d.t for d in drops] == pytest.approx([1.1 + i * 0.2 for i in range(first_fall, 4)])


@pytest.mark.parametrize("miss_last", [False, True])
def test_truncated_launches_do_not_bound_hand_height(miss_last):
    arcs = []
    for i in range(4):
        missed = i == 3 and miss_last
        a = _make_floor_candidate(i, i * 0.45, duration=1.31 if missed else 1.1)
        start = a.t_start + (0.8 if missed else 0.3)
        arcs.append(a.model_copy(update={
            "t_start": start, "by": a.vy_at(start), "cy": a.y_at(start),
        }))
    line = estimate_hand_line(arcs)
    throws, catches = derive_events(arcs, line)
    runs = segment_runs(arcs, throws, catches, line)
    drops, _ = detect_drops(arcs, runs, line)

    assert [d.arc_id for d in drops] == ([3] if miss_last else [])
    if miss_last:
        assert drops[0].t == pytest.approx(3 * 0.45 + 1.1)


def test_reading_a_run_again_finds_the_drops_after_the_one_that_ended_it():
    """The floor check reads the runs again after it has found another loss."""
    arcs = [_make_floor_candidate(k, 0.5 * k, duration=1.1) for k in range(12)]
    for k in (2, 8):
        fall = _make_floor_candidate(k, 0.5 * k)
        # The ball bounces low, a moment after it hit the floor.
        bounce = Arc(id=20 + k, t_start=fall.t_end + 0.1, t_end=fall.t_end + 0.4, ay=1.0,
                     by=-0.3, cy=0.92, bx=0.0, cx=0.5, n_points=9, rmse=0.01)
        arcs[k] = fall
        arcs.append(bounce)
    throws, catches = derive_events(arcs, 0.65)
    drops, runs = detect_drops(arcs, segment_runs(arcs, throws, catches, 0.65), 0.65)
    assert [d.arc_id for d in drops] == [2, 8]
    assert runs[0].end_t == drops[0].t
    assert detect_drops(arcs, runs, 0.65) == (drops, runs)
