import numpy as np
import pytest

from juggletrack.arcs.extract import _link_fragments, _pair_frame, extract_arcs
from juggletrack.sim import simulate_cascade


@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("noise", [0, .001])
def test_frame_assignment_preserves_ball_identity_at_first_crossing(mirrored, noise):
    sim = simulate_cascade(8, fps=50, include_held=True, noise=noise, seed=7239)
    rows = [
        (d.t, 1 - d.x if mirrored else d.x, d.y, d.confidence, identity)
        for d, identity in zip(sim.detections, sim.ball_ids, strict=True)
        if d.frame_idx % 5 == 3 and d.t <= 1.36
    ]
    rows.sort()
    points = np.asarray(rows)[:, :4]
    fragments = _link_fragments(points, .18, .08, frame_assignment=True)

    for identity, count in ((1, 8), (2, 4)):
        owner, = [
            frag for frag in fragments
            if any(rows[i][0] == 1.26 and rows[i][4] == identity for i in frag)
        ]
        assert len(owner) == count
        assert {rows[i][4] for i in owner} == {identity}


def test_frame_assignment_prefers_two_feasible_pairs_to_one_near_match():
    points = np.array([[.015, 0.], [-.07, 0.]])
    predictions = [(0, 0., 0.), (1, .09, 0.)]
    assert _pair_frame(points, predictions, .08) == {0: predictions[1], 1: predictions[0]}


def test_extract_uses_frame_assignment_for_reflected_sparse_held_balls():
    sim = simulate_cascade(60, fps=50, include_held=True, seed=7239)
    left = [d for d in sim.detections if d.frame_idx % 5 == 3]
    right = [d.model_copy(update={"x": 1 - d.x}) for d in left]
    original = extract_arcs(left, frame_assignment=True)
    reflected = extract_arcs(right, frame_assignment=True)
    assert len(original) == len(reflected) == 60
    for a, b in zip(original, reflected, strict=True):
        assert (a.t_start, a.t_end, a.ay, a.bx, a.cx) == pytest.approx(
            (b.t_start, b.t_end, b.ay, -b.bx, 1 - b.cx)
        )

@pytest.mark.parametrize("noise", [0, .001])
def test_held_sparse_retry_keeps_the_contact_on_the_same_throw(noise):
    from juggletrack.analyze import AnalyzeConfig, analyze_detections
    from juggletrack.events.catches import reported_catches

    sim = simulate_cascade(60, fps=50, include_held=True, noise=noise, seed=7239)
    rows = [d.model_copy(update={"x": 1 - d.x}) for d in sim.detections if d.frame_idx % 5 == 3]
    assert analyze_detections(rows).drops
    result = analyze_detections(rows, AnalyzeConfig(recover_noisy_flights=True))
    assert not result.drops
    # A ball already occupies the hand on the final approach. Require a
    # distinct arrival, even when this leaves the take one short.
    reports = reported_catches(result)
    assert [c.t for c in reports] == pytest.approx(sim.catch_times[:-1], abs=.05)
    by_id = {a.id: a for a in result.arcs}
    for event, start in zip(reports, sim.throw_times[:-1], strict=True):
        arc = by_id[event.arc_id]
        assert arc.apex_t() == pytest.approx(start + sim.params.flight_s / 2, abs=.05)


@pytest.mark.parametrize("case", ["missing", "changed_size", "fall", "other_view"])
def test_held_sparse_retry_needs_a_complete_cascade_and_a_false_drop(case):
    from juggletrack.analyze import AnalyzeConfig, analyze_detections

    loss = case == "fall"
    sim = simulate_cascade(60, fps=50, include_held=True, seed=7239,
                           drop_at_throw=26 if loss else None, continue_after_drop=loss)
    rows = []
    for d in sim.detections:
        if d.frame_idx % 5 != 3:
            continue
        if case != "other_view":
            d = d.model_copy(update={"x": 1 - d.x})
        if case == "missing" and d.t == 1.76 and d.y > .64:
            continue
        if case == "changed_size":
            d = d.model_copy(update={"w": .06 if d.t == 1.76 else .025, "h": .03})
        rows.append(d)
    original = analyze_detections(rows)
    result = analyze_detections(rows, AnalyzeConfig(recover_noisy_flights=True))
    assert "held_cascade_recovered" not in result.meta
    assert result.drops == original.drops


def test_wobbling_held_ball_does_not_confirm_an_occluded_last_miss():
    from juggletrack.analyze import AnalyzeConfig, analyze_detections
    from juggletrack.events.catches import reported_catches

    sim = simulate_cascade(60, fps=50, include_held=True, drop_at_throw=59)
    rows = []
    for d, prop in zip(sim.detections, sim.ball_ids, strict=True):
        if d.frame_idx % 5 != 3 or d.t > 28.56 or (prop == 3 and d.t > sim.missed_catch_t):
            continue
        offset = .015 if prop == 1 and d.t == 28.06 else 0
        rows.append(d.model_copy(update={"x": 1 - d.x + offset}))
    result = analyze_detections(rows, AnalyzeConfig(recover_noisy_flights=True))
    assert [c.t for c in reported_catches(result)] == pytest.approx(sim.catch_times, abs=.05)
