from unittest.mock import patch

import pytest

from juggletrack.analyze import AnalyzeConfig, analyze_detections
from juggletrack.events.catches import reported_catches
from juggletrack.sim import simulate_cascade
from juggletrack.types import Detection


@pytest.mark.parametrize(("noise", "recovered"), [(0, 31), (.001, 27)])
def test_held_arrivals_recover_every_trajectory_and_preserve_existing_reports(noise, recovered):
    sim = simulate_cascade(60, fps=50, include_held=True, noise=noise, seed=7239)
    rows = [d for d in sim.detections if d.frame_idx % 5 == 4]
    before = analyze_detections(rows)
    result = analyze_detections(rows, AnalyzeConfig(recover_noisy_flights=True))

    assert not before.drops and not result.drops
    assert result.hand_line_y == before.hand_line_y
    assert result.meta["noisy_flights_recovered"] == recovered
    assert [run.catches for run in result.runs] == [60]
    assert len(reported_catches(before)) == 60 - recovered
    old_arcs = {a.id: a for a in before.arcs}
    new_arcs = {a.id: a for a in result.arcs}
    events = reported_catches(result)
    new_events = {event.arc_id: event for event in events}
    for event in reported_catches(before):
        assert new_events[event.arc_id] == event
        assert new_arcs[event.arc_id] == old_arcs[event.arc_id]
    for event, launch, catch in zip(events, sim.throw_times, sim.catch_times, strict=True):
        assert event.t == pytest.approx(catch, abs=.14)
        assert new_arcs[event.arc_id].apex_t() == pytest.approx(launch + sim.params.flight_s / 2, abs=.10)


@pytest.mark.parametrize("case", ["missing_hold", "fall", "occluded_fall", "occupied_hand", "swapped_size"])
def test_held_arrivals_require_a_distinct_witnessed_contact(case):
    falls = case in {"fall", "occluded_fall"}
    sim = simulate_cascade(60, fps=50, include_held=True, noise=.001, seed=7239,
                           drop_at_throw=3 if falls else None, continue_after_drop=falls)
    rows = []
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if d.frame_idx % 5 != 4:
            continue
        if case == "occluded_fall" and ball == 1 and d.t > sim.missed_catch_t:
            continue
        if case == "missing_hold" and d.t == 1.68 and d.y > .64:
            continue
        if case == "swapped_size":
            d = d.model_copy(update={"w": .06 if d.t == 1.68 and d.y > .64 else .025, "h": .03})
        rows.append(d)
    if case == "occupied_hand":
        held = next(d for d in rows if d.t == 1.68 and d.y > .64)
        rows.append(held.model_copy(update={"t": 1.58, "frame_idx": 79}))

    # Leave all other experimental recoveries enabled in both passes.
    config = AnalyzeConfig(recover_noisy_flights=True)
    with patch("juggletrack.arcs.local_cascade._restore_held_arrivals", return_value=None):
        before = analyze_detections(rows, config)
    after = analyze_detections(rows, config)
    assert after == before


@pytest.mark.parametrize("frame", [64, 69])
def test_displaced_spare_before_third_launch_can_conceal_a_missed_catch(frame):
    sim = simulate_cascade(60, fps=50, include_held=True)
    rows = [d for d in sim.detections if d.frame_idx % 5 == 4]
    # The original ball disappears behind the hand at 1.60 s. A spare
    # visible on approach can replace it in the hold at 1.68 s.
    rows.append(Detection(frame_idx=frame, t=frame / 50, x=.71, y=sim.params.hand_y))
    rows.sort(key=lambda d: d.frame_idx)
    result = analyze_detections(rows, AnalyzeConfig(recover_noisy_flights=True))
    assert all(abs(c.t - sim.catch_times[0]) > .14 for c in reported_catches(result))


def test_spare_on_wrong_side_before_approach_cannot_replace_an_occluded_miss():
    sim = simulate_cascade(60, fps=50, include_held=True, noise=.001, seed=7239)
    rows = []
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if d.frame_idx % 5 != 4:
            continue
        # Throw 9 reaches the left hand. The visible hold is instead a
        # spare on the right, ready to replace a missed throw 10.
        if d.t == 5.68 and ball == 1:
            d = d.model_copy(update={"x": .683})
        rows.append(d)
    result = analyze_detections(rows, AnalyzeConfig(recover_noisy_flights=True))
    assert all(abs(c.t - sim.catch_times[10]) > .14 for c in reported_catches(result))


def test_a_nearby_spare_cannot_supply_the_end_of_a_previous_descent():
    sim = simulate_cascade(60, fps=50, include_held=True, noise=.001, seed=7239)
    rows = []
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if d.frame_idx % 5 != 4:
            continue
        # A spare appears near throw 19's landing while its ball is hidden.
        # It can take the place of throw 21 after that ball misses the hand.
        if d.t == 10.18 and ball == 2:
            d = d.model_copy(update={"x": .362})
        rows.append(d)
    result = analyze_detections(rows, AnalyzeConfig(recover_noisy_flights=True))
    assert all(abs(c.t - sim.catch_times[21]) > .14 for c in reported_catches(result))
