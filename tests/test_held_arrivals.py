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


@pytest.mark.parametrize(("noise", "count"), [(0, 58), (.001, 59)])
def test_interrupted_cascade_keeps_witnessed_catches_without_counting_the_airborne_ball(noise, count):
    sim = simulate_cascade(60, fps=50, include_held=True, noise=noise, seed=7239)
    rows = [d for d in sim.detections if d.frame_idx % 5 == 4 and d.t <= 27.81]
    before = analyze_detections(rows)
    result = analyze_detections(rows, AnalyzeConfig(recover_noisy_flights=True))
    assert not result.drops
    assert len(result.runs) == 1
    run = result.runs[0]
    assert run.end_reason == "video_end"
    assert run.catches == count
    old = reported_catches(before)
    events = reported_catches(result)
    assert len(old) == (33 if noise else 0)
    assert len(events) == count
    assert result.meta["noisy_flights_recovered"] == count - len(old)
    arcs = {a.id: a for a in result.arcs}
    assert len(arcs) == count + 1
    assert set(run.arc_ids) == set(arcs)
    for event in old:
        assert event in events
        assert arcs[event.arc_id] in before.arcs
    for i, event in enumerate(events):
        assert event.t == pytest.approx(sim.catch_times[i], abs=.14)
        apex = sim.throw_times[i] + sim.params.flight_s / 2
        assert arcs[event.arc_id].apex_t() == pytest.approx(apex, abs=.10)
    # The last flight continues beyond the cut. The preceding ball is
    # seen in the hand just once, so only keep it if already counted.
    pending, = set(arcs) - {c.arc_id for c in events}
    assert arcs[pending].t_end == rows[-1].t
    assert arcs[pending].apex_t() > sim.catch_times[-3]
    assert all(c in old for c in events if abs(c.t - sim.catch_times[-2]) < .14)


@pytest.mark.parametrize("case", [
    "missing", "fall", "spare", "wider", "slip", "smaller", "mixed", "replacement", "early", "rising", "disjoint",
])
def test_interrupted_cascade_does_not_credit_an_unwitnessed_landing(case):
    sim = simulate_cascade(60, fps=50, include_held=True, drop_at_throw=57 if case == "fall" else None)
    rows = []
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if d.frame_idx % 5 != 4 or d.t > 27.81:
            continue
        if case == "missing" and d.t == 27.78 and ball == 1:
            continue
        if case in {"wider", "slip"}:
            # A larger spare can take over immediately or one frame
            # after the original ball touches the hand and slips away.
            change = sim.catch_times[0] if case == "wider" else 1.68
            wide = ball == 1 and d.t > change
            d = d.model_copy(update={"w": .043 if wide else .025, "h": .025})
        if case == "disjoint":
            # The spare is consistently larger than every incoming box,
            # despite ordinary variation in the incoming ball.
            side = .030
            if ball == 1:
                side = .035 if d.frame_idx // 5 % 2 else .025
                if d.t > sim.catch_times[0]:
                    side = .042
            d = d.model_copy(update={"w": side, "h": side})
        if case == "rising":
            # A switch before the apex must not set its own tolerance.
            side = .043 if ball == 1 and d.t >= .98 else .030
            d = d.model_copy(update={"w": side, "h": side})
        if case == "early":
            # The last descent sample already belongs to a larger spare.
            side = .043 if ball == 1 and d.t >= 1.58 else .030
            d = d.model_copy(update={"w": side, "h": side})
        if case == "replacement":
            # The spare varies in size during its later flights. Those
            # boxes cannot establish how much the original ball varied.
            side = .030
            if ball == 1 and d.t > sim.catch_times[0]:
                side = .039
                if d.y < .595:
                    side += .005 if d.frame_idx // 5 % 2 else -.005
            d = d.model_copy(update={"w": side, "h": side})
        if case == "mixed":
            # The other two props change shape as they rotate. Their
            # variation cannot justify a size jump in the first ball.
            side = .038 if d.frame_idx // 5 % 2 else .026
            if ball == 1:
                side = .030 if d.t <= sim.catch_times[0] else .039
            d = d.model_copy(update={"w": side, "h": side})
        if case == "smaller":
            w, h = .025, .025
            if ball == 1 and d.t <= sim.catch_times[0]:
                w, h = (.025, .043) if d.frame_idx // 5 % 2 else (.043, .025)
            d = d.model_copy(update={"w": w, "h": h})
        if case == "spare":
            # A different prop takes the place of the descending ball.
            wide = ball == 1 and d.t > sim.catch_times[57]
            d = d.model_copy(update={"w": .06 if wide else .03, "h": .015 if wide else .03})
        rows.append(d)
    cfg = AnalyzeConfig(recover_noisy_flights=True)
    result = analyze_detections(rows, cfg)
    assert "noisy_flights_recovered" not in result.meta
    target = 27.25 if case in {"missing", "fall", "spare"} else 1.60
    assert all(abs(c.t - target) > .14 for c in reported_catches(result))
    if case == "fall":
        assert len(result.drops) == 1


def test_interrupted_cascade_allows_recurring_box_sizes():
    sim = simulate_cascade(60, fps=50, include_held=True)
    rows = [
        d.model_copy(update={"w": (16 + d.frame_idx % 3) / 640, "h": 17 / 480})
        for d in sim.detections if d.frame_idx % 5 == 4 and d.t <= 27.81
    ]
    result = analyze_detections(rows, AnalyzeConfig(recover_noisy_flights=True))
    assert [c.t for c in reported_catches(result)] == pytest.approx(sim.catch_times[:58], abs=.14)


@pytest.mark.parametrize("noise", [0, .001])
def test_cut_during_two_flights_keeps_the_streak_without_extrapolating_a_catch(noise):
    sim = simulate_cascade(60, fps=50, include_held=True, noise=noise, seed=7239)
    rows = [d for d in sim.detections if d.frame_idx % 5 == 4 and d.t <= 27.68]
    before = analyze_detections(rows)
    result = analyze_detections(rows, AnalyzeConfig(recover_noisy_flights=True))
    run, = result.runs
    assert run.end_reason == "video_end"
    assert run.catches == 58
    assert not result.drops
    # The next ball would reach the hand only 20 ms after the cut.
    assert sim.catch_times[57] < rows[-1].t < sim.catch_times[58]
    events = reported_catches(result)
    assert [e.t for e in events] == pytest.approx(sim.catch_times[:58], abs=.14)
    assert all(e.t < rows[-1].t for e in events)
    arcs = {a.id: a for a in result.arcs}
    for event, launch in zip(events, sim.throw_times[:58], strict=True):
        assert arcs[event.arc_id].apex_t() == pytest.approx(launch + sim.params.flight_s / 2, abs=.10)
    for event in reported_catches(before):
        assert event in events
        assert arcs[event.arc_id] in before.arcs
    pending, = set(run.arc_ids) - {event.arc_id for event in events}
    assert arcs[pending] == max(before.arcs, key=lambda a: a.t_start)
    assert arcs[pending].t_end == rows[-1].t


@pytest.mark.parametrize("case", ["descending", "launch", "gap", "spare", "fall"])
@pytest.mark.parametrize("cut", [27.58, 27.68])
def test_two_unfinished_flights_need_continuous_evidence(case, cut):
    sim = simulate_cascade(60, fps=50, include_held=True, drop_at_throw=57 if case == "fall" else None)
    rows = []
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if d.frame_idx % 5 != 4 or d.t > cut:
            continue
        if case == "gap" and ball == 3 and d.t == 27.48:
            continue
        # Change one silhouette in the final frame or replace the ball
        # that reached the hand just before the video ended.
        changed = ((case == "descending" and ball == 2 and d.t == cut)
                   or (case == "launch" and ball == 3 and d.t == cut)
                   or (case == "spare" and ball == 1 and d.t > sim.catch_times[57]))
        rows.append(d.model_copy(update={"w": .05 if changed else .03, "h": .03}))
    result = analyze_detections(rows, AnalyzeConfig(recover_noisy_flights=True))
    assert "noisy_flights_recovered" not in result.meta
    assert all(abs(c.t - sim.catch_times[57]) > .14 for c in reported_catches(result))
    if case == "fall":
        assert len(result.drops) == 1


@pytest.mark.parametrize("noise", [0, .001])
def test_last_launch_cut_before_apex_still_explains_the_end_of_the_streak(noise):
    sim = simulate_cascade(60, fps=50, include_held=True, noise=noise, seed=7239)
    rows = [d for d in sim.detections if d.frame_idx % 5 == 4 and d.t <= 27.58]
    before = analyze_detections(rows)
    assert before.runs[0].end_reason == "stop"
    assert max(a.t_start for a in before.arcs) < sim.throw_times[-2]
    result = analyze_detections(rows, AnalyzeConfig(recover_noisy_flights=True))
    run, = result.runs
    assert run.end_reason == "video_end"
    assert run.catches == 58
    assert not result.drops
    events = reported_catches(result)
    assert [e.t for e in events] == pytest.approx(sim.catch_times[:58], abs=.14)
    arcs = {a.id: a for a in result.arcs}
    for event in reported_catches(before):
        assert event in events
        assert arcs[event.arc_id] in before.arcs
    # Only the rising trajectory remains pending. Neither airborne
    # ball can establish an arrival by extrapolating beyond this cut.
    pending, = set(run.arc_ids) - {e.arc_id for e in events}
    launch = arcs[pending]
    assert launch.n_points == 6
    assert sim.throw_times[-1] <= launch.t_start < launch.t_end == rows[-1].t
    assert launch.apex_t() > launch.t_end
    assert events[-1].t < rows[-1].t < sim.catch_times[-2]


@pytest.mark.parametrize("speed", [-.001, -.9])
def test_last_rise_must_travel_between_the_same_hands(speed):
    sim = simulate_cascade(60, fps=50, include_held=True)
    rows = []
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if d.frame_idx % 5 != 4 or d.t > 27.58:
            continue
        if ball == 3 and d.t >= sim.throw_times[-1]:
            x = sim.params.hand_x(1) + speed * (d.t - sim.throw_times[-1])
            d = d.model_copy(update={"x": x})
        rows.append(d)
    assert analyze_detections(rows, AnalyzeConfig(recover_noisy_flights=True)) == analyze_detections(rows)


@pytest.mark.parametrize("target", [20, 56])
@pytest.mark.parametrize("case", ["unknown", "early", "late"])
def test_size_change_across_a_hold_cannot_validate_a_late_launch(target, case):
    sim = simulate_cascade(60, fps=50, include_held=True)
    rows = []
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if d.frame_idx % 5 != 4 or d.t > 27.58:
            continue
        size = .023
        if ball == target % 3 + 1:
            if d.t >= sim.catch_times[target]:
                size = 0. if case == "unknown" and d.t < sim.throw_times[target + 3] else .035
            elif ((case == "early" and .3 <= d.t - sim.throw_times[target] < .4)
                  or (case == "late" and .1 < sim.catch_times[target] - d.t <= .2)):
                # An outlier can make the two size ranges overlap
                # even when checking only the last few boxes.
                size = .035
        rows.append(d.model_copy(update={"w": size, "h": size}))
    result = analyze_detections(rows, AnalyzeConfig(recover_noisy_flights=True))
    assert not any(abs(c.t - sim.catch_times[target]) < .14 for c in reported_catches(result))
