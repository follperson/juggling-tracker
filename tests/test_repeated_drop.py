"""One detected fall stays in the rolling window as the hand estimate moves."""

from collections import defaultdict
from math import pi, sin

import pytest

from juggletrack.pipeline.realtime import RealtimeAnalyzer, RealtimeConfig
from juggletrack.types import Arc, Detection, DropEvent

FPS = 30


def _detections():
    frames = defaultdict(list)
    # Three early throws, with the third continuing below the hands.
    # Five later catches at a lower hand height shift the rolling estimate.
    early = [(0.15 + 0.56 * i, 0.44, end_y) for i, end_y in enumerate((0.44, 0.44, 0.89))]
    late = [(5.50 + 0.55 * i, 0.74, 0.74) for i in range(5)]
    for i, (launch, start_y, end_y) in enumerate(early + late):
        for frame in range(round(launch * FPS), round((launch + 3) * FPS)):
            t = frame / FPS
            dt = t - launch
            if dt < 0:
                continue
            y = start_y + 0.60 * dt * (dt - 0.96)
            if dt > 0.48 and y > end_y + 1e-8:
                break
            direction = 1 if i % 2 == 0 else -1
            x = 0.50 + direction * (dt - 0.48) * 0.28
            frames[frame].append(Detection(frame_idx=frame, t=t, x=x, y=y))
    return frames


def test_lowering_the_hands_after_restart_does_not_count_the_same_fall_again():
    analyzer = RealtimeAnalyzer()
    frames = _detections()
    first = None
    for frame in range(315):
        state = analyzer.feed(frames[frame], frame / FPS)
        if state.drops_total and first is None:
            first = frame
    assert first == 143
    assert analyzer.finalize().drops_total == 1
    assert analyzer.confirmed_drop_times == pytest.approx((2.216645,), abs=1e-5)
    assert sum(record.drops for record in analyzer.run_records) == 1


def test_drop_identity_belongs_to_the_fit_and_only_after_confirmation():
    analyzer = RealtimeAnalyzer()
    arc = Arc(id=1, t_start=0.0, t_end=1.4, ay=0.6, by=-0.6, cy=0.5,
              bx=0.2, cx=0.3, n_points=40, rmse=0.001)

    def fall(t, arc_id):
        return DropEvent(t=t, x=0.5, arc_id=arc_id)

    analyzer._confirm_drops([fall(1.0, 1)], [arc], horizon=0.8)
    assert not analyzer.confirmed_drop_times
    analyzer._confirm_drops([fall(1.0, 1)], [arc], horizon=1.0)
    # The same fit has a different ID and a later crossing. Another
    # ball now uses the old ID. Both have the same estimated miss time.
    again = arc.model_copy(update={"id": 2})
    other = arc.model_copy(update={"cx": 0.6})
    analyzer._confirm_drops([fall(1.3, 2), fall(1.3, 1)], [again, other], horizon=2.0)
    assert analyzer.confirmed_drop_times == (1.0, 1.3)
    assert analyzer._unsaved_drops == [1.0, 1.3]


def test_same_cycle_and_unlinked_drops_keep_the_existing_time_rule():
    analyzer = RealtimeAnalyzer()
    falls = [DropEvent(t=t, x=0.5, arc_id=None) for t in (0.5, 0.55)]
    analyzer._confirm_drops(falls, [], horizon=1.0)
    analyzer._confirm_drops(falls, [], horizon=1.0)
    assert analyzer.confirmed_drop_times == (0.5, 0.55)


@pytest.mark.parametrize(("second_x", "times"), [(0.7, (1.0, 1.05)), (0.35, (1.0,))])
def test_a_second_ball_dropped_elsewhere_counts_in_a_later_cycle(second_x, times):
    """Both hands lose a ball, and only the first miss has passed the horizon at first."""
    analyzer = RealtimeAnalyzer()
    falls = [DropEvent(t=1.0, x=0.3, arc_id=None), DropEvent(t=1.05, x=second_x, arc_id=None)]
    for horizon in (1.02, 1.12, 1.22):
        analyzer._confirm_drops(falls, [], horizon=horizon)
    assert analyzer.confirmed_drop_times == times
    assert tuple(analyzer._unsaved_drops) == times


@pytest.mark.parametrize("moved_to", [1.14, 1.2])
def test_a_refit_that_moves_the_miss_along_a_fast_flight_is_the_same_drop(moved_to):
    """The second time is past the tolerance for one event."""
    analyzer = RealtimeAnalyzer()
    arc = Arc(id=1, t_start=0.0, t_end=1.4, ay=0.6, by=-0.6, cy=0.5,
              bx=0.9, cx=-0.5, n_points=40, rmse=0.001)
    refit = arc.model_copy(update={"cy": 0.501})
    for fit, t in ((arc, 1.0), (refit, moved_to)):
        analyzer._confirm_drops([DropEvent(t=t, x=fit.x_at(t), arc_id=1)], [fit], horizon=2.0)
    assert analyzer.confirmed_drop_times == (1.0,)


def _after_miss(ending, mirror, fps=FPS):
    """A cascade stops. A second ball was already aloft when the first fell."""
    frames = defaultdict(list)

    def add(frame, x, y):
        frames[frame].append(Detection(frame_idx=frame, t=frame / fps, x=1 - x if mirror else x, y=y))

    def flight(start, duration, left, right, launch, landing):
        first, last = round(start * fps), round((start + duration) * fps)
        for frame in range(first, last + 1):
            p = (frame - first) / (last - first)
            y = launch + (landing - launch) * p + 1.3 * duration**2 * p * (p - 1)
            add(frame, left + (right - left) * p, y)

    for i in range(5):
        x = 0.37 if i % 2 == 0 else 0.63
        flight(0.2 + 0.3 * i, 0.7, x, 1 - x, 0.32, 0.32)
    flight(1.7, 1.15, 0.59, 0.19, 0.32, 0.96)
    flight(2.0, 0.63, 0.41, 0.67, 0.33, 0.38)
    flight(2.3, 0.7, 0.53, 0.37, 0.39, 0.50)

    # The low hand swings out, levels off, then returns toward the body.
    for j in range(1, round(2 * fps / 3) + 1):
        t = j / fps
        p = min(1, t / 0.32)
        x = 0.37 - 0.18 * sin(pi * p / 2) + 0.1 * max(0, t / 0.32 - 1)**1.25
        y = 0.50 + 0.13 * (1 - (1 - p)**2)
        if ending == "miss":
            x, y = 0.37 - 0.23 * t, 0.50 + 1.07 * t + 1.3 * t**2
        if ending == "cross" and j == 5:
            add(3 * fps + j, x + 0.06, y)
        if ending == "gap" and j == 2:
            continue
        if ending == "hidden slip" and 0.535 < t < 0.61:
            continue
        if ending in ("slip", "hidden slip") and t > 0.48:
            y += 2 * (t - 0.48)**2
        if y < 1:
            add(3 * fps + j, x, y)
    return frames


@pytest.mark.parametrize("mirror", [False, True])
def test_paired_held_ball_does_not_add_a_loss_or_change_catches(mirror):
    frames = _after_miss("hold", mirror)
    reports = []
    for mode in ("flight", "paired"):
        analyzer = RealtimeAnalyzer(RealtimeConfig(catch_matching=mode))
        issued = []
        analyzer.on_catch_confirmed = lambda e, a, _: issued.append((e.t, a.t_start, a.t_end))
        for frame in range(6 * FPS):
            analyzer.feed(frames[frame], frame / FPS)
        analyzer.finalize()
        reports.append((analyzer.confirmed_drop_times, issued))
    (before, catches), (after, retained) = reports
    assert len(before) == 2
    assert after == before[:1]
    assert retained == catches and len(catches) == 6


@pytest.mark.parametrize("ending", ["miss", "slip", "hidden slip", "cross", "gap"])
@pytest.mark.parametrize("fps", [25, 30, 60])
def test_paired_keeps_a_second_loss_or_an_ambiguous_turn(ending, fps):
    analyzer = RealtimeAnalyzer(RealtimeConfig(catch_matching="paired"))
    frames = _after_miss(ending, False, fps)
    for frame in range(6 * fps):
        analyzer.feed(frames[frame], frame / fps)
    assert analyzer.finalize().drops_total == 2


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("fps", [25, 30, 60])
def test_stop_while_holding_the_other_ball(mirror, fps):
    """A visible grip at shutdown can explain the second apparent fall."""
    frames = _after_miss("hold", mirror, fps)
    stop = round(11 * fps / 3)
    reports = []
    for mode, last in (("flight", stop), ("paired", stop), ("paired", 6 * fps)):
        analyzer = RealtimeAnalyzer(RealtimeConfig(catch_matching=mode))
        catches = []
        analyzer.on_catch_confirmed = lambda e, a, _: catches.append((frame, e.t, a.model_dump()))
        for frame in range(last + 1):
            analyzer.feed(frames[frame], frame / fps)
        if last == stop:
            assert not analyzer.confirmed_drop_times
        count = analyzer.finalize().drops_total
        assert count == analyzer.finalize().drops_total == sum(r.drops for r in analyzer.run_records)
        reports.append((analyzer.confirmed_drop_times, catches))
    (both, before), (early, after), (late, _) = reports
    assert len(both) == 2 and early == both[:1]
    # At 25 fps the approach needs extra evidence. The clip has no
    # detections after the short stop, so the later save is uncertain.
    assert late == pytest.approx(both if fps == 25 else early, abs=1 / fps)
    assert before == after and len(after) == 6


@pytest.mark.parametrize(("ending", "last"), [
    ("slip", 105), ("slip", 107), ("hidden slip", 108),
    ("miss", 110), ("cross", 110), ("gap", 110), ("hold", 111),
])
def test_stopping_during_a_second_fall_or_uncertain_save(ending, last):
    """Even slight downward movement or losing sight at shutdown can mask a slip."""
    analyzer = RealtimeAnalyzer(RealtimeConfig(catch_matching="paired"))
    frames = _after_miss(ending, False)
    for frame in range(last + 1):
        analyzer.feed(frames[frame], frame / FPS)
    assert not analyzer.confirmed_drop_times
    assert analyzer.finalize().drops_total == 2
    assert sum(r.drops for r in analyzer.run_records) == 2


def test_stop_with_only_one_shared_frame_during_the_lower_fall():
    frames = _after_miss("hold", False)
    analyzer = RealtimeAnalyzer(RealtimeConfig(catch_matching="paired"))
    for frame in range(111):
        points = frames[frame]
        if 83 <= frame <= 85:
            # Lose sight of the higher ball as the other falls past the hand.
            points = [d for d in points if d.y > 0.7]
        analyzer.feed(points, frame / FPS)
    assert analyzer.finalize().drops_total == 2


@pytest.mark.parametrize("change", ["jump", "rebound", "sinking", "split", "gap", "slip", "hold"])
def test_following_a_quick_descent_requires_a_continuous_hold(change):
    fps = 25
    frames = _after_miss("hold", False, fps)
    if change == "jump":
        # A lone box to the left does not continue either adjacent step.
        frames[75][0].x -= 0.03
    if change == "rebound":
        frames[81][0].y = 0.624
        frames[82][0].y = 0.622
    if change == "split":
        # Another ball starts close to the turn and falls away so fast it
        # is already outside the usual ambiguity radius one frame later.
        for frame in range(83, 89):
            t = (frame - 83) / fps
            frames[frame].append(Detection(
                frame_idx=frame, t=frame / fps, x=0.19 - 0.7 * t, y=0.65 + 1.3 * t + 1.3 * t**2,
            ))
    if change == "sinking":
        # The ball settles a second time after dipping below its first hold.
        for frame in range(87, 93):
            frames[frame][0].y += 0.008
    for frame in range(93, 6 * fps):
        if change == "gap" and frame == 99:
            continue
        y = frames[92][0].y
        if change == "slip" and frame > 101:
            y += 2 * ((frame - 101) / fps)**2
        if y < 1:
            frames[frame].append(Detection(frame_idx=frame, t=frame / fps, x=frames[92][0].x, y=y))

    analyzer = RealtimeAnalyzer(RealtimeConfig(catch_matching="paired"))
    for frame in range(6 * fps):
        # File playback and saved boxes can disagree by a few floating-point steps.
        analyzer.feed(frames[frame], frame * (1 / fps) + 1e-12)
    assert analyzer.finalize().drops_total == (1 if change == "hold" else 2)


def test_a_shallow_bounce_within_the_height_of_a_hold_keeps_the_second_loss():
    fps = 25
    frames = _after_miss("hold", False, fps)
    # The ball hits a raised surface twice. Its entire bounce stays
    # within the height tolerance of a held ball.
    for frame in range(83, 90):
        t = (frame - 83) / fps
        dt, speed = (t, 0.32) if t <= 0.16 else (t - 0.16, 0.288)
        frames[frame][0].x = 0.19 + 0.35 * t
        frames[frame][0].y = 0.63 + 2 * dt**2 - speed * dt
    analyzer = RealtimeAnalyzer(RealtimeConfig(catch_matching="paired"))
    for frame in range(90):
        analyzer.feed(frames[frame], frame / fps)
    assert analyzer.finalize().drops_total == 2


@pytest.mark.parametrize(("jitter", "drops"), [(0.0, 2), (0.001, 1)])
def test_vertical_scatter_is_measured_before_the_hand_intervenes(jitter, drops):
    fps = 25
    frames = _after_miss("hold", False, fps)
    # Same tiny shifts at the hand in both cases. Give credit for a
    # steady grip only if the free flight also had this much scatter.
    for frame in range(57, 73):
        frames[frame][-1].y += (-1)**frame * jitter
    for frame in (85, 87, 89):
        frames[frame][0].y += 0.0005
    analyzer = RealtimeAnalyzer(RealtimeConfig(catch_matching="paired"))
    for frame in range(93):
        analyzer.feed(frames[frame], frame / fps)
    assert analyzer.finalize().drops_total == drops


@pytest.mark.parametrize("change", [
    "hold", "lift", "new low", "descent", "noisy flight", "no scatter", "slowdown",
])
@pytest.mark.parametrize("mirror", [False, True])
def test_last_center_can_move_within_a_settled_hold(change, mirror):
    fps = 25
    frames = _after_miss("hold", mirror, fps)
    # Alternate high and low estimates on the incoming flight. The
    # hand then stays level apart from a few small center shifts.
    error = {"noisy flight": 0.002, "slowdown": 0.002, "no scatter": 0.0}.get(change, 0.0005)
    for frame in range(58, 73):
        frames[frame][-1].y += (-1)**frame * error
    if change != "lift":
        frames[87][0].y -= 0.00025
    frames[91][0].y -= 0.00025
    if change == "new low":
        # A release after a shallow dip still fits in the earlier range.
        frames[86][0].y += 0.0005
        frames[92][0].y += 0.00025
    if change == "descent":
        frames[90][0].y -= 0.0005

    analyzer = RealtimeAnalyzer(RealtimeConfig(catch_matching="paired"))
    for frame in range(93):
        now = frame / fps
        if change == "slowdown" and frame > 90:
            now += (frame - 90) * 0.07
            for detection in frames[frame]:
                detection.t = now
        analyzer.feed(frames[frame], now)
    assert not analyzer.confirmed_drop_times
    state = analyzer.finalize()
    assert state.catches_total == 6
    assert state.drops_total == (1 if change == "hold" else 2)


@pytest.mark.parametrize("fps,mirror", [(24, True), (30, False), (60, True)])
@pytest.mark.parametrize("finish", ["lift", "release", "rebound", "gap", "neighbor", "late gap"])
def test_stop_during_a_lift_after_a_low_save(fps, mirror, finish):
    frames = _after_miss("hold", mirror, fps)
    stop = round(11 * fps / 3)
    # The low hand rests, then lifts the retained ball back up to reset.
    for i in range(3 * fps + 1, stop + 1):
        dt = max(0.0, i / fps - 3.48)
        frames[i][0].y -= 1.5 * dt**2
    if finish == "release":
        frames[stop][0].y = frames[stop - 1][0].y + 1.3 / fps**2
    if finish == "rebound":
        for i in range(3 * fps + 1, stop + 1):
            dt = max(0.0, i / fps - 3.48)
            if dt:
                frames[i][0].y = 0.63 - 0.55 * dt + 1.3 * dt**2
    if finish == "gap":
        frames[stop - 2].clear()
    if finish == "late gap":
        frames[stop].clear()
    if finish == "neighbor":
        ball = frames[stop - 2][0]
        frames[stop - 2].append(ball.model_copy(update={"x": ball.x + 0.025}))

    reports = []
    for mode in ("flight", "paired"):
        analyzer = RealtimeAnalyzer(RealtimeConfig(catch_matching=mode))
        catches = []
        analyzer.on_catch_confirmed = lambda e, a, _: catches.append((frame, e.t, a.model_dump()))
        for frame in range(stop + 1):
            analyzer.feed(frames[frame], frame / fps)
        assert not analyzer.confirmed_drop_times
        state = analyzer.finalize()
        assert state.drops_total == sum(r.drops for r in analyzer.run_records)
        reports.append((analyzer.confirmed_drop_times, catches))
    (ordinary, catches), (paired, retained) = reports
    assert len(ordinary) == 2
    assert paired == (ordinary[:1] if finish == "lift" else ordinary)
    assert retained == catches and len(catches) == 6
