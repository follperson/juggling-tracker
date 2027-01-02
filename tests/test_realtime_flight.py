"""Live mode counts each flight once, however often the window fits it again."""
import pytest

from juggletrack.analyze import AnalyzeConfig
from juggletrack.arcs.fit import fit_arc, points_array
from juggletrack.pipeline import realtime
from juggletrack.types import Detection, SessionResult


def _fit(start, end, x, speed, top, y=.4, arc_id=0):
    """A fit to one ball from frame `start` to `end` at 25 fps, with its apex at (x, y) at `top` seconds."""
    ts = [frame / 25 for frame in range(start, end + 1)]
    return fit_arc(points_array([Detection(frame_idx=0, t=t, x=x + speed * (t - top),
                                           y=y + .5 * (t - top)**2) for t in ts]), arc_id=arc_id)


def _replay(monkeypatch, matcher, first, second, hand_lines=(.53, .53), change_s=4.12, end_s=4.2):
    """Run live mode while the window holds the fits in `first`, then those in `second` from change_s on.

    Returns the final state and the pending catches shown after each frame from change_s on.
    """
    def analyze(dets, config, *, whole_recording, join_short_falls=False):
        assert join_short_falls == (matcher in ("persistent", "paired"))
        fits = () if now < 3.84 else second if now >= change_s else first
        arcs = [_fit(*fit, arc_id=i) for i, fit in enumerate(fits)]
        return SessionResult(arcs=arcs, hand_line_y=hand_lines[now >= change_s], meta={"t_last": now})

    monkeypatch.setattr(realtime, "analyze_detections", analyze)
    analyzer = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(
        cadence_frames=1, hand_line_ema_alpha=1., catch_matching=matcher, analyze=AnalyzeConfig(min_arcs=1)))
    analyzer.preview_catches = True
    reports, pending = [], []

    def spoil(event, arc, hand):
        reports.append(event.t)
        if matcher == "flight":  # a callback's edits must not reach the count
            event.t, arc.cy = 99., 9.

    analyzer.on_catch_confirmed = spoil
    for frame in range(round(end_s * 25) + 1):
        now = frame / 25
        analyzer.feed([], now)
        if now >= change_s:
            pending.append(analyzer.pending_catch_times)
    final = analyzer.finalize()
    assert len(reports) == final.catches_total
    return final, pending


def _count(monkeypatch, matcher, first, second, *args, **kwargs):
    final, _ = _replay(monkeypatch, matcher, [first], [second], *args, **kwargs)
    return final.catches_total, final.throws_total


@pytest.mark.parametrize("matcher, expected", [("time", (2, 2)), ("flight", (1, 1))])
def test_a_flight_fitted_again_counts_once(monkeypatch, matcher, expected):
    # The hand line moves from .45 to .53 between the fits, which moves the
    # throw and the catch by more than the time tolerance.
    fits = (42, 58, .5, .1, 2.), (45, 61, .5, .1, 2.)
    assert _count(monkeypatch, matcher, *fits, hand_lines=(.45, .53)) == expected


def test_a_confirmed_flight_is_not_pending_when_its_landing_moves_later(monkeypatch):
    # The landing confirms at 2.32 s, then moves to 2.51 s, which is too recent to confirm.
    fits = (42, 58, .5, .1, 2.), (45, 61, .5, .1, 2.)
    final, pending = _replay(monkeypatch, "flight", *([fit] for fit in fits), (.45, .53), change_s=3.88)
    assert final.catches_total == 1
    assert not any(pending)


def test_a_wide_flight_counts_once_when_the_hand_line_moves(monkeypatch):
    # The landing moves .16 of the frame width with the hand line.
    fit = (41, 59, .5, .8, 2.)
    assert _count(monkeypatch, "flight", fit, fit, hand_lines=(.45, .53)) == (1, 1)


def test_landings_that_agree_in_time_and_place_count_once(monkeypatch):
    # The apexes are .1 s apart, too far for one flight.
    fits = (38, 62, .5, .1, 2.), (41, 65, .5, .1, 2.1)
    assert _count(monkeypatch, "flight", *fits) == (1, 1)


def test_a_flight_that_leaves_the_frame_counts_once_after_its_rise_leaves_the_window(monkeypatch):
    # The rise ends at 1.36 s and the fall starts at 2.48 s, so from 9.4 s the
    # eight-second window holds the fall alone.
    rise, fall = (27, 34, .5, .1, 2.), (62, 72, .5, .1, 2.)
    assert _count(monkeypatch, "flight", rise, fall, (.85, .85), change_s=5., end_s=9.8) == (1, 1)


@pytest.mark.parametrize("matcher, expected", [("time", (1, 1)), ("flight", (2, 2))])
def test_balls_landing_in_both_hands_at_once_both_count(monkeypatch, matcher, expected):
    fits = (38, 62, .35, .01, 2.), (39, 63, .65, .01, 2.04)
    assert _count(monkeypatch, matcher, *fits) == expected


@pytest.mark.parametrize("matcher", ["time", "flight", "paired"])
def test_two_balls_first_seen_together_both_count(monkeypatch, matcher):
    pair = [(38, 62, .5, .01, 2.), (38, 62, .52, .01, 2.01)]
    final, _ = _replay(monkeypatch, matcher, pair, pair)
    assert (final.catches_total, final.throws_total) == (2, 2)


NARROW = (33, 67, .5, .01, 2.), (37, 71, .5, .01, 2.16)  # the next ball in a narrow, high pattern


@pytest.mark.parametrize("first, second, hand_y", [
    pytest.param((38, 62, .5, .01, 2.), (38, 62, .62, .01, 2.), .53, id="columns-side-by-side"),
    pytest.param((38, 62, .5, .1, 2.), (43, 67, .5, .1, 2.2), .53, id="same-path-later"),
    pytest.param((38, 62, .5, .4, 2.), (40, 64, .5, -.4, 2.04), .53, id="crossing-at-one-apex"),
    pytest.param((25, 75, .5, .01, 2., .1), (29, 79, .56, .01, 2.156, .1), .95, id="slow-columns-a-moment-apart"),
    pytest.param(*NARROW, .72, id="next-ball-in-a-narrow-pattern"),
    pytest.param((27, 73, .5, .01, 2.), (35, 65, .5, .01, 2., .65), .85, id="high-and-low-throw-with-tops-in-line"),
])
def test_neighboring_flights_both_count(monkeypatch, first, second, hand_y):
    late = dict(change_s=5., end_s=5.2)
    assert _count(monkeypatch, "flight", first, second, (hand_y, hand_y), **late) == (2, 2)


def test_persistent_matching_keeps_its_own_limits(monkeypatch):
    # A quarter of a half flight between apexes, and .1 of the width between landings.
    catches, _ = _count(monkeypatch, "persistent", *NARROW, (.72, .72), change_s=4.6, end_s=4.8)
    assert catches == 1
    wide = (41, 59, .5, .8, 2.)
    catches, _ = _count(monkeypatch, "persistent", wide, wide, (.45, .53))
    assert catches == 2


@pytest.mark.parametrize("matching, case, expected", [
    ("flight", "carry", 3),
    ("carry", "carry", 2),
    ("carry", "missing-launch", 2),
    ("carry", "missing-landing", 2),
    ("carry", "free-fall", 3),
    ("carry", "noisy-fall", 3),
    ("carry", "separate-rise", 3),
    ("carry", "other-hand", 3),
    ("carry", "no-overlap", 3),
])
def test_hand_motion_after_a_catch(monkeypatch, matching, case, expected):
    # A low fit borrows one frame from the next launch. After an apex
    # gap it follows the hand of the ball that landed at 2.2 s.
    def analyze(dets, config, *, whole_recording):
        landed = _fit(15, 55, .2 if case == "other-hand" else .5, 0., 1.4, .33, 0)
        higher = _fit(46 if case == "no-overlap" else 43, 78, .5, 0., 2.4, .38, 1)
        rise = [1.8, 1.91, 1.94]
        if case == "separate-rise":
            rise.insert(0, 1.78)
        ballistic = case in ("free-fall", "noisy-fall")
        samples = [(t, .54 + (.65 if ballistic else .5) * (t - 2)**2) for t in rise]
        for i in range(6 if ballistic else 9):
            dt = i * .04
            y = .54 + .58 * dt - .48 * dt**2
            if ballistic:
                y = .54 + .65 * (.2 + dt)**2
            if case == "noisy-fall":
                # A small center bias can reverse the sign of fitted gravity.
                y += .66 * dt * (.2 - dt)
            samples.append((2.2 + dt, y))
        low = fit_arc(points_array([Detection(frame_idx=i, t=t, x=.5, y=y)
                                    for i, (t, y) in enumerate(samples)]), arc_id=2)
        arcs = [landed, higher, low]
        # Lose a supporting fit on the exact tick the bonus would freeze.
        if now == 4. and case.startswith("missing-"):
            arcs.remove(higher if case == "missing-launch" else landed)
            low.id = 1 if case == "missing-launch" else 0
        return SessionResult(arcs=arcs, hand_line_y=.65, meta={"t_last": now})

    monkeypatch.setattr(realtime, "analyze_detections", analyze)
    analyzer = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(
        cadence_frames=1, catch_matching=matching, analyze=AnalyzeConfig(min_arcs=1)))
    analyzer.preview_catches = True
    reports = []
    analyzer.on_catch_confirmed = lambda event, arc, hand: reports.append(arc.id)
    for now in (3.2, 3.3, 3.4):
        analyzer.feed([], now)
    assert len(analyzer.pending_catch_times) == expected
    for now in (3.8, 4., 4.8):
        analyzer.feed([], now)
    final = analyzer.finalize()
    assert (final.catches_total, final.throws_total) == (expected, expected)
    assert reports == ([0, 1] if expected == 2 else [0, 2, 1])


@pytest.mark.parametrize("case, expected", [
    ("split", [0]),
    ("crossing", [0]),
    ("two-positions", [0, 1]),
    ("parallel", [0, 1]),
    ("two-apexes", [0, 1]),
    ("converging", [0, 1]),
    ("different-path", [0, 1]),
    ("little-overlap", [0, 1]),
    ("other-mode", [0, 1]),
])
def test_split_descent(monkeypatch, case, expected):
    # One throw rises through the apex at 1.5 s. A second fit takes
    # most of its descent and predicts a slightly later hand crossing.
    def sample(frame, dx=0., dy=0.):
        t = frame / 25
        return Detection(frame_idx=frame, t=t, x=.45 + dx, y=.4 + (t - 1.5)**2 + dy)

    def analyze(dets, config, *, whole_recording, join_short_falls=False):
        early = list(range(25, 41)) + [44, 47]
        late = [41, 42, 43, 45, 46, 48, 49, 50]
        if case == "two-positions":
            late.append(44)
        if case == "two-apexes":
            early.remove(36)
            late.append(36)
        if case == "little-overlap":
            early.remove(44)
        first = fit_arc(points_array([sample(i) for i in early]), arc_id=0)
        tail = [sample(i, dx=.05 if i == 43 and case == "different-path" else .003, dy=-.004)
                for i in late]
        if case == "converging":
            tail = [sample(i, dx=.012 + .001 * (50 - i), dy=-.004) for i in late]
        second = fit_arc(points_array(tail), arc_id=1)
        return SessionResult(arcs=[first, second], hand_line_y=.65, meta={"t_last": now})

    monkeypatch.setattr(realtime, "analyze_detections", analyze)
    analyzer = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(
        cadence_frames=1, catch_matching="carry" if case == "other-mode" else "paired",
        analyze=AnalyzeConfig(min_arcs=1)))
    analyzer.preview_catches = True
    reports = []
    analyzer.on_catch_confirmed = lambda event, arc, hand: reports.append((arc.id, event.t))
    extra = {"crossing": [45], "parallel": [45, 46]}.get(case, [])
    now = 2.1
    analyzer.feed([sample(i, dx=.017) for i in extra], now)
    for now in (2.2, 2.3):
        analyzer.feed([], now)
    assert len(analyzer.pending_catch_times) == len(expected)
    for now in (3.6, 3.7):
        analyzer.feed([], now)
    final = analyzer.finalize()
    assert [i for i, _ in reports] == expected
    assert reports[0][1] == pytest.approx(2.)
    assert (final.catches_total, final.throws_total) == (len(expected), 2)


def test_paired_keeps_the_full_flight_when_a_noisy_descent_predicts_an_earlier_catch():
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=31138)
    frames = defaultdict(list)
    for d in sim.detections:
        frames[d.frame_idx].append(d)
    analyzer = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    analyzer.preview_catches = True
    target = sim.catch_times[19]
    reports = []

    def confirmed(event, arc, hand):
        if abs(event.t - target) < .14:
            reports.append((frame, arc))

    analyzer.on_catch_confirmed = confirmed
    for frame in range(360):
        analyzer.feed(frames[frame], frame / 30)
    # The descent alone predicts 10.141 s. The fit with the observed
    # apex predicts 10.162 s. Both reach the confirmation horizon together.
    assert len(reports) == 1
    issued, arc = reports[0]
    assert issued == 350
    assert arc.t_start < arc.apex_t() < arc.t_end


@pytest.mark.parametrize("case", [
    "regular", "cold", "second-ball", "same-frame", "parallel", "two-centers",
])
def test_early_fragment_needs_an_alternating_beat_and_one_path(case):
    from juggletrack.arcs.fit import record_members
    from juggletrack.types import CatchEvent

    def sample(i, dx=0., dy=0.):
        t = i / 25
        # The two parallel throws are individually precise. Elsewhere
        # the detector jitters enough to explain the gap between fits.
        noise = 0. if case == "parallel" else .005 * (-1)**i
        return Detection(frame_idx=i, t=t, x=.4 + dx + noise, y=.4 + (t - 6.5)**2 + dy)

    first = [sample(i) for i in [*range(150, 166), 169, 172]]
    last = [sample(i, .003, .004) for i in (166, 167, 168, 170, 171, 173, 174, 175)]
    if case == "same-frame":
        last.append(sample(169, .003, .004))
    if case == "two-centers":
        last.append(sample(171, .018, .004))
    token = record_members.set(True)
    try:
        whole = fit_arc(points_array(first), arc_id=7)
        tail = fit_arc(points_array(last), arc_id=8)
    finally:
        record_members.reset(token)

    def observation(arc, t, x):
        event = CatchEvent(t=t, x=x, arc_id=arc.id)
        return realtime._CatchObservation(event, arc, .65, 1, t)

    analyzer = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    if case != "cold":
        for t in range(1, 7):
            x = .4 if t % 2 else .6
            arc = whole.model_copy(update={"id": t, "t_start": t - 1., "t_end": float(t), "cx": x})
            analyzer._issued_flights["catch"].append(observation(arc, t, x))
    if case == "second-ball":
        analyzer._buffer.append(sample(171, .015))
    earlier = observation(tail, 6.996, .403)
    full = observation(whole, 7., .4)
    assert analyzer._split_descent(earlier, [earlier, full]) == (case == "regular")


@pytest.mark.parametrize("seed, index, issue_frame, estimate, observed", [
    (41208, 18, 338, 9.687644, True),
    (41216, 34, 554, 16.906272, False),
    (51709, 35, 566, 17.325255, False),
    (73916, 53, 809, 25.450981, False),
    (85701, 49, 755, 23.613967, False),
    (85703, 13, 269, 7.425859, False),
    (62814, 45, 701, 21.845200, False),
    (62822, 28, 473, 14.191578, False),
    (208007, 22, 392, 11.470824, False),
    (208016, 13, 269, 7.452720, False),
])
def test_paired_keeps_one_landing_in_a_noisy_cascade(seed, index, issue_frame, estimate, observed):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=seed)
    frames = defaultdict(list)
    for d in sim.detections:
        frames[d.frame_idx].append(d)
    target = sim.catch_times[index]
    analyzer = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    analyzer.preview_catches = True
    reports = []

    def confirmed(event, arc, hand):
        if abs(event.t - target) < .14:
            reports.append((frame, event.t, arc))

    analyzer.on_catch_confirmed = confirmed
    progress = []
    for frame in range(issue_frame + 22):
        state = analyzer.feed(frames[frame], frame / 30)
        progress.append(state.catches_total + len(analyzer.pending_catch_times))
        if frame == issue_frame - 3:
            assert sum(abs(t - target) < .14 for t in analyzer.pending_catch_times) == 1
    if seed in (208007, 208016):
        # These later crossings lack two centers in the short fit. Removing
        # a preview before the usual decision makes apparent progress fall.
        before_decision = progress[issue_frame - 15:issue_frame - 6]
        assert before_decision == sorted(before_decision)
    assert len(reports) == 1
    issued, t, arc = reports[0]
    assert issued == issue_frame
    assert t == pytest.approx(estimate)
    if observed:
        # Both estimates fall between frames 290 and 291. Keep the fit
        # with both samples at the hand.
        assert arc.t_start < t < arc.t_end
    else:
        # Keep the fit with the observed apex.
        assert arc.t_start < arc.apex_t() < arc.t_end < t


@pytest.mark.parametrize("seed, last, cutoff, single, restart, stop", [
    # Long fit overshoots the hand before the descent ends.
    (831070, 462, 495, 15.515945, 15.515017, 15.515254),
    # First release point sits below the landing. The rise crosses back
    # through the same spot, before the rethrow itself has landed.
    (831078, 463, 502, 15.530241, 15.529285, 15.530305),
])
@pytest.mark.parametrize("case", [
    "single", "restart", "stop", "default", "prior_ball", "fall", "missing_landing", "missing_return",
])
def test_paired_traces_one_descent_through_the_return(
    case, seed, last, cutoff, single, restart, stop,
):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=seed)
    target = sim.catch_times[31]
    frames = defaultdict(list)
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if case == "restart" and d.frame_idx < 317:
            continue
        if case == "missing_landing" and ball == 1 and d.frame_idx == 493:
            continue
        if case == "missing_return" and ball == 2 and d.frame_idx == 474:
            continue
        frames[d.frame_idx].append(d)
    if case == "prior_ball":
        # Another approach can start before either fit.
        start, end = 429 / 30, target + .035
        for i in range(429, 434):
            t = i / 30
            frames[i].append(Detection(
                frame_idx=i, t=t, x=.64 + (.404 - .64) * (t - start) / (end - start),
                y=.65 + (t - start) * (t - end),
            ))
    if case == "fall":
        # A ball reappears below the hand beyond the linking radius.
        for i in range(467, 470):
            frames[i].append(Detection(frame_idx=i, t=i / 30, x=.493, y=.663 + .034 * (i - 467)))

    mode = "flight" if case == "default" else "paired"
    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching=mode))
    tracker.preview_catches = True
    reports = []

    def record(event, arc, hand_line):
        if abs(event.t - target) < .14:
            reports.append((frame, event.t, arc.t_start, arc.t_end))

    tracker.on_catch_confirmed = record
    pending, progress, confirmed = [], [], []
    for frame in range(cutoff + 1 if case == "stop" else 518):
        state = tracker.feed(frames[frame], frame / 30)
        pending.append(sum(abs(t - target) < .14 for t in tracker.pending_catch_times))
        confirmed.append(state.catches_total)
        progress.append(state.catches_total + len(tracker.pending_catch_times))
    tracker.finalize()

    if case not in ("single", "restart", "stop"):
        assert len(reports) == 2
        return
    # Retain the same apex-spanning trajectory and its confirmation clock.
    issue = cutoff if case == "stop" else 512
    estimate = {"stop": stop, "restart": restart, "single": single}[case]
    assert len(reports) == 1
    assert reports[0] == pytest.approx((issue, estimate, 434 / 30, last / 30))
    # The next landing replaces the extra preview in the same update.
    assert pending[493] == 2
    assert pending[494:issue] == [1] * (issue - 494)
    assert confirmed == sorted(confirmed)
    assert progress[493:issue + 1] == sorted(progress[493:issue + 1])


@pytest.mark.parametrize("observed", [True, False])
def test_paired_stops_with_the_preceding_beat_still_pending(observed):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=831078)
    frames = defaultdict(list)
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        # Without the last point of the previous descent, only the
        # fitted path says that ball crossed hand height.
        if not observed and ball == 1 and d.frame_idx == 453:
            continue
        frames[d.frame_idx].append(d)

    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    reports = []

    def record(event, arc, hand_line):
        if abs(event.t - sim.catch_times[31]) < .14:
            reports.append((event.t, arc.t_start, arc.t_end))

    tracker.on_catch_confirmed = record
    for frame in range(499):
        tracker.feed(frames[frame], frame / 30)
    assert not reports
    tracker.finalize()
    if observed:
        assert len(reports) == 1
        assert reports[0] == pytest.approx((15.530619, 434 / 30, 463 / 30))
    else:
        assert len(reports) == 2


@pytest.mark.parametrize("seed, throw, issue, replace_hint, estimate", [
    # Both centers on the longer fit, then one center on each fit.
    (831038, 37, 593, 575, 18.218603),
    (831040, 24, 419, 404, 12.379044),
])
@pytest.mark.parametrize("case", ["single", "restart", "earlier", "default"])
def test_paired_follows_two_balls_through_one_shared_frame(
    seed, throw, issue, replace_hint, estimate, case,
):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=seed)
    frames = defaultdict(list)
    for d in sim.detections:
        if case == "restart" and d.frame_idx < (398 if seed == 831038 else 222):
            continue
        frames[d.frame_idx].append(d)
    if case == "restart":
        # A fresh hand height can put the opposite landing just below
        # the line. It still belongs to the other hand.
        estimate = 18.218602 if seed == 831038 else 12.378189
    if case == "earlier":
        # Evidence for another approach before either incoming fit starts.
        start = 515 if seed == 831038 else 339
        x = .64 if seed == 831038 else .36
        end = sim.catch_times[throw] + .035
        hand = .404 if seed == 831038 else .596
        launch = (start - 5) / 30
        for i in range(start - 5, start):
            t = i / 30
            frames[i].append(Detection(
                frame_idx=i, t=t, x=x + (hand - x) * (t - launch) / (end - launch),
                y=.65 + (t - launch) * (t - end),
            ))

    mode = "flight" if case == "default" else "paired"
    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching=mode))
    tracker.preview_catches = True
    reports = []
    target = sim.catch_times[throw]

    def record(event, arc, hand_line):
        if abs(event.t - target) < .14:
            reports.append((frame, event.t))

    tracker.on_catch_confirmed = record
    pending, progress = [], []
    for frame in range(issue + 10):
        state = tracker.feed(frames[frame], frame / 30)
        pending.append(sum(abs(t - target) < .14 for t in tracker.pending_catch_times))
        progress.append(state.catches_total + len(tracker.pending_catch_times))

    single = case in ("single", "restart")
    assert len(reports) == (1 if single else 2)
    assert reports[0] == pytest.approx((issue, estimate))
    if single:
        assert pending[replace_hint - 1] == 2
        assert pending[replace_hint:issue] == [1] * (issue - replace_hint)
        assert pending[issue] == 0
        # Credit for another visible landing replaces the extra hint.
        window = progress[replace_hint - 1:issue + 1]
        assert window == sorted(window)


@pytest.mark.parametrize("case", ["clear", "shift", "gap", "continuation", "default"])
def test_short_fit_borrows_a_center_from_an_opposing_throw(case):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=901411)
    shift = int(case == "shift")
    frames = defaultdict(list)
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        # At frame 295 the rising ball contributes one point to the
        # short fit. Without the next point its path is uncertain.
        if case == "gap" and ball == 3 and d.frame_idx == 296:
            continue
        i = d.frame_idx + shift
        frames[i].append(d.model_copy(update={"frame_idx": i, "t": i / 30}))
    if case == "continuation":
        frames[305].append(Detection(frame_idx=305, t=305 / 30, x=.404, y=.674))

    mode = "flight" if case == "default" else "paired"
    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching=mode))
    tracker.preview_catches = True
    target = sim.catch_times[19] + shift / 30
    reports = []

    def record(event, arc, hand_line):
        if abs(event.t - target) < .14:
            reports.append((frame, event.t, arc.t_start))

    tracker.on_catch_confirmed = record
    hints = []
    for frame in range(357):
        tracker.feed(frames[frame], frame / 30)
        hints.append(sum(abs(t - target) < .14 for t in tracker.pending_catch_times))

    if case in ("clear", "shift"):
        assert len(reports) == 1
        estimate = 10.155343 if shift else 10.121934
        assert reports[0] == pytest.approx((350, estimate, (272 + shift) / 30))
        # A one-frame shift changes which earlier beats are pending.
        # Neither alignment should show two hints until the decision.
        assert hints[311:350] == [1] * 39
    else:
        assert len(reports) == 2
        assert hints[347] == 2


@pytest.mark.parametrize("case", ["extended", "held", "fall"])
def test_paired_preserves_other_motion_near_a_shared_frame(case):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    seed, throw, issue = (831038, 37, 593) if case == "extended" else (831040, 24, 419)
    sim = simulate_cascade(n_throws=60, noise=.008, seed=seed)
    frames = defaultdict(list)
    for d in sim.detections:
        frames[d.frame_idx].append(d)
    if case == "extended":
        # An earlier launch gets absorbed into the long fit.
        frames[514].append(Detection(frame_idx=514, t=514 / 30, x=.6, y=.65))
    elif case == "held":
        for i in range(373, 375):
            frames[i].append(Detection(frame_idx=i, t=i / 30, x=.51, y=.627 - .001 * (i - 373)))
    else:
        for i in range(373, 376):
            frames[i].append(Detection(frame_idx=i, t=i / 30, x=.507, y=.663 + .034 * (i - 373)))

    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    reports = []
    tracker.on_catch_confirmed = lambda event, arc, hand_line: reports.append(event.t)
    for frame in range(issue + 10):
        tracker.feed(frames[frame], frame / 30)
    assert sum(abs(t - sim.catch_times[throw]) < .14 for t in reports) == 2


@pytest.mark.parametrize("case", ["clear", "nudge", "earlier", "extra", "fall", "hesitation"])
def test_paired_traces_a_second_fit_starting_just_before_the_peak(case):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=831022)
    frames = defaultdict(list)
    for d in sim.detections:
        if case == "nudge" and d.frame_idx == 593 and d.y < .4:
            # The same opposing center moves just inside the joint fit tolerance.
            d = d.model_copy(update={"y": d.y + .00003})
        if case == "hesitation" and d.frame_idx == 610 and d.x < .45:
            d = d.model_copy(update={"x": .407, "y": .655})
        frames[d.frame_idx].append(d)

    # Extra motion outside the two fits can reveal a second approach
    # before the peak or a fall below the hand before the next throw.
    if case in ("earlier", "extra", "fall"):
        if case == "fall":
            start, end, left, right, visible = 18.95, 20.05, .59, .41, range(607, 610)
        else:
            visible = range(565, 569) if case == "earlier" else range(570, 579)
            start, end, left, right = 18.99, 20.069, .65, .403
        for i in visible:
            t = i / 30
            x = left + (right - left) * (t - start) / (end - start)
            frames[i].append(Detection(frame_idx=i, t=t, x=x, y=.65 + (t - start) * (t - end)))

    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    tracker.preview_catches = True
    reports = []
    target = sim.catch_times[41]

    def record(event, arc, hand):
        if abs(event.t - target) < .14:
            reports.append((frame, event.t))

    tracker.on_catch_confirmed = record
    pending = []
    for frame in range(668):
        tracker.feed(frames[frame], frame / 30)
        pending.append(sum(abs(t - target) < .14 for t in tracker.pending_catch_times))

    count = 1 if case in ("clear", "nudge") else 2
    assert pending[605:635] == [2] * 30
    assert pending[635:647] == [count] * 12
    assert pending[647:] == [0] * 21
    assert [i for i, _ in reports] == [647] * count
    assert [t for _, t in reports] == pytest.approx([20.024438, 20.039944][:count])



@pytest.mark.parametrize("case", [
    "paired", "default", "second-incoming", "disrupted-rise-before", "disrupted-rise-after",
    "shifted-return", "missing-following-launch",
])
def test_paired_traces_both_centers_taken_by_the_short_fit(case):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=208007)
    frames = defaultdict(list)
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if case == "disrupted-rise-before" and ball == 3 and d.frame_idx == 128:
            d = d.model_copy(update={"y": d.y + .03})
        if case == "disrupted-rise-after" and ball == 3 and d.frame_idx == 135:
            d = d.model_copy(update={"x": d.x + .03})
        if case == "shifted-return" and ball == 2 and d.frame_idx in (150, 151):
            d = d.model_copy(update={"x": d.x + .021})
        if case == "missing-following-launch" and ball == 1 and d.frame_idx == 137:
            continue
        frames[d.frame_idx].append(d)
    if case == "second-incoming":
        # The long fit absorbs this additional visible approach.
        frames[130].append(Detection(frame_idx=130, t=130 / 30, x=.485, y=.376))

    mode = "flight" if case == "default" else "paired"
    analyzer = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching=mode))
    analyzer.preview_catches = True
    target = sim.catch_times[7]
    reports = []

    def confirmed(event, arc, hand):
        if abs(event.t - target) < .14:
            reports.append((frame, event.t, arc))

    expected = 1 if case == "paired" else 2
    analyzer.on_catch_confirmed = confirmed
    previews = []
    for frame in range(205):
        analyzer.feed(frames[frame], frame / 30)
        previews.append(sum(abs(t - target) < .14 for t in analyzer.pending_catch_times))
    assert previews[185] == expected
    if case == "paired":
        assert next(frame for frame, count in enumerate(previews) if count) == 143
        assert previews[143:188] == [1] * 45
    else:
        # A broken evidence chain cannot merge the two previews early.
        assert previews[167:188] == [2] * 21
    assert [issued for issued, _, _ in reports] == [188] * expected
    if case == "paired":
        _, estimate, arc = reports[0]
        assert estimate == pytest.approx(4.722638)
        assert arc.t_start < arc.apex_t() < arc.t_end < estimate


@pytest.mark.parametrize("case", ["early-center", "hidden-return", "shifted-return"])
def test_split_crossing_needs_one_approach_and_a_visible_return(case):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=208007)
    frames = defaultdict(list)
    if case == "early-center":
        # A second ball is briefly visible on the short fit's path
        # before the crossing. The two terminal fits do not change.
        frames[316].append(Detection(frame_idx=316, t=316 / 30, x=.39959, y=.58646))
    for d in sim.detections:
        if d.frame_idx in (353, 354) and d.x > .5:
            if case == "hidden-return":
                continue
            if case == "shifted-return":
                # Close to the extrapolation but too far from the
                # observed hand crossing to identify this as a rethrow.
                d = d.model_copy(update={"x": d.x - .022})
        frames[d.frame_idx].append(d)

    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    tracker.preview_catches = True
    reports = []
    target = sim.catch_times[22]

    def record(event, arc, hand):
        if abs(event.t - target) < .14:
            reports.append(frame)

    tracker.on_catch_confirmed = record
    for frame in range(414):
        tracker.feed(frames[frame], frame / 30)
        if frame == 389:
            assert sum(abs(t - target) < .14 for t in tracker.pending_catch_times) == 2
    assert reports == [392, 392]


@pytest.mark.parametrize("case", ["opposing-rise", "separate-incoming", "shifted-return"])
def test_split_inside_fragment_requires_both_paths_and_a_centered_return(case):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=208016)
    frames = defaultdict(list)
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if case == "opposing-rise" and d.frame_idx == 215 and ball == 3:
            continue
        if case == "shifted-return" and d.frame_idx in (231, 232) and ball == 2:
            d = d.model_copy(update={"x": d.x - .024})
        frames[d.frame_idx].append(d)
    if case == "separate-incoming":
        # A second incoming flight is visible on the short fit's early path.
        for i in range(195, 198):
            t = i / 30
            dt = t - 208.02 / 30
            frames[i].append(Detection(frame_idx=i, t=t, x=.5024 - .184 * dt,
                                       y=.358 + 1.112 * dt**2))

    analyzer = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    analyzer.preview_catches = True
    target = sim.catch_times[13]
    reports = []

    def record(event, arc, hand):
        if abs(event.t - target) < .14:
            reports.append((frame, event.t))

    analyzer.on_catch_confirmed = record
    for frame in range(291):
        analyzer.feed(frames[frame], frame / 30)
        if frame == 266:
            assert sum(abs(t - target) < .14 for t in analyzer.pending_catch_times) == 2
    assert [frame for frame, _ in reports] == [269, 269]
    assert [t for _, t in reports] == pytest.approx([7.433145, 7.452720])


@pytest.mark.parametrize("case", ["other-ball", "release", "earlier", "second-center"])
def test_paired_keeps_ambiguous_landings_when_balls_cross(case):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=73916)
    frames = defaultdict(list)
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        # Lose sight of the crossing ball or miss the start of the rethrow.
        if case == "other-ball" and ball == 1 and d.frame_idx == 756:
            continue
        if case == "release" and ball == 3 and 771 <= d.frame_idx <= 773:
            continue
        frames[d.frame_idx].append(d)
    if case in ("earlier", "second-center"):
        # A separate observation on the fragment's approach, either
        # before it first appeared or just after the paths crossed.
        i = 743 if case == "earlier" else 755
        dt = i / 30 - 24.970576
        offset = .017 if case == "earlier" else 0.
        frames[i].append(Detection(
            frame_idx=i, t=i / 30, x=.466061 - .118518 * dt + offset,
            y=.368734 + 1.240877 * dt**2 + offset, w=.016, h=.016, confidence=.45,
        ))

    analyzer = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    analyzer.preview_catches = True
    target = sim.catch_times[53]
    reports = []

    def confirmed(event, arc, hand):
        if abs(event.t - target) < .14:
            reports.append((frame, event.t))

    analyzer.on_catch_confirmed = confirmed
    for frame in range(831):
        analyzer.feed(frames[frame], frame / 30)
        if frame == 806:
            assert sum(abs(t - target) < .14 for t in analyzer.pending_catch_times) == 2
    assert [f for f, _ in reports] == [809, 809]
    assert reports[0][1] < reports[1][1]


@pytest.mark.parametrize("case", ["second-path", "missing-launch"])
def test_paired_keeps_both_estimates_when_the_return_is_ambiguous(case):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=51709)
    frames = defaultdict(list)
    for d in sim.detections:
        # Mask the start of the next throw from the same hand.
        if case == "missing-launch" and 528 <= d.frame_idx <= 531 and d.x < .45 and d.y > .53:
            continue
        frames[d.frame_idx].append(d)
    if case == "second-path":
        # A ball was separately visible earlier on the short fit's
        # trajectory, then disappeared before the paths converged.
        for i in range(490, 500):
            dt = i / 30 - 17.1
            frames[i].append(Detection(
                frame_idx=i, t=i / 30, x=.4354 - .095 * dt,
                y=.4357 + .5833 * dt + .8695 * dt**2, w=.016, h=.016, confidence=1,
            ))

    analyzer = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    analyzer.preview_catches = True
    target = sim.catch_times[35]
    reports = []

    def confirmed(event, arc, hand):
        if abs(event.t - target) < .14:
            reports.append((frame, event.t))

    analyzer.on_catch_confirmed = confirmed
    for frame in range(589):
        analyzer.feed(frames[frame], frame / 30)
        if frame == 563:
            assert sum(abs(t - target) < .14 for t in analyzer.pending_catch_times) == 2
    assert [f for f, _ in reports] == [566, 566]
    assert reports[0][1] < reports[1][1]


@pytest.mark.parametrize("case", [
    "observed", "extra", "missing", "cold", "reverse", "same-frame", "third", "other-mode",
])
def test_extrapolated_catch_needs_an_unambiguous_observed_crossing(case):
    from juggletrack.arcs.fit import record_members
    from juggletrack.types import CatchEvent

    def sample(i, tail):
        t = (i + .5) / 25
        # Different curvature changes the extrapolated apex, but both
        # fits land at 7 s. The short fit sees the actual hand crossing.
        y = .65 + (t - 7) + (1.2 if tail else 1.) * (t - 7)**2
        return Detection(frame_idx=i, t=t, x=.4 + .005 * (-1)**i, y=y)

    first = [sample(i, False) for i in [*range(150, 169), 170, 171]]
    last = [sample(i, True) for i in [169, 172, 173, 174, 175]]
    if case == "same-frame":
        last.append(sample(170, True))
    if case == "reverse":
        last[2] = last[2].model_copy(update={"y": last[1].y})
    token = record_members.set(True)
    try:
        whole = fit_arc(points_array(first), arc_id=1)
        tail = fit_arc(points_array(last), arc_id=2)
    finally:
        record_members.reset(token)

    def observation(arc, t, x):
        event = CatchEvent(t=t, x=x, arc_id=arc.id)
        return realtime._CatchObservation(event, arc, .65, 1, t)

    mode = "flight" if case == "other-mode" else "paired"
    analyzer = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching=mode))
    if case != "cold":
        for t in range(1, 7):
            x = .4 if t % 2 else .6
            previous = whole.model_copy(update={"t_start": t - 1., "t_end": float(t), "cx": x})
            analyzer._issued_flights["catch"].append(observation(previous, t, x))
    points = first + last
    if case == "extra":
        points.append(sample(173, True).model_copy(update={"x": .41}))
    if case == "missing":
        points.remove(last[1])
    analyzer._buffer = sorted(points, key=lambda d: d.t)
    pair = [observation(tail, 7., .4), observation(whole, 7., .4)]
    if case == "third":
        pair.append(observation(whole, 7.01, .42))
    accepted = analyzer._confirm_flights("catch", pair, 7.1)
    assert accepted == ([0] if case == "observed" else list(range(len(pair))))


@pytest.mark.parametrize("case", [
    "rising", "lost", "level", "missing", "second", "later", "third", "cold", "default",
])
def test_overlap_requires_two_visible_balls_and_one_descent(case):
    from juggletrack.arcs.fit import record_members
    from juggletrack.types import CatchEvent

    def falling(i, offset):
        t = i / 25
        return Detection(frame_idx=i, t=t, x=.4, y=.4 + (t - 6.5)**2 + offset)

    # Two trajectories meet at 167. From there only one ball descends,
    # with the two fits taking turns following it to the hand.
    up = [Detection(frame_idx=i, t=i / 25, x=.41, y=.4 - (i - 167) * .006)
          for i in range(167, 176)]
    first = [falling(i, 0.) for i in [*range(150, 166), 167, 171]]
    last = [falling(i, .003) for i in (166, 168, 169, 170, 172, 173, 174, 175)]
    token = record_members.set(True)
    try:
        whole = fit_arc(points_array(sorted([*first, up[0]], key=lambda d: d.t)), arc_id=1)
        tail = fit_arc(points_array(last), arc_id=2)
    finally:
        record_members.reset(token)

    def observation(arc, t, x):
        event = CatchEvent(t=t, x=x, arc_id=arc.id)
        return realtime._CatchObservation(event, arc, .65, 1, t)

    mode = "flight" if case == "default" else "paired"
    analyzer = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching=mode))
    if case != "cold":
        for t in range(1, 7):
            x = .4 if t % 2 else .6
            prior = whole.model_copy(update={"t_start": t - 1., "t_end": float(t), "cx": x})
            analyzer._issued_flights["catch"].append(observation(prior, t, x))
    if case == "lost":
        up.pop()
    if case == "level":
        up = [p.model_copy(update={"y": .4}) for p in up]
    points = first + last + up
    if case == "missing":
        points.remove(last[3])
    if case in ("second", "later"):
        points.append(falling(173 if case == "second" else 176, 0.).model_copy(update={"x": .415}))
    analyzer._buffer = sorted(points, key=lambda d: d.t)
    pair = [observation(arc, realtime.hand_line_crossings(arc, .65)[1], .4)
            for arc in (tail, whole)]
    if case == "third":
        pair.append(observation(whole, 7.02, .42))
    assert analyzer._confirm_flights("catch", pair, 7.1) == (
        [1] if case == "rising" else list(range(len(pair)))
    )


def test_paired_keeps_two_descents_even_when_another_ball_rises_away():
    """A new throw can appear in front of two balls reaching the hand together."""
    from juggletrack.arcs.fit import record_members
    from juggletrack.events.catches import hand_line_crossings
    from juggletrack.types import CatchEvent

    # Both balls descend at frames 28 and 29. A third ball appears
    # above them at frame 30, close enough to look like a continuation.
    def sample(i, impact, apex, x):
        t = i / 30
        y = .7 + .8 * ((t - apex)**2 - (impact - apex)**2)
        return Detection(frame_idx=i, t=t, x=x + .15 * (t - impact), y=y)

    full = [sample(i, 1.210, .5, .55) for i in [*range(3, 31), 32, 34, 35] if i not in (24, 26)]
    tail = [sample(i, 1.219, .6, .566) for i in (24, 26, 28, 29, 31, 33, 36)]
    origin = next(p for p in full if p.frame_idx == 29)
    # The upper detection sits just above the fitted descent.
    origin.y -= .00003
    rising = []
    for i in range(30, 37):
        dt = i / 30 - origin.t
        rising.append(Detection(frame_idx=i, t=i / 30, x=origin.x - .1 * dt,
                                y=origin.y - 1.6 * dt + .8 * dt**2))

    token = record_members.set(True)
    observations = []
    try:
        for i, samples in enumerate((full, tail)):
            arc = fit_arc(points_array(samples), arc_id=i)
            t = hand_line_crossings(arc, .7)[1]
            event = CatchEvent(t=t, x=arc.x_at(t), arc_id=i)
            observations.append(realtime._CatchObservation(event, arc, .7, 36, 1.2))
    finally:
        record_members.reset(token)

    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    tracker._buffer = sorted(full + tail + rising, key=lambda d: d.frame_idx)
    tracker._now = 1.5
    assert tracker._confirm_flights("catch", observations, 1.3) == [0, 1]


def test_paired_preserves_two_balls_arriving_at_the_same_hand():
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=85703)
    frames = defaultdict(list)
    for d in sim.detections:
        frames[d.frame_idx].append(d)
    target = sim.catch_times[13]
    # A separate ball arrives 25 ms earlier. The two estimates are
    # close in both time and space, but each has its own visible path.
    extra = set()
    for i in range(215, 224):
        dt = i / 30 - (target - .025)
        d = Detection(frame_idx=i, t=i / 30, x=.41 + .05 * dt, y=.65 + .85 * dt + dt**2,
                      w=.016, h=.016)
        frames[i].append(d)
        extra.add((d.t, d.x, d.y))

    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    reports = []

    def record(event, arc, hand):
        if abs(event.t - target) < .14:
            reports.append((frame, arc._members & extra))

    tracker.on_catch_confirmed = record
    for frame in range(302):
        tracker.feed(frames[frame], frame / 30)
    assert reports == [(269, extra), (269, set())]


def test_paired_preserves_a_second_arrival_just_after_a_crossing():
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    # The extra ball first appears below the crossing. Its landing and
    # the original differ by less than a millisecond in the fitted events.
    sim = simulate_cascade(n_throws=60, noise=.008, seed=62822)
    frames = defaultdict(list)
    for d in sim.detections:
        frames[d.frame_idx].append(d)
    extra = set()
    for i in range(419, 427):
        dt = i / 30 - 14.211
        d = Detection(frame_idx=i, t=i / 30, x=.59 + .28 * dt, y=.65 + .85 * dt + dt**2,
                      w=.016, h=.016)
        frames[i].append(d)
        extra.add((d.t, d.x, d.y))

    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    reports = []

    def record(event, arc, hand):
        if abs(event.t - sim.catch_times[28]) < .14:
            reports.append((frame, arc._members & extra))

    tracker.on_catch_confirmed = record
    for frame in range(509):
        tracker.feed(frames[frame], frame / 30)
    assert reports == [(473, extra), (473, set())]


@pytest.mark.parametrize("early", [633, 638])
def test_paired_keeps_an_early_second_center_absorbed_into_the_long_fit(early):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    # A second ball is briefly visible before the crossing. The long
    # fit takes that center too. The fragment alone fits its final descent.
    sim = simulate_cascade(n_throws=60, noise=.008, seed=62814)
    t = early / 30
    end = 21.84666171625887
    apex = 21.22738918686554
    x = .4161799316760977 - .177399110998362 * (t - end)
    y = .635614851144718 + .7878691661964669 * ((t - apex)**2 - (end - apex)**2)
    frames = defaultdict(list)
    frames[early].append(Detection(frame_idx=early, t=t, x=x, y=y))
    for d in sim.detections:
        frames[d.frame_idx].append(d)

    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    reports = []

    def record(event, arc, hand):
        if abs(event.t - end) < .14:
            reports.append((frame, (t, x, y) in arc._members))

    tracker.on_catch_confirmed = record
    for frame in range(714):
        tracker.feed(frames[frame], frame / 30)
    assert reports == [(701, True), (701, False)]


def test_paired_traces_each_late_landing_back_to_its_own_ball():
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=85701)
    frames = defaultdict(list)
    origins = {}
    for d, ball in zip(sim.detections, sim.ball_ids):
        frames[d.frame_idx].append(d)
        origins[d.t, d.x, d.y] = ball
    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    reports = defaultdict(list)

    def record(event, arc, hand):
        reports[i].append((event.t, arc))

    tracker.on_catch_confirmed = record
    for i in range(1000):
        tracker.feed(frames[i], i / 30)

    # The window keeps changing after the last ball is down. One late
    # report was already right. The next three joined a rise and a fall
    # from different balls at an intersection.
    assert tracker.finalize().catches_total == 56
    [(earlier, _)] = reports[929]
    assert earlier == pytest.approx(24.980364, abs=1e-6)
    for (t, arc), index in zip(reports[938], [51, 54, 55], strict=True):
        assert {origins[p] for p in arc._members} == {index % 3 + 1}
        assert sim.throw_times[index] <= arc.t_start < arc.apex_t() < arc.t_end
        assert arc.t_end <= sim.catch_times[index]
        assert t == pytest.approx(sim.catch_times[index], abs=.03)


@pytest.mark.parametrize("seed,issue", [(831082, 95), (831119, 98)])
@pytest.mark.parametrize("case", ["complete", "missing", "default"])
def test_first_landing_after_two_throws_cross(seed, issue, case):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=seed)
    frames = defaultdict(list)
    origins = {}
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if case == "missing" and ball == 1 and d.frame_idx == 46:
            continue
        frames[d.frame_idx].append(d)
        origins[d.t, d.x, d.y] = ball
    mode = "flight" if case == "default" else "paired"
    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching=mode))
    tracker.preview_catches = True
    reports = []

    def record(event, arc, hand):
        if abs(event.t - sim.catch_times[0]) < .14:
            reports.append((i, event, arc))

    tracker.on_catch_confirmed = record
    for i in range(180):
        tracker.feed(frames[i], i / 30)
    tracker.finalize()

    [(frame, event, arc)] = reports
    assert frame == issue
    assert event.arc_id == arc.id
    if case != "complete":
        # Without the full descent, leave the original confirmation alone.
        assert arc.t_start == 29 / 30
        return
    assert {origins[p] for p in arc._members} == {1}
    assert arc.t_start == sim.throw_times[0]
    assert arc.t_end == sim.catch_times[0]
    assert event.t == pytest.approx(sim.catch_times[0], abs=.022)
    assert event.x == pytest.approx(.59, abs=.006)


def test_late_crossing_with_the_last_sample_just_above_the_hand():
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(60, noise=.008, seed=831113)
    frames = defaultdict(list)
    origins = {}
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        frames[d.frame_idx].append(d)
        origins[d.t, d.x, d.y] = ball
    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    reports = []

    def record(event, arc, hand):
        if abs(event.t - sim.catch_times[55]) < .14:
            reports.append((i, event, arc))

    tracker.on_catch_confirmed = record
    for i in range(1000):
        tracker.feed(frames[i], i / 30)
    assert tracker.finalize().catches_total == 56

    # The same confirmation used to follow ball 3 up and ball 2 down.
    [(frame, event, arc)] = reports
    assert frame == 986
    assert event.arc_id == arc.id
    assert {origins[p] for p in arc._members} == {2}
    assert arc.t_start < arc.apex_t() < 780 / 30 < arc.t_end
    assert event.t == pytest.approx(sim.catch_times[55], abs=.02)
    assert event.x == pytest.approx(sim.params.hand_x(0), abs=.005)


@pytest.mark.parametrize("case", [
    "clear", "no-rise", "shared-center", "gap", "missing-next", "other-hidden", "continues", "too-high",
])
def test_between_frame_landing_needs_two_paths_and_a_clear_next_frame(case):
    from juggletrack.arcs.fit import record_members
    from juggletrack.pipeline.crossed_descent import refit_crossed_descent
    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(60, noise=.008, seed=831113)
    samples = list(zip(sim.detections, sim.ball_ids, strict=True))
    mixed = [
        p for p, ball in samples
        if (ball == 3 and 771 <= p.frame_idx <= 781)
        or (ball == 2 and 780 <= p.frame_idx <= 790)
    ]
    # The other throw also picked up one incoming point near the crossing.
    other = [
        p for p, ball in samples
        if (ball == 3 and 771 <= p.frame_idx <= 804
            and not (case == "shared-center" and p.frame_idx == 782))
        or (ball == 2 and p.frame_idx == 782)
    ]
    token = record_members.set(True)
    try:
        arc = fit_arc(points_array(mixed))
        confirmed = [] if case == "no-rise" else [fit_arc(points_array(other))]
    finally:
        record_members.reset(token)

    points = [p for p in sim.detections if 761 <= p.frame_idx <= 791]
    if case == "gap":
        points = [p for p in points if p.frame_idx != 789]
    if case == "missing-next":
        points = [p for p in points if p.frame_idx != 791]
    if case == "other-hidden":
        points = [p for p in points if p.frame_idx != 791 or p.x > .54]
    if case == "continues":
        points.append(Detection(frame_idx=791, t=791 / 30, x=.41, y=.67))
    hand = .69 if case == "too-high" else .641
    result = refit_crossed_descent(
        arc, hand, 1., points, 761 / 30, AnalyzeConfig(), confirmed=confirmed,
    )
    if case == "clear":
        assert result is not None
        event, flight = result
        assert flight.t_end <= event.t <= flight.t_end + 1 / 30
        assert flight.t_start < arc.t_start
    else:
        assert result is None


def _crossing_at_hand():
    from juggletrack.arcs.fit import record_members
    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=85701)
    # A rising ball and a falling one share three frames near the peak
    # of the mistaken fit. The falling ball started earlier.
    mixed = [
        p for p, ball in zip(sim.detections, sim.ball_ids)
        if (ball == 2 and 758 <= p.frame_idx <= 768)
        or (ball == 1 and 766 <= p.frame_idx <= 777)
    ]
    token = record_members.set(True)
    try:
        arc = fit_arc(points_array(mixed))
    finally:
        record_members.reset(token)

    points = [p for p in sim.detections if 743 <= p.frame_idx <= 777]
    return arc, points


@pytest.mark.parametrize("case", ["clear", "two-at-hand", "cut", "unseen-rise", "same-gravity"])
def test_crossed_descent_needs_one_landing_and_a_visible_rise(case):
    from juggletrack.pipeline.crossed_descent import refit_crossed_descent

    arc, points = _crossing_at_hand()
    if case == "two-at-hand":
        last = next(p for p in points if p.frame_idx == 777 and p.y > .60)
        points.append(last.model_copy(update={"x": last.x + .01}))
    if case == "unseen-rise":
        points = [p for p in points if (p.t, p.x, p.y) in arc._members]
    gravity = arc.ay if case == "same-gravity" else 1.
    earliest = 758 / 30 if case == "cut" else 743 / 30
    result = refit_crossed_descent(arc, .624, gravity, points, earliest, AnalyzeConfig())
    if case == "clear":
        assert result is not None
        event, flight = result
        assert flight.t_start < arc.t_start
        assert event.t == pytest.approx(25.9, abs=.03)
    else:
        assert result is None

@pytest.mark.parametrize("case", ["clean", "miss", "original-drop", "recovered-drop"])
def test_crossed_descent_respects_the_original_decision_and_fall_evidence(case):
    from juggletrack.events.catches import derive_events
    from juggletrack.pipeline.crossed_descent import refit_crossed_descent
    from juggletrack.types import Arc, DropEvent

    arc, points = _crossing_at_hand()
    hand = .624
    analyzer = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    analyzer._now = 940 / 30

    def observation(flight):
        [event] = derive_events([flight], hand)[1]
        return realtime._CatchObservation(event, flight, hand, 900, 30.)

    # Already confirmed flights establish the gravity on both sides.
    analyzer._issued_flights["catch"] = [
        observation(Arc(id=i, t_start=t, t_end=t+1, ay=1, by=-1, cy=hand, bx=0, cx=.9,
                        n_points=30, rmse=.001))
        for i, t in enumerate([24.02, 24.12, 24.22, 25.28])
    ]
    original = observation(arc)
    _, recovered = refit_crossed_descent(arc, hand, 1., points, 743 / 30, AnalyzeConfig())
    if case == "miss":
        # The ball falls below the hand along the recovered path.
        for i in range(778, 786):
            dt = i / 30 - recovered.t_end
            points.append(Detection(frame_idx=i, t=i/30, x=recovered.x_at(i/30),
                                    y=recovered.y_at(recovered.t_end) + .11*dt + dt**2))
        points.append(Detection(frame_idx=815, t=815/30, x=.05, y=.05))
    if case.endswith("drop"):
        fall = original if case == "original-drop" else observation(recovered)
        drop = DropEvent(t=fall.event.t, x=fall.event.x, arc_id=arc.id, signals=["tracked_descent"])
        analyzer._issued_drops.append((drop, fall))
    analyzer._buffer = points
    candidates = [original]
    accepted = analyzer._confirm_flights("catch", candidates, 29.)
    if case == "original-drop":
        assert not accepted
        return
    assert accepted == [0]
    assert candidates[0].arc == (recovered if case == "clean" else arc)
    # A new view of the same source fit cannot produce a second credit.
    assert analyzer._issued_flights["catch"][-1].arc == arc
    assert analyzer._confirm_flights("catch", [original], 29.) == []


@pytest.mark.parametrize("case", [
    "single", "shifted", "second-approach", "held-center", "missing-release", "shifted-release", "default",
])
@pytest.mark.parametrize("stop_early", [False, True], ids=["running", "finalize"])
def test_paired_traces_a_known_throw_past_one_interleaved_descent(case, stop_early):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(n_throws=60, noise=.008, seed=426212)
    offset = int(case == "shifted")
    frames = defaultdict(list)
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if offset:
            d = d.model_copy(update={"frame_idx": d.frame_idx + offset, "t": (d.frame_idx + offset) / 30})
        if ball == 2 and d.frame_idx == 474 and case == "missing-release":
            continue
        if ball == 2 and d.frame_idx in (474, 475, 476) and case == "shifted-release":
            d = d.model_copy(update={"x": d.x - .024})
        frames[d.frame_idx].append(d)
    if case == "second-approach":
        # A separate incoming center is visible before the shorter fit starts.
        for i in range(443, 447):
            frames[i].append(Detection(frame_idx=i, t=i / 30, x=.52, y=.5 + .01 * (i - 443)))
    if case == "held-center":
        # There is another center in the hand before the release.
        frames[473].append(Detection(frame_idx=473, t=473 / 30, x=.41, y=.706))

    mode = "flight" if case == "default" else "paired"
    analyzer = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching=mode))
    analyzer.preview_catches = True
    target = sim.catch_times[31] + offset / 30
    reports = []

    def confirmed(event, arc, hand):
        if abs(event.t - target) < .14:
            reports.append((frame, event.t, arc))

    analyzer.on_catch_confirmed = confirmed
    hints = []
    progress = []
    # Stop just before the regular confirmation, with the rethrow in view.
    last = 511 + offset if stop_early else 533
    for frame in range(last + 1):
        state = analyzer.feed(frames[frame], frame / 30)
        hints.append(sum(abs(t - target) < .14 for t in analyzer.pending_catch_times))
        progress.append(state.catches_total + len(analyzer.pending_catch_times))

    if stop_early:
        assert not reports
        state = analyzer.finalize()
        assert state == analyzer.finalize()
        assert not analyzer.pending_catch_times

    if case in ("single", "shifted"):
        (issued, estimate, arc), = reports
        assert arc.n_points == 24
        assert arc.t_start == pytest.approx((434 + offset) / 30)
        assert arc.t_end == pytest.approx((462 + offset) / 30)
        if stop_early:
            assert issued == last
            assert hints[-1] == 1
            assert abs(estimate - target) < .01
            return
        assert issued == (515 if offset else 512)
        assert estimate == pytest.approx(15.579444 if offset else 15.545708)
        assert hints[issued - 45:issued] == [1] * 45
        assert hints[issued] == 0
        # Shifting by a frame separates confirmation from the next hint.
        assert progress[issued] >= progress[issued - 1]
    else:
        expected = last if stop_early else 512
        assert [frame for frame, _, _ in reports] == [expected, expected]
        if case in ("second-approach", "default"):
            assert hints[470:512] == [2] * 42


@pytest.mark.parametrize("last_frame", [845, 880])
@pytest.mark.parametrize("case", ["stop", "deflection", "video-veto"])
def test_finish_recovers_only_a_complete_uninterrupted_cascade_gap(case, last_frame):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(60, noise=.008, seed=831113)
    frames = defaultdict(list)
    origins = {}
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        frames[d.frame_idx].append(d)
        origins[d.t, d.x, d.y] = ball
    if case == "deflection":
        # A spare supplies the expected rethrow while the incoming ball
        # deflects off the hand and falls away from its original parabola.
        last, = [p for p in frames[790] if origins[p.t, p.x, p.y] == 2]
        for k in range(1, 9):
            frames[790 + k].append(Detection(
                frame_idx=790 + k, t=(790 + k) / 30, x=last.x + .020 * k,
                y=last.y + .036 * k + (k / 30)**2, w=.015, h=.015, confidence=.95,
            ))

    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    reports = []
    tracker.on_catch_confirmed = lambda event, arc, hand: reports.append((event.t, arc))
    if case == "video-veto":
        tracker.check_fall = lambda arc, t: abs(t - sim.catch_times[54]) < .14
    # The last detection is on frame 844. Waiting another 1.2 seconds
    # leaves only eleven complete flights in the analysis window.
    for i in range(last_frame + 1):
        tracker.feed(frames[i], i / 30)
    start = len(reports)
    assert not any(25.3 < t < 26.5 for t, _ in reports)
    final = tracker.finalize()
    assert tracker.finalize() == final
    expected = 58 if case == "stop" else 55
    assert final.catches_total == len(reports) == tracker.run_records[0].catches == expected
    assert final.runs_completed == 1
    if case != "stop":
        assert not any(25.3 < t < 26.5 for t, _ in reports)
        return

    # Three of the four later landings are confirmed during the idle tail.
    # Each added path belongs to its own ball and shares no observations.
    tail = sorted((t, arc) for t, arc in reports if t > 25.3)
    assert [t for t, _ in tail] == pytest.approx(sim.catch_times[53:], abs=.025)
    assert reports[start:] == (tail if last_frame == 845 else [*tail[:3], tail[-1]])
    for (_, arc), ball in zip(tail[:3], [3, 1, 2], strict=True):
        assert {origins[p] for p in arc._members} == {ball}
        assert all(arc._members.isdisjoint(other._members) for _, other in tail if other is not arc)


@pytest.mark.parametrize("case", ["clean", "preview", "withdrawn", "slip", "deflected", "video-veto"])
def test_relink_vanished_approach_only_with_both_landings(case):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(60, noise=.008, seed=901411)
    frames = defaultdict(list)
    origins = {}
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if case == "withdrawn" and d.frame_idx == 345 and ball == 2:
            continue
        frames[d.frame_idx].append(d)
        origins[d.t, d.x, d.y] = ball
    if case in ("slip", "deflected"):
        # A spare supplies the next launch after the last glimpse of a slip.
        # The deflected point is far enough away to fit neither flight.
        last, = [p for p in frames[345] if origins[p.t, p.x, p.y] == 2]
        dx = .02 if case == "slip" else .06
        frames[346].append(last.model_copy(update={
            "frame_idx": 346, "t": 346 / 30, "x": last.x + dx, "y": last.y + .022,
        }))

    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    tracker.preview_catches = case == "preview"
    if case == "video-veto":
        tracker.check_fall = lambda arc, t: abs(t - sim.catch_times[22]) < .14
    reports = []
    tracker.on_catch_confirmed = lambda e, a, hand: reports.append((i, e.t, a))
    for i in range(499):
        tracker.feed(frames[i], i / 30)
    final = tracker.finalize()
    assert final == tracker.finalize()
    added = [(frame, t, arc) for frame, t, arc in reports if 10.9 < t < 11.65]
    assert final.catches_total == len(reports) == tracker.run_records[0].catches
    if case not in ("clean", "preview"):
        assert added == []
        return

    assert final.catches_total == 34
    assert [t for frame, t, _ in reports if frame == 404] == pytest.approx(
        [11.038966, 11.494624, 11.939356], abs=1e-6,
    )
    for (frame, t, arc), index in zip(added, (21, 22), strict=True):
        assert frame == 404
        assert abs(t - sim.catch_times[index]) < .014
        assert {origins[p] for p in arc._members} == {index % 3 + 1}
        assert all(arc._members.isdisjoint(other._members) for _, _, other in reports if arc is not other)


def test_a_vanished_landing_with_an_issued_throw_keeps_its_ordinary_confirmation():
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(60, noise=.008, seed=916543)
    frames = defaultdict(list)
    for d in sim.detections:
        frames[d.frame_idx].append(d)
    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    reports = []
    tracker.on_catch_confirmed = lambda e, a, hand: reports.append((i, e.t))
    for i in range(400):
        tracker.feed(frames[i], i / 30)

    # The next ball lands first in the ledger. The original fit returns
    # later, so filling this gap at frame 350 would change its timing.
    arrival, = [(frame, t) for frame, t in reports if abs(t - sim.catch_times[18]) < .14]
    assert arrival[0] == 368
    assert arrival[1] == pytest.approx(9.69321, abs=1e-5)


@pytest.mark.parametrize("case", ["clean", "withdrawn", "slip", "deflected", "occluded", "video-veto"])
def test_issued_throw_with_an_unlinked_descent(case):
    from collections import defaultdict

    from juggletrack.sim import scheduled_flight, simulate_cascade

    sim = simulate_cascade(60, noise=.008, seed=901411)
    frames = defaultdict(list)
    origins = {}
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if case == "withdrawn" and d.frame_idx == 574 and ball == 1:
            continue
        frames[d.frame_idx].append(d)
        origins[d.t, d.x, d.y] = ball
    if case in ("slip", "deflected"):
        # A spare is about to leave the hand. Even one more glimpse of
        # the original ball below the hand must veto recovery.
        last, = [d for d in frames[574] if origins[d.t, d.x, d.y] == 1]
        dx = .012 if case == "slip" else .1
        frames[575].append(last.model_copy(update={
            "frame_idx": 575, "t": 575 / 30, "x": last.x + dx, "y": last.y + .028,
        }))

    if case == "occluded":
        # After five blank frames a single center reveals the falling ball.
        fall = scheduled_flight(sim.params, 39, sim.throw_times[39], caught=False)
        x, y = fall.pos(580 / 30, sim.params)
        frames[580].append(frames[574][0].model_copy(update={
            "frame_idx": 580, "t": 580 / 30, "x": x, "y": y,
        }))

    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    if case == "video-veto":
        tracker.check_fall = lambda arc, t: abs(t - sim.catch_times[39]) < .14
    reports = []
    tracker.on_catch_confirmed = lambda e, a, hand: reports.append((i, e.t, a))
    for i in range(636):
        state = tracker.feed(frames[i], i / 30)
    arrival = [(frame, t, a) for frame, t, a in reports if abs(t - sim.catch_times[39]) < .14]
    assert state.catches_total == len(reports)
    if case != "clean":
        assert not arrival
        return

    (frame, t, arc), = arrival
    assert frame == 635 and abs(t - sim.catch_times[39]) < .01
    assert {origins[p] for p in arc._members} == {1}
    assert [round(t * 30) for t, _, _ in sorted(arc._members) if t > 568 / 30] == list(range(569, 575))
    assert [a for a in state.window_arcs if a.id == arc.id] == [arc]
    assert [t for i, t, _ in reports if i == frame] == pytest.approx([19.143547, 19.5866], abs=1e-4)


@pytest.mark.parametrize("seed,frame", [(901420, 359), (901424, 440)])
def test_a_reversal_at_the_hand_waits_for_the_original_landing(seed, frame):
    from collections import defaultdict

    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(60, noise=.008, seed=seed)
    frames = defaultdict(list)
    for d in sim.detections:
        frames[d.frame_idx].append(d)
    tracker = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(catch_matching="paired"))
    reports = []
    tracker.on_catch_confirmed = lambda e, a, hand: reports.append((i, e.t))
    for i in range(500):
        tracker.feed(frames[i], i / 30)

    # The short fit could be extended at frame 311, but the last
    # center turns back. The ordinary fit returns in a later window.
    assert [i for i, t in reports if abs(t - sim.catch_times[15]) < .14] == [frame]
