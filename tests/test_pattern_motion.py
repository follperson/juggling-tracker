"""Opposing motion in a replay can support a description without another catch."""

import json
from math import ceil, floor, inf, nextafter, sin, tau

import pytest
from typer.testing import CliRunner

from juggletrack.analyze import AnalyzeConfig, analyze_detections
from juggletrack.cli import app
from juggletrack.pipeline import overlay
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.practice.motion import opposing_motion
from juggletrack.practice.patterns import recognize_patterns
from juggletrack.types import Detection
from tests.helpers import write_test_video


def sequence(*, mirror=False, returns=range(9), missing_center=False, fast=False, fps=30, lead=14, throws=9):
    """Sample a throw schedule given in 30 Hz ticks at the requested camera rate."""
    points = []
    for i in range(throws):
        start = lead + (18 if fast else 19) * i
        high_frames, dwell, low_frames = (29, 6, 13)
        if fast:
            high_frames, dwell, low_frames = [(29, 5, 13), (30, 6, 14), (28, 7, 12)][i % 3]
        low_start = start + high_frames + dwell
        for high, first, duration in [(True, start, high_frames), (False, low_start, low_frames)]:
            if not high and i not in returns:
                continue
            for frame in range(ceil(first * fps / 30), floor((first + duration) * fps / 30) + 1):
                k = frame * 30 / fps - first
                if not high and missing_center and k == 6:
                    continue
                x = 0.32 + 0.36 * k / duration
                y = 0.69 - 1.35 * (k / 30) * ((duration - k) / 30)
                points.append(Detection(frame_idx=frame, t=frame / fps, y=y,
                                        x=x if high != mirror else 1 - x, w=0.018, h=0.025))
    return sorted(points, key=lambda p: p.t)


def cues(points):
    session = analyze_detections(points)
    assert len(session.arcs) == 9
    return opposing_motion(recognize_patterns(session), session.arcs, points, AnalyzeConfig())


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("missing_center", [False, True])
def test_screen_direction_with_short_returns(mirror, missing_center):
    cue, = cues(sequence(mirror=mirror, missing_center=missing_center))[1]
    assert cue.label == ("High left, low right" if mirror else "High right, low left")
    assert (cue.start_t, cue.end_t) == pytest.approx((58 / 30, 172 / 30))


@pytest.mark.parametrize("mirror", [False, True])
def test_fast_returns_keep_one_highlight_across_the_ascent_cutoff(mirror):
    cue, = cues(sequence(mirror=mirror, fast=True))[1]
    assert cue.high_right is not mirror
    assert (cue.start_t, cue.end_t) == pytest.approx((57 / 30, 165 / 30))


@pytest.mark.parametrize("mirror", [False, True])
def test_low_return_passes_directly_under_falling_ball_at_24_fps(mirror):
    points = sequence(fast=True, mirror=mirror, fps=24, lead=13.5)
    # At frame 57 the two centers differ by only .016 in x, but .146
    # in y. One frame later they flank the return as it enters the middle.
    cue, = cues(points)[1]
    assert cue.high_right is not mirror
    assert (cue.start_t, cue.end_t) == (45 / 24, 132 / 24)


@pytest.mark.parametrize("frame", [57, 58])
def test_underpass_needs_the_falling_ball_on_approach_and_entry(frame):
    points = sequence(fast=True, fps=24, lead=13.5)
    points = [p for p in points if not (p.frame_idx == frame and p.x > .59)]
    cue, = cues(points)[1]
    assert (cue.start_t, cue.end_t) == (74 / 24, 132 / 24)


def test_flat_transfer_below_falling_ball_does_not_extend_the_highlight():
    points = sequence(fast=True, fps=24, lead=13.5, returns=[0, *range(2, 9)])
    # Replace the second low toss with the same horizontal motion at
    # constant height. It passes below the descending ball at frame 57.
    for frame in range(54, 66):
        x = .68 - .36 * (frame - 54) * 30 / (24 * 14)
        points.append(Detection(frame_idx=frame, t=frame / 24, x=x, y=.67))
    cue, = cues(sorted(points, key=lambda p: p.t))[1]
    assert (cue.start_t, cue.end_t) == (74 / 24, 132 / 24)


@pytest.mark.parametrize("offset", [0, 1])
def test_fast_return_needs_both_flanks_on_approach_and_entry(offset):
    # These returns reach the middle a frame after the ascent cutoff.
    missing = {72 + offset, 126 + offset}
    points = [p for p in sequence(fast=True)
              if p.frame_idx not in missing or p.x >= .5]
    before, after = cues(points)[1]
    # Frame 93 lies exactly on the one-third boundary. Rounding the
    # fitted span can put it just outside, so frame 94 qualifies instead.
    assert before.start_t in (93 / 30, 94 / 30)
    assert (before.end_t, after.start_t, after.end_t) == (111 / 30, 147 / 30, 165 / 30)


@pytest.mark.parametrize("positions", [
    # Tiny detector shifts between stationary fragments.
    [.85, .85, .85, .849, .848, .72, .719, .718, .56, .56, .56, .4, .4, .4, .24, .24],
    # A scoop that begins only after the cutoff.
    [.73, .73, .73, .73, .729, .728, .727, .60, .46, .32],
    # Missing observations on approach or after entering the middle.
    [.98, .94, .88, None, .79, .72, .64, .56, .48, .40, .32],
    [.98, .94, .88, .83, .79, .72, .64, None, None, None, None, .48, .32, .32],
])
def test_late_entry_needs_continuous_fast_motion(positions):
    points = sequence(returns=[])
    for i in range(1, 9):
        for frame, fraction in enumerate(positions, start=14 + 19 * i - 1):
            if fraction is not None:
                points.append(Detection(frame_idx=frame, t=frame / 30, x=.32 + .36 * fraction, y=.67))
    assert not cues(sorted(points, key=lambda p: p.t))


def test_one_return_is_insufficient_and_missing_return_breaks_the_sequence():
    assert not cues(sequence(returns=[2]))
    before, after = cues(sequence(returns=[0, 1, 2, 4, 5, 6]))[1]
    assert before.end_t < (49 + 3 * 19) / 30 < after.start_t


@pytest.mark.parametrize("drift", [0, 0.003])
def test_short_distractors_cannot_stand_in_for_leftward_motion(drift):
    points = sequence(returns=[])
    for i in range(9):
        # Five nearby fragments appear in succession. None moves left.
        for j in range(10):
            frame = 14 + 19 * i + 34 + j
            x = 0.606 - 0.046 * (j // 2) + drift * (j % 2)
            points.append(Detection(frame_idx=frame, t=frame / 30, x=x, y=0.67))
    assert not cues(sorted(points, key=lambda p: p.t))


def test_motion_on_replay_only_between_returns_does_not_reclassify_or_recount(tmp_path, monkeypatch):
    video, det = tmp_path / "practice.mp4", tmp_path / "detections.jsonl"
    write_test_video(video, n_frames=230)
    save_detections_jsonl(sequence(), det)
    rows = []

    def observe(frame, text, *, y=24):
        if y == 24:
            rows.append([text, None])
        if y == 48:
            rows[-1][1] = text

    monkeypatch.setattr(overlay, "draw_hud", observe)
    args = ["analyze", str(video), "--detections", str(det)]
    plain, trial = tmp_path / "plain", tmp_path / "trial"
    baseline = CliRunner().invoke(app, [*args, "--patterns", "--out", str(plain)])
    assert baseline.exit_code == 0, baseline.output
    assert "Screen motion" not in baseline.output
    old = rows.copy()
    rows.clear()
    result = CliRunner().invoke(app, [*args, "--pattern-motion", "--out", str(trial)])
    assert result.exit_code == 0, result.output
    assert "Screen motion 1.93s to 5.73s  High right, low left" in result.output
    assert len(rows) == len(old) == 230
    for i, (headline, label) in enumerate(rows):
        assert headline == old[i][0]
        assert label == ("High right, low left" if 58 <= i <= 172 else old[i][1])
    for file in ("analysis.json", "patterns.json"):
        assert (plain / file).read_bytes() == (trial / file).read_bytes()


@pytest.mark.parametrize("spare, delay", [
    (None, 0), (None, 2), ((.95, .59), 2), ((.5, .49), 2), ((.5, .59), 0),
    ((.5, .39), 2),  # Parked inside the fit tolerance of the interrupted high throw.
])
def test_live_motion_waits_for_returns_and_clears_before_the_restart(
    tmp_path, monkeypatch, spare, delay,
):
    from juggletrack.pipeline import live

    video, det = tmp_path / "practice.mp4", tmp_path / "detections.jsonl"
    write_test_video(video, n_frames=490)
    restart = 255
    first = sequence()
    if spare is not None:
        # Stop mid-exchange. A spare is already raised or rises after
        # two frames at hand height.
        x, y = spare
        first = [p for p in first if p.frame_idx <= 119]
        first.extend(
            Detection(frame_idx=i, t=i / 30, x=x, y=.72 if i < 120 + delay else y)
            for i in range(120, restart)
        )
    elif delay:
        # The moving high ball returns on schedule after the same gap.
        first = [p for p in first if not 120 <= p.frame_idx < 120 + delay]
    points = first + [
        d.model_copy(update={"frame_idx": d.frame_idx + restart, "t": d.t + restart / 30})
        for d in sequence(mirror=True)
    ]
    save_detections_jsonl(points, det)
    frames = []

    def draw(frame, large, lines):
        frames.append([line for line in lines if line.startswith("Recent:")])

    monkeypatch.setattr(live, "draw_live_text", draw)
    monkeypatch.setattr(live.cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: -1)
    monkeypatch.setattr(live.cv2, "destroyAllWindows", lambda: None)
    args = ["live", str(video), "--detections", str(det), "--catch-events"]
    plain, trial = tmp_path / "plain", tmp_path / "trial"
    for out, flags in [(plain, []), (trial, ["--pattern-motion"])]:
        frames.clear()
        result = CliRunner().invoke(app, [*args, "--out", str(out), *flags])
        assert result.exit_code == 0, result.output
        assert len(frames) == 490
        if out == plain:
            assert not any(frames)

    for offset, label in [(0, "High right, low left"), (restart, "High left, low right")]:
        shown = [i for i, lines in enumerate(frames[offset:offset + restart]) if lines]
        assert len(shown) >= 30
        # No backdating to the first return, and no carryover into the pause.
        assert min(shown) >= 77 and max(shown) < 200
        assert all(frames[offset + i] == [f"Recent: {label}"] for i in shown)
    if spare is not None:
        # Tolerate one missing frame, then clear without waiting for a refit.
        assert frames[119] and frames[120]
        assert not any(frames[121:restart])
    elif delay:
        assert frames[119] and frames[120] and not frames[121]
        assert all(frames[122:126])
    before, after = [json.loads((p / "live_session.json").read_text()) for p in (plain, trial)]
    assert before["catch_events"]["confirmations"]
    assert dict(before, last_analysis_ms=0) == dict(after, last_analysis_ms=0)


@pytest.mark.parametrize("mirror", [False, True])
def test_live_motion_rechecks_a_spare_exactly_on_schedule(mirror):
    from juggletrack.practice.motion import MotionPreview, recent_motion

    preview = MotionPreview()
    cfg = AnalyzeConfig()
    points = sequence(mirror=mirror)
    spare = min((p for p in points if p.frame_idx == 122), key=lambda p: p.y)
    prefix = [p for p in points if p.frame_idx < 120]
    cue = recent_motion(analyze_detections(prefix), prefix, cfg, 119 / 30)
    assert cue is not None
    assert preview.label(cue, 119 / 30, [p for p in prefix if p.frame_idx == 119], cfg)
    assert preview.label(cue, 120 / 30, [], cfg)
    assert not preview.label(cue, 121 / 30, [], cfg)

    # The first sighting looks exactly like a genuine continuation.
    # By the next fit, the spare has stayed still for three frames.
    for i in range(122, 126):
        p = spare.model_copy(update={"frame_idx": i, "t": i / 30})
        prefix.append(p)
        if i in (122, 125):
            cue = recent_motion(analyze_detections(prefix), prefix, cfg, p.t)
            assert cue is not None
        label = preview.label(cue, p.t, [p], cfg)
        assert label == (cue.label if i < 125 else None)


@pytest.mark.parametrize("moving", [True, False])
@pytest.mark.parametrize("gap_start, back, first_fit", [(191, 193, 194), (192, 195, 197)])
def test_live_motion_rechecks_jitter_before_ending_a_pause(moving, gap_start, back, first_fit):
    from juggletrack.pipeline.realtime import RealtimeAnalyzer
    from juggletrack.practice.motion import MotionPreview

    fps = 48
    points = sequence(fps=fps)
    spare = min((p for p in points if p.frame_idx == back), key=lambda p: p.y)
    analyzer = RealtimeAnalyzer()
    analyzer.preview_motion = True
    preview = MotionPreview()
    labels = []
    for i in range(234):
        t = i / fps
        seen = [p for p in points if p.frame_idx == i]
        if gap_start <= i < back:
            seen = []
        elif i >= back:
            jitter = .0015 * (-1)**i
            if moving:
                seen = [p.model_copy(update={"x": p.x + jitter}) for p in seen]
            else:
                seen = [Detection(frame_idx=i, t=t, x=spare.x + jitter, y=spare.y)]
        # Test both a shared camera clock and a replay clock that rounds
        # just below the detection timestamp at the third sighting.
        now = t if first_fit == back + 1 else i * (1 / fps)
        state = analyzer.feed(seen, now)
        cue = analyzer.motion_cue if state.run_active else None
        labels.append(preview.label(cue, now, seen, analyzer.cfg.analyze))

    assert labels[gap_start - 1] == "High right, low left"
    assert not labels[gap_start + 1]
    if moving:
        assert all(label == "High right, low left" for label in labels[first_fit:])
    else:
        assert not any(labels[back + 2:])


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_live_motion_only_resumes_in_the_original_direction(mirror, reverse):
    from juggletrack.pipeline.realtime import RealtimeAnalyzer
    from juggletrack.practice.motion import MotionPreview

    fps = 48
    points = sequence(fps=fps, mirror=mirror)
    analyzer = RealtimeAnalyzer()
    analyzer.preview_motion = True
    preview = MotionPreview()
    labels = []
    # After three empty frames only the upper ball is visible. The
    # first sighting is identical even if a different throw took over.
    start_x = next(p.x for p in points if p.frame_idx == 195)
    for i in range(213):
        seen = [p for p in points if p.frame_idx == i]
        if 192 <= i < 195:
            seen = []
        elif i >= 195:
            upper = min(seen, key=lambda p: p.y)
            if reverse:
                upper = upper.model_copy(update={"x": 2 * start_x - upper.x})
            seen = [upper]
        t = i / fps
        state = analyzer.feed(seen, t)
        cue = analyzer.motion_cue if state.run_active else None
        labels.append(preview.label(cue, t, seen, analyzer.cfg.analyze))

    direction = "High left, low right" if mirror else "High right, low left"
    assert labels[191] == direction
    assert not any(labels[193:195])
    if reverse:
        assert not any(labels[195:])
    else:
        assert all(label == direction for label in labels[197:])


def _live_directions(points, fps, frames):
    from juggletrack.pipeline.realtime import RealtimeAnalyzer
    from juggletrack.practice.motion import MotionPreview

    analyzer = RealtimeAnalyzer()
    analyzer.preview_motion = True
    preview = MotionPreview()
    labels = []
    for i in range(frames):
        seen = [p for p in points if p.frame_idx == i]
        t = i / fps
        state = analyzer.feed(seen, t)
        cue = analyzer.motion_cue if state.run_active else None
        labels.append(preview.label(cue, t, seen, analyzer.cfg.analyze))
    return labels


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("hidden", [False, True])
def test_live_motion_clears_the_old_direction_before_confirming_a_reversal(mirror, hidden):
    # Switch in midair with no empty frame. Losing sight of the new
    # throw for one frame must not bring the old direction back.
    fps = 29
    cut = 4 * fps
    points = [p for p in sequence(fps=fps, mirror=mirror) if p.frame_idx < cut]
    for p in sequence(fps=fps, mirror=not mirror):
        i = cut + p.frame_idx - round(2.54 * fps)
        if i >= cut and not (hidden and i == cut + 7):
            points.append(p.model_copy(update={"frame_idx": i, "t": i / fps}))

    labels = _live_directions(points, fps, cut + 3 * fps)
    old = "High left, low right" if mirror else "High right, low left"
    new = "High right, low left" if mirror else "High left, low right"
    assert labels[cut - 1] == old
    assert not any(labels[cut + 6:cut + 39])
    assert labels[cut + 39:cut + 65] == [new] * 26


@pytest.mark.parametrize("mirror", [False, True])
def test_live_motion_clears_after_a_lone_reversed_launch(mirror):
    fps, cut = 60, 240
    points = [p for p in sequence(fps=fps, mirror=mirror) if p.frame_idx < cut]
    for p in sequence(fps=fps, mirror=not mirror, lead=120):
        # The file clock can round one step below a saved timestamp
        # on a refit. That must not flash the old cue back on screen.
        if p.frame_idx == cut + 23:
            p = p.model_copy(update={"t": nextafter(p.t, inf)})
        points.append(p)

    labels = _live_directions(points, fps, cut + 3 * fps)
    old = "High left, low right" if mirror else "High right, low left"
    new = "High right, low left" if mirror else "High left, low right"
    assert labels[cut - 1] == old
    # Only the reversed throw is visible. Wait for two low returns
    # before describing the new direction.
    assert not any(labels[cut + 21:cut + 128])
    assert labels[cut + 128:] == [new] * 52


@pytest.mark.parametrize("gap", [True, False])
def test_live_motion_checks_the_whole_launch_before_clearing(gap):
    fps, cut = 60, 240
    points = [p for p in sequence(fps=fps) if p.frame_idx < cut]
    points.extend(sequence(fps=fps, mirror=True, lead=120, throws=1))
    if gap:
        points = [p for p in points if p.frame_idx != cut + 6]
    else:
        # Another ball remains in view just after launch, before
        # the rising throw reaches the upper half.
        points.extend(p for p in sequence(fps=fps) if cut <= p.frame_idx <= cut + 6)
    labels = _live_directions(sorted(points, key=lambda p: p.t), fps, cut + 35)
    assert labels[cut + 21:] == ["High right, low left"] * 14


def _switch_at(fps, mirror, cut):
    points = [p for p in sequence(fps=fps, mirror=mirror) if p.frame_idx < cut]
    fresh = sequence(fps=fps, mirror=not mirror)
    shift = cut - fresh[0].frame_idx
    for p in fresh:
        i = p.frame_idx + shift
        points.append(p.model_copy(update={"frame_idx": i, "t": i / fps}))
    return points, ceil(33 * fps / 30) + shift


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("fps", [29, 60])
def test_live_motion_does_not_flash_the_old_cue_at_the_second_launch(fps, mirror):
    cut = round(4.59 * fps)
    # The second ball appears at the same hand between analyses.
    points, second = _switch_at(fps, mirror, cut)
    labels = _live_directions(points, fps, cut + 3 * fps)
    old = "High left, low right" if mirror else "High right, low left"
    new = "High right, low left" if mirror else "High left, low right"
    assert labels[cut - 1] == old
    assert labels[second - 1] is None
    assert old not in labels[second:]
    assert labels[second] is None
    assert labels[-ceil(fps / 3):] == [new] * ceil(fps / 3)


@pytest.mark.parametrize("fps", [48, 50, 59])
@pytest.mark.parametrize("mirror", [False, True])
def test_live_motion_clears_the_old_cue_after_two_rising_steps(fps, mirror):
    # A refit at the second throw can lose the solitary launch fit.
    cut = round(4.42 * fps)
    points, second = _switch_at(fps, mirror, cut)
    labels = _live_directions(points, fps, cut + 3 * fps)
    old = "High left, low right" if mirror else "High right, low left"
    assert labels[cut - 1] == old
    assert old not in labels[second + 2:]


@pytest.mark.parametrize("motion", ["hold", "low", "drift", "missing", "noisy low"])
def test_live_motion_restores_the_cue_when_the_second_launch_breaks(motion):
    fps, cut = 50, 221
    points, second = _switch_at(fps, False, cut)
    # One more step of the first throw and a new point at the hand
    # can also be a correction followed by an ordinary low return.
    # Test a noisy first step, and a break after two good steps.
    last = second + (1 if motion == "noisy low" else 3)
    hand = max((p for p in points if p.frame_idx == last - 1), key=lambda p: p.y)
    after = [p for p in points if p.frame_idx == last]
    points = [p for p in points if p.frame_idx < last]
    if motion == "missing":
        points.append(max(after, key=lambda p: p.y))  # first throw disappeared
    else:
        points.append(min(after, key=lambda p: p.y))
        dx, dy = {
            "hold": (0, 0), "low": (.016, .011), "drift": (.003, .005), "noisy low": (.011, .017),
        }[motion]
        points.append(hand.model_copy(update={
            "frame_idx": last, "t": last / fps, "x": hand.x - dx, "y": hand.y - dy,
        }))
    labels = _live_directions(points, fps, last + 1)
    assert labels[last] == "High right, low left"


@pytest.mark.parametrize("fps", [30, 60])
def test_live_motion_restores_the_cue_when_both_original_paths_return(fps):
    # The original high ball comes back near the correction's fit
    # at the same instant a low return starts at the launch hand.
    cut, back = 132 * fps // 30, 144 * fps // 30
    points = [p for p in sequence(fps=fps) if not cut <= p.frame_idx < back]
    points.extend(p for p in sequence(fps=fps, mirror=True, lead=132, throws=1, returns=[])
                  if p.frame_idx < back)
    labels = _live_directions(sorted(points, key=lambda p: p.t), fps, back + 1)
    assert labels[back - 1] is None
    assert labels[back] == "High right, low left"


def test_live_motion_keeps_the_original_cue_when_a_mask_lifts():
    # A correction is the only visible throw for 0.4 seconds.
    # The original pattern returns between fits, before a new low return.
    points = [p for p in sequence() if not 151 <= p.frame_idx < 163]
    points.extend(sequence(mirror=True, lead=151, throws=1, returns=[]))
    labels = _live_directions(sorted(points, key=lambda p: p.t), 30, 176)
    assert labels[163:] == ["High right, low left"] * 13


def test_live_motion_keeps_direction_when_a_crossing_hides_a_high_throw():
    # Another ball travels high between the same hands in reverse.
    # The next ordinary high throw starts on frame 166, then vanishes
    # for seven frames while the crossing ball remains visible.
    points = [p for p in sequence() if not (176 <= p.frame_idx < 183 and p.y < .56)]
    points.extend(sequence(lead=159, mirror=True, returns=[], throws=1))
    labels = _live_directions(sorted(points, key=lambda p: p.t), 30, 195)
    assert labels[176:195] == ["High right, low left"] * 19


@pytest.mark.parametrize("spare", [None, "adjustment", "stationary"])
def test_live_motion_waits_for_a_low_return_before_withdrawing(spare):
    # A single high correction appears just as the original highs
    # disappear. The low returns continue in their original direction.
    highs = sequence(returns=[])
    points = [p for p in sequence() if not (137 <= p.frame_idx < 145 and p in highs)]
    for k in range(33):
        points.append(Detection(
            frame_idx=137 + k, t=(137 + k) / 30,
            x=.68 - .36 * k / 32, y=.69 - 1.35 * k * (32 - k) / 900, w=.018, h=.025,
        ))
    if spare == "adjustment":
        # The spare moves sideways but stays near the same hand.
        points.extend(Detection(
            frame_idx=i, t=i / 30, x=.33 + .017 * (i - 141), y=.67, w=.018, h=.025,
        ) for i in range(141, 145))
    elif spare == "stationary":
        points.extend(Detection(
            frame_idx=i, t=i / 30, x=x, y=.70, w=.018, h=.025,
        ) for i in range(141, 148) for x in (.52, .555, .59))
    labels = _live_directions(sorted(points, key=lambda p: p.t), 30, 157)
    assert labels[146:157] == ["High right, low left"] * 11


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize(("reversal", "stop", "wobble"), [
    (False, None, 0),
    (True, None, 0),
    (True, 188, .0015),
    (True, 192, .0015),
    (True, 195, 0),
    (True, 195, None),
    (True, 198, .0015),
    (True, 201, .0015),
])
def test_live_motion_uses_pending_ascent_after_two_reversed_returns(mirror, reversal, stop, wobble):
    from juggletrack.pipeline.realtime import RealtimeAnalyzer
    from juggletrack.practice.motion import MotionPreview

    fps, cut, back = 30, 120, 122
    before = [p for p in sequence(mirror=mirror) if p.frame_idx < cut]
    # A single reversed exchange followed by more high throws cannot
    # take over the old cue without the second low return.
    after = sequence(mirror=not mirror, returns=range(9) if reversal else [0])
    points = before + [
        p.model_copy(update={"frame_idx": i, "t": i / fps})
        for p in after if (i := p.frame_idx - 14 + back) < 222
    ]
    if stop is not None and wobble is None:
        # The high throw continues, but the real return disappears.
        # A lower ball moving outside the hands cannot stand in for it.
        remaining = [p for p in points if p.frame_idx > stop]
        points = [p for p in points if p.frame_idx <= stop]
        for i in range(stop + 1, 203):
            points.append(min((p for p in remaining if p.frame_idx == i), key=lambda p: p.y))
            points.append(Detection(
                frame_idx=i, t=i / fps, x=.15 - .015 * (i - stop) if mirror
                else .035 + .015 * (i - stop), y=.64, w=.018, h=.025,
            ))
    elif stop is not None:
        spare = min((p for p in points if p.frame_idx == stop), key=lambda p: p.y)
        points = [p for p in points if p.frame_idx <= stop] + [
            spare.model_copy(update={
                "frame_idx": i, "t": i / fps,
                "x": spare.x + wobble * (-1)**i, "y": spare.y + wobble * (i % 3 - 1),
            })
            for i in range(stop + 1, 222)
        ]
    analyzer = RealtimeAnalyzer()
    analyzer.preview_motion = True
    preview = MotionPreview()
    labels = []
    pending = []
    for i in range(222):
        detections = [p for p in points if p.frame_idx == i]
        t = i / fps
        state = analyzer.feed(detections, t)
        cue = analyzer.motion_cue if state.run_active else None
        labels.append(preview.label(cue, t, detections, analyzer.cfg.analyze))
        pending.append(cue.pending if cue else None)

    old = "High left, low right" if mirror else "High right, low left"
    new = "High right, low left" if mirror else "High left, low right"
    assert labels[cut - 1] == old
    # The second return has already crossed when the early cue appears.
    # In the gap before the next return the high throw still has to move.
    first = 186
    assert not any(labels[cut + 1:first])
    end = first
    if reversal:
        assert pending[first] is not None
        end = 222 if stop is None else stop + 1
        assert labels[first:end] == [new] * (end - first)
    assert not any(labels[end:203 if wobble is None else None])


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("pan", [False, True])
def test_live_motion_when_the_low_return_finishes_at_the_high_apex(mirror, pan):
    fps, cut = 32, round(4.16 * 32)
    points = [p for p in sequence(fps=fps, mirror=mirror) if p.frame_idx < cut]
    after = sequence(fps=fps, mirror=not mirror, fast=True)
    # The second low reaches the hand on frame 72 of the new direction.
    # The high crosses the apex before the next low appears.
    top = min(p.y for p in after if p.frame_idx == after[0].frame_idx + 72)
    for p in after:
        i = p.frame_idx - after[0].frame_idx
        if i > 76:
            break
        y = top if pan and i > 72 else p.y
        points.append(p.model_copy(update={"frame_idx": i + cut, "t": (i + cut) / fps, "y": y}))

    labels = _live_directions(points, fps, cut + 77)
    new = "High right, low left" if mirror else "High left, low right"
    assert labels[cut + 70:cut + 73] == [new] * 3
    assert labels[cut + 73:] == [None if pan else new] * 4


@pytest.mark.parametrize("delay", [1, 2])
def test_live_motion_follows_a_reversal_through_a_longer_dwell(delay):
    points = [p for p in sequence() if p.frame_idx < 120]
    # The third low return leaves the hand a little late. The high
    # ball is still following the same flight across the gap.
    high = sequence(mirror=True, returns=[])
    for p in sequence(mirror=True):
        i = p.frame_idx - 14 + 122
        if 195 <= i <= 208 and p not in high:
            i += delay
        points.append(p.model_copy(update={"frame_idx": i, "t": i / 30}))
    labels = _live_directions(points, 30, 210)
    assert labels[186:] == ["High left, low right"] * 24


def test_live_motion_does_not_resume_on_a_level_pan_at_the_apex():
    points = [p for p in sequence() if p.frame_idx < 120]
    points.extend(
        p.model_copy(update={"frame_idx": i, "t": i / 30})
        for p in sequence(mirror=True) if (i := p.frame_idx - 14 + 122) <= 191
    )
    # A held ball pans at the throw's horizontal speed. At frame 194
    # the last step alone also agrees with the fitted vertical travel.
    held = points[-1]
    points.extend(
        held.model_copy(update={
            "frame_idx": i, "t": i / 30, "x": held.x - .36 * (i - 191) / 29,
        }) for i in range(192, 202)
    )
    labels = _live_directions(points, 30, 202)
    assert labels[191] == "High left, low right"
    assert not any(labels[192:])


@pytest.mark.parametrize("ramp", [(.0021, -.0021), (.0045, 0, -.0045), None])
def test_live_motion_distinguishes_camera_shake_from_a_stop(ramp):
    from juggletrack.pipeline.realtime import RealtimeAnalyzer
    from juggletrack.practice.motion import MotionPreview

    fps, cut, back, stop = 90, 360, 366, 594
    points = [p for p in sequence(fps=fps) if p.frame_idx < cut]
    points += [
        p.model_copy(update={"frame_idx": i, "t": i / fps})
        for p in sequence(fps=fps, mirror=True) if (i := p.frame_idx - 42 + back) < stop + 65
    ]
    spares = [p for p in points if p.frame_idx == stop]
    assert len(spares) >= 2
    analyzer = RealtimeAnalyzer()
    analyzer.preview_motion = True
    preview = MotionPreview()
    for i in range(stop + 65):
        t = i / fps
        detections = [p for p in points if p.frame_idx == i]
        if ramp is None:
            # A narrower view with the same camera movement on all balls.
            detections = [
                p.model_copy(update={"x": .5 + (p.x - .5) * .76 + .0022 * sin(i * tau / 6)})
                for p in detections
            ]
        elif i > stop:
            jitter = ramp[(i - stop - 1) % len(ramp)]
            drift = -.0025 * jitter / .0045
            detections = [
                p.model_copy(update={
                    "frame_idx": i, "t": t,
                    "x": p.x + (jitter if p.y < .53 else -jitter), "y": p.y + drift,
                })
                for p in spares
            ]
        state = analyzer.feed(detections, t)
        cue = analyzer.motion_cue if state.run_active else None
        label = preview.label(cue, t, detections, analyzer.cfg.analyze)
        if ramp is None and i >= stop:
            assert label == "High left, low right"
        elif i > stop:
            assert label is None


@pytest.mark.parametrize("fps", [30, 60])
def test_live_motion_keeps_a_moving_low_return_when_the_high_ball_disappears(fps):
    from juggletrack.practice.motion import MotionCue, MotionPreview

    preview = MotionPreview()
    cue = MotionCue(0, 1, True, hand_y=.69, high_y=.53, high_speed_x=.37)
    cfg = AnalyzeConfig()
    for i in range(3):
        t = i / fps
        spare = Detection(frame_idx=i, t=t, x=.85, y=.59)
        # The low ball can travel less than the fit tolerance at 60 fps.
        low = Detection(frame_idx=i, t=t, x=.6 - .8 * t, y=.63)
        points = [spare, low]
        if not i:
            points.append(Detection(frame_idx=i, t=t, x=.5, y=.39))
        assert preview.label(cue, t, points, cfg) == cue.label


@pytest.mark.parametrize("mirror", [False, True])
def test_live_motion_can_use_the_ascent_before_the_last_high_lands(mirror):
    from juggletrack.practice.motion import recent_motion

    # At frame 86 both returns have crossed. The current high throw
    # has reached the middle, but has no observed landing yet.
    points = sequence(mirror=mirror)
    prefix = [d for d in points if d.frame_idx <= 86]
    cfg = AnalyzeConfig()
    session = analyze_detections(prefix)
    before = session.model_dump()
    assert not opposing_motion(recognize_patterns(session), session.arcs, prefix, cfg)
    cue = recent_motion(session, prefix, cfg, 86 / 30)
    assert cue is not None and cue.high_right is not mirror
    assert session.model_dump() == before

    # The preview refreshes between analyses. If the high ball vanishes
    # the next frame, neither an empty view nor a hand can sustain it.
    t = 87 / 30
    assert cue.visible(t, [d for d in points if d.frame_idx == 87], cfg.resid_tol)
    assert not cue.visible(t, [], cfg.resid_tol)
    hand = Detection(frame_idx=87, t=t, x=.5, y=.69)
    assert not cue.visible(t, [hand], cfg.resid_tol)


@pytest.mark.parametrize("returns, through", [([0], 86), ([1], 86), ([0, 1], 81)])
def test_live_motion_still_needs_both_returns_and_a_high_ball_near_the_middle(returns, through):
    from juggletrack.practice.motion import recent_motion

    prefix = [d for d in sequence(returns=returns) if d.frame_idx <= through]
    session = analyze_detections(prefix)
    assert recent_motion(session, prefix, AnalyzeConfig(), through / 30) is None


def test_live_motion_expires_even_with_a_spare_near_the_hand():
    from juggletrack.practice.motion import recent_motion

    points = sequence()
    prefix = [d for d in points if d.t <= 6.4]
    cfg = AnalyzeConfig()
    assert recent_motion(analyze_detections(prefix), prefix, cfg, 6.4) is not None
    spare = Detection(frame_idx=198, t=6.6, x=.5, y=.69)
    stopped = [d for d in points if d.t <= 6.6] + [spare]
    assert recent_motion(analyze_detections(stopped), stopped, cfg, 6.6) is None


def test_live_motion_requires_a_display():
    result = CliRunner().invoke(app, ["live", "--pattern-motion", "--no-display"])
    assert result.exit_code == 2
    assert "requires a display" in result.output
