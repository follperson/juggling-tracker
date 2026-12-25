from math import sqrt

import cv2
import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from juggletrack.analyze import analyze_detections
from juggletrack.events.catches import derive_events, reported_catches
from juggletrack.events.drops import detect_drops
from juggletrack.pipeline.offline import run_offline, save_detections_jsonl
from juggletrack.sim import CascadeParams, scheduled_flight
from juggletrack.types import Arc, Detection, SessionResult


def _finish(video, *, slip=False, hide=False, shift=0., pause=0., other=None, rethrow=False):
    """Toss 12 lands low. The detector misses five frames at the bottom of the turn."""
    params = CascadeParams(g=2.2)
    flights = [scheduled_flight(params, i, .5 + i * params.period_s, caught=True) for i in range(13)]
    target = flights[11]
    speed = sqrt(params.v0**2 + 2 * params.g * .125)
    contact = target.t0 + (params.v0 + speed) / params.g
    x0, y0 = target.pos(contact, params)
    vx = (target.x1 - target.x0) / target.dur
    dets = []
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    assert writer.isOpened()
    try:
        for idx in range(252):
            t = idx / 30
            frame = np.full((480, 640, 3), 170, np.uint8)
            for flight in flights:
                if t < flight.t0 or (flight is not target and t > flight.t0 + flight.dur):
                    continue
                dt = t - contact
                x, y = flight.pos(t, params)
                color = (40, 30, 30)
                if flight is target and dt > 0:
                    # Brake, lift back to hand height and hold there.
                    elapsed = min(dt, .14)
                    travel = elapsed * (1 - elapsed / .28)
                    u = min(1, max(0., dt - elapsed - pause) / .39)
                    lift = u**2 * (3 - 2*u)
                    x = x0 + vx * travel + .059 * lift
                    y = (y0 + speed * travel) * (1 - lift) + params.hand_y * lift
                    if slip:
                        y += .5 * params.g * max(0, dt - 1.08)**2
                    if y > .95:
                        continue
                    if rethrow:
                        # The hand lifts the ball straight into the last toss.
                        age = (idx - round((contact + .54) * 30)) / 30
                        if age >= 1.1:
                            continue
                        if age >= 0:
                            x += (1 - 2*x) * age / 1.1
                            y -= 1.1 * age * (1.1 - age)
                            if other == "swap":
                                color = (30, 215, 245)
                        if other in ("slip", "pixels") and .35 < dt < .44:
                            # The original falls out below the low point
                            # after another ball has risen with the hand.
                            x2 = x0 + vx * .07
                            y2 = y0 + speed * .07 + 1.1 * (dt - .15)**2
                            cv2.circle(frame, (round(x2 * 640), round(y2 * 480)), 7, color, -1)
                            if other != "pixels":
                                dets.append(Detection(frame_idx=idx, t=t, x=x2, y=y2, w=14/640, h=14/480))
                    elif other and dt > .72 + .27:
                        # One ball remains visible at the hand. Another
                        # emerges below it after 270 ms of occlusion.
                        age = dt - .72
                        lower = y + .5 * params.g * age**2
                        if other == "passing":
                            lower = y - .06 + .5 * params.g * (age + .14)**2
                        if lower < .96:
                            second = (30, 215, 245) if other == "different" else (40, 30, 30)
                            if other != "boxes-only":
                                cv2.circle(frame, (round(x * 640), round(lower * 480)), 7, second, -1)
                            dets.append(Detection(frame_idx=idx, t=t, x=x, y=lower, w=14/640, h=14/480))
                y += shift
                if y >= 1:
                    continue
                gap = flight is target and .049 < dt < .198
                if not (gap and hide):
                    cv2.circle(frame, (round(x * 640), round(y * 480)), 7, color, -1)
                if not gap:
                    dets.append(Detection(frame_idx=idx, t=t, x=x, y=y, w=14/640, h=14/480))
            writer.write(frame)
    finally:
        writer.release()
    return dets, contact


@pytest.mark.parametrize("shift", [0., .08])
def test_recover_low_catch_on_video_without_moving_other_reports(tmp_path, shift):
    from juggletrack.cli import app

    video, source, out = tmp_path/"finish.mp4", tmp_path/"boxes.jsonl", tmp_path/"out"
    dets, contact = _finish(video, shift=shift)
    main = analyze_detections(dets)
    assert main.runs[0].catches == 12 and len(main.drops) == 1
    save_detections_jsonl(dets, source)
    result = CliRunner().invoke(app, [
        "analyze", str(video), "--detections", str(source), "--recover-low-catches",
        "--no-overlay", "--out", str(out),
    ])
    assert result.exit_code == 0, result.output
    assert "changed one drop to a catch" in result.stderr
    saved = SessionResult.model_validate_json((out/"analysis.json").read_bytes())
    run = saved.runs[0]
    assert not saved.drops and run.end_reason == "stop"
    assert run.event_rules == 3 and run.catches == 13
    after = reported_catches(saved)
    assert all(c in after for c in reported_catches(main))
    target = next(a for a in saved.arcs if a.id == main.drops[0].arc_id)
    event = next(c for c in after if c.arc_id == target.id)
    assert event.t == pytest.approx(contact, abs=.14)
    assert target.returned_to_hand_t == pytest.approx(251/30)
    assert not derive_events([target], saved.hand_line_y, rules=2)[1]
    assert not detect_drops(saved.arcs, saved.runs, saved.hand_line_y)[0]
    for invalid in [-1, float("inf")]:
        with pytest.raises(ValidationError):
            Arc.model_validate({**target.model_dump(), "returned_to_hand_t": invalid})


def test_a_matching_ball_falling_from_the_hold_keeps_the_original_drop(tmp_path):
    video = tmp_path / "slip.mp4"
    dets, _ = _finish(video, other="slip")
    original = run_offline(video, dets).session
    assert len(original.drops) == 1 and original.runs[-1].catches == 12
    assert run_offline(video, dets, recover_low_catches=True).session == original


@pytest.mark.parametrize("other", ["passing", "different", "boxes-only"])
def test_a_separate_descent_does_not_take_away_a_low_save(tmp_path, other):
    video = tmp_path / "save.mp4"
    dets, _ = _finish(video, other=other)
    original = run_offline(video, dets).session
    assert len(original.drops) == 1
    result = run_offline(video, dets, recover_low_catches=True).session
    assert result.meta["low_catch_recovered"] == original.drops[0].arc_id
    assert result.runs[-1].catches == 13 and not result.drops
    assert all(c in reported_catches(result) for c in reported_catches(original))


def test_a_pickup_after_reaching_the_supplied_floor_keeps_the_drop(tmp_path):
    video = tmp_path / "pickup.mp4"
    dets, _ = _finish(video, pause=.34)
    # At the bottom of the turn the ball rests on the floor, then the
    # juggler lifts it to the hand line and holds it until the video ends.
    floor = max(d.y for d in dets)
    uncalibrated = run_offline(video, dets, recover_low_catches=True).session
    assert uncalibrated.runs[-1].catches == 13 and not uncalibrated.drops
    baseline = run_offline(video, dets, check_floor_y=floor).session
    assert baseline.runs[-1].catches == 12 and len(baseline.drops) == 1
    checked = run_offline(video, dets, recover_low_catches=True, check_floor_y=floor).session
    assert checked == baseline

    # The same motion with a visible gap can be a low hold followed by
    # a lift. Rounding uncertainty must not consume a full row of clearance.
    below = (round(floor * 480) + 1) / 480
    clear = run_offline(video, dets, recover_low_catches=True, check_floor_y=below).session
    assert clear == uncalibrated


def test_low_save_just_above_the_floor_still_counts(tmp_path):
    video = tmp_path / "save.mp4"
    dets, _ = _finish(video)
    # The detector misses the lowest point. The video shows the center
    # changing direction a few pixels above the supplied floor.
    params = CascadeParams(g=2.2)
    speed = sqrt(params.v0**2 + 2 * params.g * .125)
    floor = params.hand_y + .125 + speed * .07 + 6 / 480
    saved = run_offline(video, dets, recover_low_catches=True).session
    assert not saved.drops and saved.runs[-1].catches == 13
    checked = run_offline(video, dets, recover_low_catches=True, check_floor_y=floor).session
    assert checked == saved


def test_boxes_without_confidence_do_not_stop_the_recheck(tmp_path):
    """The boxes show an earlier ball stop in the hand, which would move the time of its catch."""
    video = tmp_path / "finish.mp4"
    dets, _ = _finish(video)
    arc = analyze_detections(dets).arcs[3]
    end = round(arc.t_end * 30)
    held = [Detection(frame_idx=end + j, t=(end + j) / 30, x=arc.x_at(arc.t_end),
                      y=arc.y_at(arc.t_end) + .02 * j, w=14/640, h=14/480, confidence=0.)
            for j in (1, 2, 3)]
    expected = run_offline(video, dets, recover_low_catches=True).session
    result = run_offline(video, dets + held, recover_low_catches=True).session
    assert not result.drops and result.meta["low_catch_recovered"] == expected.meta["low_catch_recovered"]
    assert reported_catches(result) == reported_catches(expected)


@pytest.mark.parametrize("case", ["late-slip", "hidden", "clock", "default"])
def test_keep_loss_without_a_visible_save_through_the_end(tmp_path, case):
    video = tmp_path/"test.mp4"
    dets, _ = _finish(video, slip=case == "late-slip", hide=case == "hidden")
    if case == "clock":
        for d in dets:
            d.t += .01
    base = analyze_detections(dets)
    assert len(base.drops) == 1
    result = run_offline(video, dets, recover_low_catches=case != "default").session
    assert result.drops == base.drops and result.runs == base.runs
    assert reported_catches(result) == reported_catches(base)


@pytest.mark.parametrize("shift", [0., .08])
def test_cut_during_a_hold_cannot_prove_a_final_save(tmp_path, shift):
    video = tmp_path / "low-save.mp4"
    dets, contact = _finish(video, shift=shift)
    full = run_offline(video, dets, recover_low_catches=True).session
    assert "low_catch_recovered" in full.meta
    # Even an apparently settled hold can end in a slip after the cutoff.
    baseline = run_offline(video, dets, to_s=contact + 1.).session
    selected = run_offline(video, dets, recover_low_catches=True, to_s=contact + 1.).session
    assert baseline.drops
    assert selected == baseline


@pytest.mark.parametrize("case", ["clipped", "hidden", "late-slip"])
def test_low_turn_near_bottom_still_needs_a_complete_save(tmp_path, case):
    video = tmp_path / "edge.mp4"
    dets, _ = _finish(video, shift=.12 if case == "clipped" else .08,
                      hide=case == "hidden", slip=case == "late-slip")
    result = run_offline(video, dets, recover_low_catches=True).session
    assert result.drops and "low_catch_recovered" not in result.meta
    assert result == run_offline(video, dets).session


def test_follow_uses_visible_crop_origin_and_rejects_a_second_prop():
    from juggletrack.pipeline.low_catches import _follow

    frame = np.full((96, 96, 3), 170, np.uint8)
    color = (30, 40, 50)
    predicted = np.array([20., 19.])
    cv2.circle(frame, (12, 18), 7, color, -1)
    np.testing.assert_allclose(_follow(frame, predicted, 7, np.array(color)), [12, 18])
    cv2.circle(frame, (29, 18), 7, color, -1)
    assert _follow(frame, predicted, 7, np.array(color)) is None

def test_low_reception_before_the_last_throw_needs_both_options(tmp_path):
    video = tmp_path / "again.mp4"
    dets, contact = _finish(video, rethrow=True)
    base = run_offline(video, dets).session
    assert base.runs[-1].catches == 13 and not base.drops
    assert run_offline(video, dets, recover_low_catches=True).session == base
    assert run_offline(video, dets, check_floor_y=.98).session == base

    saved = run_offline(video, dets, recover_low_catches=True, check_floor_y=.98).session
    assert saved.runs[-1].catches == 14 and not saved.drops
    assert saved.runs[-1].end_t == base.runs[-1].end_t
    assert saved.runs[-1].event_rules == 3
    key = saved.meta["low_rethrow_recovered"]
    caught, = [c for c in reported_catches(saved) if c.arc_id == key]
    assert abs(caught.t - contact) < .14
    assert [c for c in reported_catches(saved) if c.arc_id != key] == reported_catches(base)
    incoming = next(a for a in saved.arcs if a.id == key)
    assert incoming.returned_to_hand_t >= saved.arcs[-1].apex_t()
    assert SessionResult.model_validate_json(saved.model_dump_json()) == saved


@pytest.mark.parametrize("case", ["floor", "slip", "pixels", "swap", "gap"])
def test_rethrow_alone_does_not_prove_control(tmp_path, case):
    video = tmp_path / "uncertain.mp4"
    dets, _ = _finish(video, rethrow=True, other=case, hide=case == "gap")
    floor = .875 if case == "floor" else .98
    original = run_offline(video, dets, check_floor_y=floor).session
    assert original.runs[-1].catches == 13
    result = run_offline(video, dets, check_floor_y=floor, recover_low_catches=True).session
    assert result == original
