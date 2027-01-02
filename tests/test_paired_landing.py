"""A second prop can vanish from the boxes even while plainly visible on the rise."""
from math import sqrt

import cv2
import numpy as np
import pytest

from juggletrack.analyze import _events_from_arcs
from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline.live import run_live
from juggletrack.pipeline.paired_landing import PairedLanding
from juggletrack.pipeline.realtime import RealtimeAnalyzer, RealtimeConfig, _CatchObservation
from juggletrack.types import Arc, CatchEvent, Detection


def _replay(monkeypatch, scene, *, mode="paired", fps=25, seconds=5, rounded=False, box=(.03, .053),
            pair=False):
    # At these rates the final flight borrows one point from the third
    # throw. The resulting fit is initially classified as a duplicate. The
    # boxes are those of a ball near the camera, which puts the last two
    # flights 1.4 widths apart. A second ball beside the first is optional.
    flights = [(.68, .2, .45), (1.18, .8, .45), (2., .5, .45), (2.13, .475, .396)]
    flights += [(.68, .3, .45)] * pair
    frames, boxes = [], []
    for i in range(seconds * fps):
        t = i / fps
        image = np.zeros((288, 480, 3), np.uint8)
        for j, (peak, cx, cy) in enumerate(flights):
            dt, half = t - peak, sqrt(2 * (.65 - cy))
            if dt < -half:
                continue
            x, y = cx + .1 * dt, cy + .5 * dt**2
            if dt <= half and not (j == 2 and t > 2.54 or j == 3 and t < 2.02):
                boxes.append(Detection(frame_idx=i, t=t, x=x, y=y, w=box[0], h=box[1], confidence=1.))
            if j == 3 and (scene == "absent" or (scene == "late" and t < 2.02)):
                continue
            color = (50, 195, 250) if j == 3 and scene != "reflection" else (110, 222, 105)
            if dt > half and not (j == 3 and scene == "fall"):
                x, y = cx + .1 * half - .12 * min(dt - half, .25), .65
            if j == 3 and dt > half and scene == "deflected":
                # A sideways brush, then an unbroken fall under gravity.
                elapsed = dt - half
                x = cx + .1 * half - .12 * elapsed
                y = .65 + .025 * elapsed + .5 * elapsed**2
            if j == 3 and dt > half and scene == "speck":
                image[187, 254] = color
            elif j != 3 or scene != "interrupted" or not 2.88 <= t <= 2.94:
                cv2.circle(image, (round(x * 480), round(y * 288)), 3, color, -1)
        frames.append(image)

    return _play(monkeypatch, frames, boxes, fps, mode, rounded)


def _play(monkeypatch, frames, boxes, fps, mode, rounded):
    class Capture:
        idx = -1

        def isOpened(self):
            return True

        def get(self, key):
            ms = self.idx * 1000 / fps
            return {cv2.CAP_PROP_FPS: fps, cv2.CAP_PROP_FRAME_COUNT: len(frames),
                    cv2.CAP_PROP_POS_MSEC: round(ms) if rounded else ms}.get(key, 0)

        def read(self):
            self.idx += 1
            return (True, frames[self.idx].copy()) if self.idx < len(frames) else (False, None)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: Capture())
    events = []
    run_live("pair.mp4", FakeDetector(boxes), config=RealtimeConfig(catch_matching=mode),
             display=False, catch_events=events)
    return events


@pytest.mark.parametrize("fps", [24, 25])
def test_extra_visible_throw_keeps_the_original_fits_and_confirmation_frames(monkeypatch, fps):
    original = _replay(monkeypatch, "held", mode="carry", fps=fps)
    paired = _replay(monkeypatch, "held", fps=fps)
    assert len(original) == 3
    assert original == paired[:3]
    assert len(paired) == 4
    assert paired[3]["evidence_source"] == "paired_landing"
    assert paired[3]["estimated_event_t"] == pytest.approx(2.84, abs=.04)


@pytest.mark.parametrize("scene", ["absent", "reflection", "late", "fall", "speck", "interrupted"])
def test_identical_boxes_without_a_separate_rise_and_hold_do_not_add_a_catch(monkeypatch, scene):
    assert len(_replay(monkeypatch, scene)) == 3


def test_an_earlier_double_throw_does_not_stop_the_check(monkeypatch):
    events = _replay(monkeypatch, "held", pair=True)
    assert len(events) == 5
    assert events[-1]["evidence_source"] == "paired_landing"


def test_a_flight_that_is_already_counted_is_not_added_again(monkeypatch):
    calls, recover = [], PairedLanding.recover

    def record(self, result, rejected):
        calls.append((self, result, rejected, recover(self, result, rejected)))
        return calls[-1][-1]

    monkeypatch.setattr(PairedLanding, "recover", record)
    _replay(monkeypatch, "held")
    (paired, result, rejected, flight), = [c for c in calls if c[-1] is not None]
    counted = _events_from_arcs([*result.arcs, flight.model_copy(update={"id": 99})], result.meta["t_last"],
                                paired.config.analyze, hand_line_override=result.hand_line_y)
    assert recover(paired, result, rejected) is not None
    assert recover(paired, counted, rejected) is None


@pytest.mark.parametrize("scene", ["held", "absent", "deflected"])
def test_small_boxes_count_two_flights_without_the_picture(monkeypatch, scene):
    """In boxes of the size of the drawn ball, the last two flights are 3 widths apart."""
    events = _replay(monkeypatch, scene, box=(.0146, .0243))
    assert len(events) == 4
    assert not any(e.get("evidence_source") == "paired_landing" for e in events)


def test_pixel_history_is_bounded_and_discarded_at_a_clock_or_shape_change():
    paired = PairedLanding(RealtimeConfig())
    frame = np.zeros((490, 490, 3), np.uint8)
    for i in range(200):
        paired.observe(frame, i / 60)
    assert sum(im.nbytes for _, im in paired.history) <= 32 * 1024**2
    paired.observe(frame, 0)
    assert len(paired.history) == 1
    paired.observe(frame[:100], .1)
    assert len(paired.history) == 1


def test_extra_confirmation_cannot_suppress_a_later_primary_landing():
    engine = RealtimeAnalyzer(RealtimeConfig(catch_matching="paired"))
    engine._run_start = .1
    engine._confirmed["catch"] = [2.6]
    fit = Arc(id=2, t_start=2.04, t_end=2.84, ay=.5, by=-.09, cy=.40005, bx=.1,
              cx=.466, n_points=21, rmse=0.)
    engine._check_last_landing(fit, .63)
    assert engine.current_streak == 2
    later = fit.model_copy(update={"id": 6, "cx": .511, "t_start": 2.165, "t_end": 2.965})
    event = CatchEvent(t=2.939, x=later.x_at(2.939), arc_id=6)
    other = _CatchObservation(event, later, .63, 114, 4.56)
    assert engine._confirm_flights("catch", [other], 3.) == [0]


@pytest.mark.parametrize("fps", [24, 25])
def test_refit_during_idle_does_not_repeat_the_recovered_landing(monkeypatch, fps):
    # The detached point ages out of the 8 s window around 9.4 s. Its
    # removal exposes the very flight already confirmed at streak close.
    events = _replay(monkeypatch, "held", fps=fps, seconds=11)
    assert len(events) == 4
    assert events[-1]["evidence_source"] == "paired_landing"
    assert events[-1]["state_t"] < 5


@pytest.mark.parametrize("fps", [24, 25])
def test_sideways_deflection_that_keeps_falling_is_not_a_save(monkeypatch, fps):
    assert len(_replay(monkeypatch, "deflected", fps=fps)) == 3


def test_replay_can_round_the_source_clock_to_milliseconds(monkeypatch):
    assert len(_replay(monkeypatch, "held", fps=24, rounded=True)) == 4


@pytest.mark.parametrize("throws, noise, seed, index, fps, short", [
    (60, .008, 831113, 53, 30, False),
    (18, .004, 642300, 11, 30, True),
    (18, .008, 753233, 11, 30, True),  # one measured center outside the residual limit
    (18, .004, 965500, 11, 50, False),  # two frames touching the bottom edge
])
def test_only_the_incoming_ball_falling_out_the_bottom_cancels_a_catch(
    monkeypatch, throws, noise, seed, index, fps, short,
):
    from juggletrack.sim import simulate_cascade

    sim = simulate_cascade(throws, fps=fps, noise=noise, seed=seed)
    contact = sim.catch_times[index]
    gap = int(contact * fps)
    # The detector misses one frame at the hand. With exactly these
    # boxes, either the incoming ball or a spare could be falling away.
    boxes = [d for d, ball in zip(sim.detections, sim.ball_ids, strict=True)
             if ball != 3 or d.frame_idx < gap]
    incoming = {d.frame_idx: (d.x, d.y) for d, ball in zip(sim.detections, sim.ball_ids, strict=True)
                if ball == 3 and gap - 13 <= d.frame_idx < gap}
    falling = {}
    radius = 6 if fps == 50 else 5
    last = gap + round(fps / 3)
    for i in range(gap + 1, last + 1):
        dt = i / fps - contact
        x, y = .41 + .38 * dt, .65 + .76 * dt + .97 * dt**2
        falling[i] = (x, y)
        if y <= 1:
            boxes.append(Detection(frame_idx=i, t=i / fps, x=x, y=y, w=.015, h=.015, confidence=.9))
    boxes.sort(key=lambda d: d.frame_idx)
    incoming[gap] = tuple((a + b) / 2 for a, b in zip(incoming[gap - 1], falling[gap + 1], strict=True))

    def replay(scene):
        blank = np.full((320, 480, 3), 220, np.uint8)
        if scene != "plain":
            blank[::12, ::12] = 120  # stationary detail to rule out camera motion
        frames = [blank] * (gap + 118)
        blue, pink = (220, 180, 40), (235, 70, 180)
        for i, (x, y) in (incoming | falling).items():
            if scene == "gap" and i == gap:
                continue
            image = frames[i] = blank.copy()
            spare = scene == "spare" and i in falling
            center = round(x * 480), round(y * 320)
            if scene == "speck" and i == gap - 2:
                # A single pixel at the detection belongs to a different
                # patch from the one that overlaps the incoming fit.
                image[int(y * 320), int(x * 480)] = blue
                center = (center[0] + 13, center[1])
            if scene in ("carry", "faint") and i in falling:
                shade = 198 if scene == "faint" else 98
                cv2.ellipse(image, (center[0] - 6, center[1] + 7), (12, 6), 0, 0, 360, (shade,) * 3, -1)
            if i == last and scene == "other":
                center = (center[0] + 20, center[1])
            if i == last and scene == "stopped":
                frames[i] = frames[i - 1]
                continue
            cv2.circle(image, center, radius, pink if spare else blue, -1)
            if spare:
                cv2.circle(image, (184, 208), 5, blue, -1)
            # A second ball beside the slip rises away from it. The same
            # colored patch moving down could be part of a glove.
            if scene in ("rise", "follow", "touch", "retract", "rise_with_hand") and i >= gap + 4:
                step = i - gap - 4
                if scene == "retract" and step >= 3:
                    continue
                sx = 191 - 2 * step
                sy = 234 - 4 * step
                if scene == "follow":
                    sy = 234 + 4 * step
                if scene == "touch":
                    sx += 10
                if scene == "rise_with_hand":
                    cv2.ellipse(image, (center[0] + 9, center[1] + 7), (6, 5), 0, 0, 360,
                                (198,) * 3, -1)
                cv2.circle(image, (sx, sy), 5, pink, -1)
        if scene == "glove":
            # The hand conceals the color on the first apparently clear frame.
            frame = frames[last + 1] = blank.copy()
            x = round(falling[last][0] * 480)
            cv2.ellipse(frame, (x, 322), (11, 9), 0, 0, 360, (198,) * 3, -1)
        if scene == "return":
            frames[last + 2] = frames[last - 1]
        return _play(monkeypatch, frames, boxes, fps, "paired", False)

    held = replay("spare")
    contact_events = [e for e in held if abs(e["estimated_event_t"] - contact) < .14]
    event, = contact_events
    assert (event["fit"]["t_end"] < event["estimated_event_t"]) == short
    for scene in ("gap", "return", "carry", "faint", "plain", "speck"):
        assert replay(scene) == held, scene
    if fps == 50:
        assert replay("other") == held
        assert replay("stopped") == held
        assert replay("glove") == held
        assert replay("retract") == held
        assert replay("follow") == held
        assert replay("touch") == held
        assert replay("rise_with_hand") == held
        assert replay("rise") == [e for e in held if e not in contact_events]
    assert replay("slip") == [e for e in held if e not in contact_events]


def test_measured_contact_can_join_a_slip_after_the_fitted_crossing(monkeypatch):
    from juggletrack.sim import simulate_cascade

    fps = 30
    scene = simulate_cascade(60, noise=.008, seed=916524)
    start = 348
    contact = round(scene.catch_times[26] * fps)
    end, = [p for p, ball in zip(scene.detections, scene.ball_ids, strict=True)
            if p.frame_idx == contact and ball == 3]
    image_count = 567 - start
    frames = [[] for _ in range(image_count)]
    boxes = []
    for p, ball in zip(scene.detections, scene.ball_ids, strict=True):
        i = p.frame_idx - start
        if 0 <= i < image_count:
            frames[i].append((p, ball))
            boxes.append(p.model_copy(update={"frame_idx": i, "t": i / fps}))

    def branch(step):
        # The brush occurs two thirds of a source frame after contact.
        pre = 2 / 90
        dt = step / fps - pre
        return (end.x + .17902212 * pre + .36 * dt,
                end.y + .95347291 * pre + pre**2 + .48 * dt + dt**2)

    for step in (1, 3, 5):
        i = contact + step - start
        x, y = branch(step)
        boxes.append(end.model_copy(update={"frame_idx": i, "t": i / fps, "x": x, "y": y}))
    boxes.sort(key=lambda p: p.frame_idx)

    def replay(kind):
        background = np.full((480, 640, 3), 212, np.uint8)
        background[::20, :] = 179
        background[:, ::24] = 179
        colors = ((0, 0, 0), (50, 210, 70), (60, 70, 230), (220, 180, 40), (235, 70, 180))
        images = []
        for i, props in enumerate(frames):
            image = background.copy()
            step = start + i - contact

            def draw(x, y, ball):
                cv2.circle(image, (round(x * 640), round(y * 480)), 8, colors[ball], -1)

            for p, ball in props:
                if step == 0 and ball == 3 and kind in ("absence", "nearby"):
                    if kind == "nearby":
                        # The displaced patch passes the distance gate, but
                        # its foreground does not contain the measured member.
                        cv2.circle(image, (round(p.x * 640) - 8, round(p.y * 480)),
                                   5, colors[ball], -1)
                    continue
                draw(p.x, p.y, 4 if step > 0 and ball == 3 else ball)
            if 0 < step <= 16 and kind != "hold":
                x, y = branch(step)
                if kind == "carry":
                    # A thin, low-contrast finger follows the ball out.
                    u, v = round(x * 640), round(y * 480)
                    cv2.line(image, (u - 19, v + 9), (u - 7, v - 3), (192, 192, 192), 2)
                draw(x, y, 4 if kind == "spare" else 3)
            if 0 < step < 8 and kind in ("hold", "spare"):
                draw(end.x, end.y, 3)
            if step == 0 and kind == "ambiguous":
                draw(end.x - .04, end.y, 3)
            images.append(image)
        return _play(monkeypatch, images, boxes, fps, "paired", False)

    held = replay("spare")
    observed_contact = (contact - start) / fps
    landing, = [event for event in held if abs(event["estimated_event_t"] - observed_contact) < .1]
    assert 0 < observed_contact - landing["estimated_event_t"] < 1 / fps
    assert observed_contact <= landing["fit"]["t_end"]
    assert replay("hold") == held
    assert replay("absence") == held
    assert replay("ambiguous") == held
    assert replay("nearby") == held
    assert replay("carry") == held
    assert replay("slip") == [event for event in held if event is not landing]
