"""When the boxes stop at hand height, the picture can still show an escape."""
import cv2
import numpy as np
import pytest

from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline.live import run_live
from juggletrack.pipeline.realtime import RealtimeConfig
from juggletrack.types import Detection


def _practice(monkeypatch, scene, fps=30, mode="paired", mirror=False):
    boxes = []
    times = []
    pictures = []
    for i in range(6 * fps):
        t = i / fps
        if ((scene == "gap" and 2.51 < t < 2.61)
                or (scene == "late_gap" and 2.78 < t < 2.84)):
            continue
        image = np.full((360, 480, 3), 210, np.uint8)
        cv2.rectangle(image, (42, 50), (102, 97), (120, 100, 90), 4)
        cv2.rectangle(image, (180, 70), (256, 85), (65, 80, 120), 3)
        for j, end in enumerate((1., 1.5, 2., 2.5, 3., 3.5)):
            dt = t - end
            if dt < -.75 or (dt > 0 and (j != 3 or dt > .4)):
                continue
            x = 420 + 230 * dt
            y = 184 + 490 * dt * (dt + .75)
            if j % 2 == 0:
                x = 480 - x
            if dt <= 0:
                boxes.append(Detection(frame_idx=len(times), t=t, x=(479-x if mirror else x) / 480,
                                       y=y / 360, w=16 / 480, h=16 / 360))
            elif scene == "edge_save" and dt > .24:
                x, y = 470, 305
                if dt > .30:
                    continue
            elif scene == "pan_return":
                x, y = 420, 184
                if dt > .30:
                    continue
            elif scene == "carry":
                x, y = 420 + 45 * np.sin(10 * dt), 184 + 54 * np.sin(8 * dt)
            elif scene == "save":
                x, y = 420, 184
            elif scene == "spare":
                cv2.circle(image, (420, 184), 8, (30, 30, 30), -1)
            if scene != "missing" or dt <= 0:
                cv2.circle(image, (round(x), round(y)), 8, (30, 30, 30), -1)
        if scene == "pan" and t > 2.5:
            image[:, 40:] = 210
        if scene == "pan":
            # A stationary overlay survives the movement of the scene.
            image[::4, :40] = 0
        # The dark ball and the visible hand stay by the edge for two frames
        # after the first clipped sighting, then the player retracts them.
        if scene == "edge_save" and 2.73 <= t < 2.81:
            cv2.rectangle(image, (462, 309), (479, 325), (100, 140, 180), -1)
        # The ball was caught and held still in scene coordinates. Camera
        # motion makes it look like the expected descent and side exit. The
        # fixed scene anchors come back when the camera returns to its start.
        if scene == "pan_return" and 2.5 < t <= 2.8:
            dt = t - 2.5
            transform = np.float32([[1, 0, round(230 * dt)],
                                    [0, 1, round(490 * dt * (dt + .75))]])
            image = cv2.warpAffine(image, transform, (480, 360), borderValue=(210, 210, 210))
        pictures.append(cv2.flip(image, 1) if mirror else image)
        times.append(t)

    class Capture:
        idx = -1

        def isOpened(self):
            return True

        def get(self, key):
            return {cv2.CAP_PROP_FPS: fps, cv2.CAP_PROP_FRAME_COUNT: len(times),
                    cv2.CAP_PROP_POS_MSEC: times[min(self.idx, len(times) - 1)] * 1000}.get(key, 0)

        def read(self):
            self.idx += 1
            return (True, pictures[self.idx]) if self.idx < len(times) else (False, None)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: Capture())
    events = []
    state, _ = run_live("practice.mp4", FakeDetector(boxes), config=RealtimeConfig(catch_matching=mode),
                        display=False, catch_events=events)
    return events, state


@pytest.mark.parametrize("fps,mirror", [(24, False), (30, True), (60, False)])
def test_paired_removes_only_the_ball_seen_falling_out_the_side(monkeypatch, fps, mirror):
    original, prior = _practice(monkeypatch, "fall", fps, "flight", mirror)
    held, _ = _practice(monkeypatch, "save", fps, mirror=mirror)
    events, state = _practice(monkeypatch, "fall", fps, mirror=mirror)
    assert len(original) == 6 and original == held
    assert original[3]["estimated_event_t"] == pytest.approx(2.5, abs=.03)
    assert events == original[:3] + original[4:]
    assert state.catches_total == 5
    assert state.throws_total == prior.throws_total
    assert state.drops_total == prior.drops_total == 0


@pytest.mark.parametrize("scene", [
    "carry", "spare", "gap", "late_gap", "pan", "missing", "edge_save", "pan_return",
])
def test_uncertain_outcome_leaves_the_original_reception(monkeypatch, scene):
    events, state = _practice(monkeypatch, scene)
    assert len(events) == state.catches_total == 6
    assert events[3]["estimated_event_t"] == pytest.approx(2.5, abs=.03)
