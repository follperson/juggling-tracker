"""When the boxes stop at hand height, the picture can still show an escape."""
import cv2
import numpy as np
import pytest

from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline.live import run_live
from juggletrack.pipeline.realtime import RealtimeConfig
from juggletrack.types import Detection

_UPPER_EDGE = ("high-save", "turning-spare", "hidden-spare", "passing-spare")


def _practice(monkeypatch, scene, fps=30, mode="paired", mirror=False, *, faint=False):
    late = scene.startswith("late-side")
    contact_x = 400 if faint else 420
    if late:
        contact_x = 353
    clear_next = scene.startswith("clear-next")
    outward_speed = 350 if faint else 230
    if clear_next:
        outward_speed = 370
    boxes = []
    times = []
    pictures = []
    for i in range(6 * fps):
        t = i / fps
        if ((scene == "gap" and 2.51 < t < 2.61)
                or (scene == "late_gap" and 2.78 < t < 2.84)
                or (scene == "clear-next-late-gap" and i == 67)):
            continue
        image = np.full((360, 480, 3), 210, np.uint8)
        if faint:
            # The player and balls supply the only strong edges. The room
            # still has some detail away from the action.
            if scene not in ("blank", "icons"):
                for x in (68, 127, 351, 412):
                    for y in (48, 96, 267, 313):
                        cv2.circle(image, (x, y), 6, (195, 196, 203), -1)
        else:
            cv2.rectangle(image, (42, 50), (102, 97), (120, 100, 90), 4)
            cv2.rectangle(image, (180, 70), (256, 85), (65, 80, 120), 3)
        for j, end in enumerate((1., 1.5, 2., 2.5, 3., 3.5)):
            dt = t - end
            if dt < -.75 or (dt > 0 and (j != 3 or dt > (.7 if late else .4))):
                continue
            x = 420 + 230 * dt
            if faint and j == 3:
                # At 30 Hz the center goes from x=470 to x=482. The
                # clipped crescent still appears in the last picture.
                x = contact_x + (200 if dt <= 0 else outward_speed) * dt
            y = 184 + 490 * dt * (dt + .75)
            if j % 2 == 0:
                x = 480 - x
            if j == 5 and ((clear_next and scene != "clear-next-busy")
                           or (late and scene != "late-side-busy")):
                # Keep a later catch in the ledger, away from the exit band.
                x -= 65
            if dt <= 0:
                boxes.append(Detection(frame_idx=len(times), t=t, x=(479-x if mirror else x) / 480,
                                       y=y / 360, w=16 / 480, h=16 / 360))
            elif late:
                # The incoming arc falls below the picture at 0.34 s.
                # The ball is still visible after the hand slows it.
                y = 184 + 150 * dt + 490 * dt**2
                if scene == "late-side-stray" and i == 72:
                    # The next sliver is too low to be the same ball.
                    x, y = 484, 346
                if scene == "late-side-high" and i == 76:
                    # A delayed return is first visible well above the exit.
                    x, y = 439, 205
                if scene == "late-side-palm" and dt > .38:
                    cv2.circle(image, (451, 302), 10, (191, 193, 196), -1)
                    continue
                if scene == "late-side-return" and dt > .38:
                    # The save clears the narrow strip in a single frame.
                    x, y = 452, 289
                if scene == "late-side-save" and dt > .31:
                    x, y = contact_x + outward_speed * (.62 - dt), 278 - 220 * (dt - .31)
                if scene == "late-side-gap" and .27 < dt < .31:
                    continue
                if scene == "late-side-carry":
                    y = 184 + 320 * dt
            elif scene in ("braked", "uniform", "retrieved", "two"):
                # The hand redirects the prop toward the side. Only the
                # freely falling prop accelerates down under gravity.
                y = 184 + 250 * dt + 490 * dt**2
                if scene == "uniform":
                    y = 184 + 350 * dt
                if scene == "retrieved" and dt > .21:
                    x = contact_x + outward_speed * (.42 - dt)
                    y = 184 + 250 * .21 + 490 * .21**2 - 270 * (dt - .21)
                if scene == "two" and dt >= .15:
                    cv2.circle(image, (round(x), round(184 + 490 * dt * (dt + .75))),
                               8, (30, 30, 30), -1)
            elif scene == "pull_back" and dt > .21:
                x = contact_x + outward_speed * (.42 - dt)
                y = 184 + 490 * .21 * .96 - 270 * (dt - .21)
            elif scene == "edge_save" and dt > .24:
                x, y = 470, 305
                if dt > .30:
                    continue
            elif scene in ("pan_return", "icons"):
                x, y = contact_x, 184
                if dt > .30:
                    continue
            elif scene == "carry":
                x, y = 420 + 45 * np.sin(10 * dt), 184 + 54 * np.sin(8 * dt)
            elif scene == "save":
                x, y = contact_x, 184
            elif scene == "spare":
                cv2.circle(image, (400 if faint else 420, 184), 8, (30, 30, 30), -1)
            if scene != "missing" or dt <= 0:
                cv2.circle(image, (round(x), round(y)), 8, (30, 30, 30), -1)
        if scene in _UPPER_EDGE and 2.625 <= t <= 3.:
            # The ball at the edge may have come from inside the picture.
            # In the hidden case it disappears before the first ball exits.
            age = t - 2.875
            visible = scene == "turning-spare" or (scene == "hidden-spare" and i < 66)
            if age >= 0 or visible:
                outward = age < 0 or scene == "passing-spare"
                x = round(482 + (360 if outward else -360) * age)
                y = round(244 - 320 * max(age, 0.))
                cv2.circle(image, (x, y), 8, (30, 30, 30), -1)
            if scene == "passing-spare":
                # A different ball passes just above the outgoing one.
                point = round(440 + 360 * age), round(213 + 360 * age)
                cv2.circle(image, point, 8, (30, 30, 30), -1)
        if scene.startswith("crescent") and 161 <= i <= 168:
            # The arm covers faint detail in one corner. The nearby
            # spare and the falling ball remain visibly separate.
            image[250:325, 340:420] = 210
            if scene != "crescent-gap" or i != 162:
                x = 430 + 6 * max(0, i - 165)
                cv2.circle(image, (x, 260 + 5 * (i - 159)), 8, (35, 35, 35), -1)
            if scene == "crescent-pan" and i == 162:
                image[:150] = 210
            if scene == "crescent-hold" and i == 164:
                cv2.circle(image, (475, 294), 8, (35, 35, 35), -1)
            if scene == "crescent-palm" and i == 165:
                cv2.ellipse(image, (472, 304), (14, 9), 0, 0, 360, (195, 196, 203), -1)
            if scene == "crescent-two" and i == 165:
                cv2.circle(image, (454, 310), 6, (35, 35, 35), -1)
        # A save just outside the frame comes back after the strip clears.
        if scene in ("crescent-return", "crescent-high") and 172 <= i <= 178:
            start_y = 160 if scene == "crescent-high" else 322
            cv2.circle(image, (482 - 4 * (i - 172), start_y - 6 * (i - 172)), 8, (30, 30, 30), -1)
        # At 24 fps the border clears in a single frame. The nearby
        # ball keeps descending and leaves through the bottom.
        if clear_next and 63 <= i <= 73:
            image[250:325, 340:420] = 210
            spare = ((407, 221), (432, 246), (440, 272), (431, 282),
                     (437, 305), (446, 332), (452, 352))
            if (i < 63 + len(spare) and not (scene == "clear-next-gap" and i == 64)
                    and not (scene == "clear-next-occluded" and i >= 68)):
                center = (446, 295) if scene == "clear-next-reversal" and i == 68 else spare[i - 63]
                cv2.circle(image, center, 8, (30, 30, 30), -1)
            if scene == "clear-next-hold" and i == 66:
                cv2.circle(image, (477, 303), 8, (30, 30, 30), -1)
            if scene == "clear-next-split" and i >= 68:
                cv2.circle(image, (471, 306), 8, (30, 30, 30), -1)
            if scene == "clear-next-palm" and i == 66:
                cv2.ellipse(image, (473, 291), (7, 11), 0, 0, 360, (195, 196, 203), -1)
            if scene == "clear-next-return" and 68 <= i <= 70:
                cv2.circle(image, (478 - 11 * (i - 68), 252 - 4 * (i - 68)),
                           8, (30, 30, 30), -1)
        if scene == "clear-next-high" and 75 <= i <= 79:
            # The first visible position is already inward of the narrow edge strip.
            cv2.circle(image, (458 - 11 * (i - 75), 201 - 4 * (i - 75)),
                       8, (30, 30, 30), -1)
        # The falling ball clips the right border at frame 82. A second
        # ball approaches the same border from inside.
        if scene.startswith("neighbor") and 80 <= i <= 85:
            if not (scene == "neighbor-gap" and i == 81):
                x = 412 + 9 * (i - 80)
                if scene == "neighbor-close":
                    x = 427 + 6 * (i - 80)
                cv2.circle(image, (x, 275 + 8 * (i - 80)), 8, (35, 35, 35), -1)
            if scene == "neighbor-save" and i == 83:
                cv2.circle(image, (471, 304), 8, (30, 30, 30), -1)
            if scene == "neighbor-two" and i == 84:
                cv2.circle(image, (430, 323), 8, (30, 30, 30), -1)
            if scene == "neighbor-pan" and i == 83:
                image[:150] = 210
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
        if scene in ("pan_return", "icons") and 2.5 < t <= 2.8:
            dt = t - 2.5
            transform = np.float32([[1, 0, round(outward_speed * dt)],
                                    [0, 1, round(490 * dt * (dt + .75))]])
            image = cv2.warpAffine(image, transform, (480, 360), borderValue=(210, 210, 210))
        if scene == "icons":
            for x in (95, 388):
                for y in (60, 294):
                    cv2.circle(image, (x, y), 6, (195, 196, 203), -1)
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


@pytest.mark.parametrize("fps,mirror", [(24, False), (30, True), (60, False)])
def test_deflection_against_a_faint_background(monkeypatch, fps, mirror):
    prior, _ = _practice(monkeypatch, "fall", fps, "flight", mirror, faint=True)
    events, state = _practice(monkeypatch, "fall", fps, mirror=mirror, faint=True)
    assert len(prior) == 6
    assert events == prior[:3] + prior[4:]
    assert state.catches_total == 5
    assert state.drops_total == 0


@pytest.mark.parametrize("scene", ["blank", "spare", "gap", "pan_return", "icons", "edge_save"])
def test_ambiguous_deflection_keeps_the_catch(monkeypatch, scene):
    prior, _ = _practice(monkeypatch, scene, mode="flight", faint=True)
    events, state = _practice(monkeypatch, scene, faint=True)
    assert len(prior) == state.catches_total == 6
    assert events == prior


def test_save_that_reverses_above_the_point_of_exit(monkeypatch):
    prior, _ = _practice(monkeypatch, "pull_back", 24, "flight", faint=True)
    events, _ = _practice(monkeypatch, "pull_back", 24, faint=True)
    assert len(prior) == 6
    assert events == prior


@pytest.mark.parametrize("fps,mirror", [(24, False), (30, True), (60, False)])
def test_glancing_miss_can_slow_the_descent(monkeypatch, fps, mirror):
    original, prior = _practice(monkeypatch, "braked", fps, "flight", mirror, faint=True)
    events, state = _practice(monkeypatch, "braked", fps, mirror=mirror, faint=True)
    assert len(original) == 6
    assert events == original[:3] + original[4:]
    assert state.catches_total == 5
    assert state.throws_total == prior.throws_total
    assert state.drops_total == prior.drops_total == 0


@pytest.mark.parametrize("scene", ["uniform", "retrieved", "two"])
def test_deflection_needs_one_accelerating_ball_leaving_the_view(monkeypatch, scene):
    original, _ = _practice(monkeypatch, scene, mode="flight", faint=True)
    events, _ = _practice(monkeypatch, scene, faint=True)
    assert len(original) == 6
    assert events == original


@pytest.mark.parametrize("scene,mirror", [
    ("neighbor", False), ("neighbor", True), ("neighbor-gap", False),
    ("neighbor-save", False), ("neighbor-two", False), ("neighbor-close", False),
    ("neighbor-pan", False),
])
def test_only_an_independently_visible_neighbor_can_enter_the_exit_strip(monkeypatch, scene, mirror):
    original, prior = _practice(monkeypatch, scene, mode="flight", mirror=mirror, faint=True)
    events, state = _practice(monkeypatch, scene, mirror=mirror, faint=True)
    assert len(original) == 6
    expected = original[:3] + original[4:] if scene == "neighbor" else original
    assert events == expected
    assert state.catches_total == len(expected)
    assert state.throws_total == prior.throws_total
    assert state.drops_total == prior.drops_total == 0


@pytest.mark.parametrize("scene,mirror", [
    ("crescent", False), ("crescent", True), ("crescent-gap", False),
    ("crescent-pan", False), ("crescent-hold", False), ("crescent-two", False),
    ("crescent-palm", False),
    ("crescent-return", False), ("crescent-return", True), ("crescent-high", False),
])
def test_spare_beside_a_clipped_ball_at_high_frame_rate(monkeypatch, scene, mirror):
    prior, _ = _practice(monkeypatch, scene, 60, "flight", mirror, faint=True)
    events, state = _practice(monkeypatch, scene, 60, mirror=mirror, faint=True)
    assert len(prior) == 6
    expected = prior[:3] + prior[4:] if scene == "crescent" else prior
    assert events == expected
    assert state.catches_total == len(expected)
    assert state.drops_total == 0


@pytest.mark.parametrize("scene", _UPPER_EDGE)
@pytest.mark.parametrize("mirror", [False, True])
def test_return_above_a_clear_exit(monkeypatch, scene, mirror):
    prior, _ = _practice(monkeypatch, scene, 24, "flight", mirror)
    events, state = _practice(monkeypatch, scene, 24, mirror=mirror)
    assert len(prior) == 6
    expected = prior if scene == "high-save" else prior[:3] + prior[4:]
    assert events == expected
    assert state.catches_total == len(expected)
    assert state.drops_total == 0


@pytest.mark.parametrize("scene,mirror", [
    ("clear-next", False), ("clear-next", True), ("clear-next-gap", False),
    ("clear-next-hold", False), ("clear-next-split", False),
    ("clear-next-palm", False), ("clear-next-return", True), ("clear-next-high", False),
    ("clear-next-busy", False), ("clear-next-occluded", False),
    ("clear-next-reversal", True), ("clear-next-late-gap", False),
])
def test_side_exit_with_a_spare_when_the_next_frame_has_no_crescent(monkeypatch, scene, mirror):
    prior, _ = _practice(monkeypatch, scene, 24, "flight", mirror, faint=True)
    events, state = _practice(monkeypatch, scene, 24, mirror=mirror, faint=True)
    assert len(prior) == 6
    expected = prior[:3] + prior[4:] if scene == "clear-next" else prior
    assert events == expected
    assert state.catches_total == len(expected)
    assert state.drops_total == 0


@pytest.mark.parametrize("scene", [
    "late-side", "late-side-save", "late-side-return", "late-side-gap",
    "late-side-carry", "late-side-busy", "late-side-palm", "late-side-stray", "late-side-high",
])
@pytest.mark.parametrize("mirror", [False, True])
def test_glancing_fall_outlasts_the_original_forecast(monkeypatch, scene, mirror):
    original, prior = _practice(monkeypatch, scene, 25, "flight", mirror, faint=True)
    events, state = _practice(monkeypatch, scene, 25, mirror=mirror, faint=True)
    assert len(original) == 6
    assert events == (original[:3] + original[4:] if scene == "late-side" else original)
    assert state.throws_total == prior.throws_total
    assert state.drops_total == prior.drops_total == 0
