import json
import sys
from itertools import chain, repeat
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline import live
from juggletrack.pipeline.framing import FramingCheck, LeavingThrows
from juggletrack.sim import CascadeParams, simulate_cascade
from juggletrack.types import Detection


@pytest.fixture(autouse=True)
def leave_the_screen_alone(monkeypatch):
    monkeypatch.setattr(live, "_keep_screen_on", lambda: None)


@pytest.mark.parametrize("edge,cue", [("top", "Step back"), ("bottom", "Step back"),
                                      ("left", "Step back"), ("right", "Step back")])
@pytest.mark.parametrize("fps", [15, 30, 60])
def test_repeated_edge_exits(edge, cue, fps):
    check = FramingCheck()
    for throw in range(2):
        for i in range(4):
            d = (3.5 - i) / fps
            x, y = {"top": (.5, d), "left": (d, .5), "right": (1-d, .5),
                    "bottom": (.5, 1-d)}[edge]
            t = throw + i / fps
            assert "Inconclusive" in check.feed(t, [Detection(frame_idx=i, t=t, x=x, y=y)])
        hint = check.feed(throw + 4 / fps, [])
        assert hint.startswith(cue if throw else "Inconclusive")
    assert "Inconclusive" in check.feed(6, [])


@pytest.mark.parametrize("path", [
    [.15, .09, .04, .02, .05, .08, .12],
    [.02] * 8,
    [.12, .08, None, .02],
])
def test_turnaround_idle_or_sparse_observations(path):
    check = FramingCheck()
    for i, y in enumerate((path + [None]) * 5):
        points = [] if y is None else [Detection(frame_idx=i, t=i/30, x=.5, y=y)]
        assert "Inconclusive" in check.feed(i/30, points)


@pytest.mark.parametrize("shape", [(360, 640), (640, 360)])
@pytest.mark.parametrize("missed", ["turn", "gone", "partial", "stationary", "distractor", "flash"])
def test_lost_detection_at_the_top_of_a_warmup_throw(shape, missed):
    import cv2

    check = FramingCheck()
    h, w = shape
    frame = np.empty((h, w, 3), np.uint8)
    # Reuse the camera buffer. A faint ball is visible even when the
    # detector loses it on the first sample after the apex.
    for throw in range(2):
        for i in range(6):
            frame.fill(80)
            t = throw + i / 30
            x, y = w // 2, round(h * (3.5 - i) / 30)
            points = []
            if i < 4:
                points.append(Detection(frame_idx=i, t=t, x=.5, y=y / h, w=8 / w, h=8 / h))
            else:
                y = round(h * .5 / 30)
                if missed in ("turn", "flash"):
                    y += 2 if i == 4 else 6
                elif missed == "partial":
                    y = 1
            if missed == "distractor":
                cv2.circle(frame, (x, round(h * .5 / 30) + 7), 4, (79,) * 3, -1)
            visible = missed in ("turn", "stationary", "partial") or (missed == "flash" and i == 4)
            if points or visible:
                cv2.circle(frame, (x, y), 4, (79,) * 3, -1)
            hint = check.preview(frame, t, points)
            if throw and i == 4:
                # A possible return gets one more frame to show continued descent.
                pending = missed in ("turn", "flash")
                assert hint.startswith("Inconclusive" if pending else "Step back")
        assert hint.startswith("Step back" if throw and missed != "turn" else "Inconclusive")


@pytest.mark.parametrize("step", [-2, 0, 2])
@pytest.mark.parametrize("case", ["turn", "clip", "gap", "level", "flash"])
def test_warmup_follows_a_visible_ball_through_the_apex(step, case):
    import cv2

    check = FramingCheck()
    frame = np.empty((360, 640, 3), np.uint8)
    for throw in range(2):
        hints = []
        # The last box precedes the apex. The next views show the
        # turn, the top being cut off, or a skipped stretch of video.
        rows = {
            "turn": [94, 64, 40, 22, 11, 6, 8, 16],
            "clip": [104, 68, 40, 20, 7, 1, 3, 13],
            "gap": [104, 68, 40, 20, 7, 8, 23, 48],
            "level": [56, 37, 21, 10, 12, 12, 12, 13],
            "flash": [56, 37, 21, 10, 12, 12, -9, -9],
        }[case]
        for i, y in enumerate(rows):
            t = throw + i * .04
            if case == "gap" and i >= 5:
                t += .064  # a 104 ms jump across a clipped peak
            x = 320 + i * step
            frame.fill(76)
            cv2.circle(frame, (x, y), 4, (93,) * 3, -1)
            points = [Detection(frame_idx=i, t=t, x=x/640, y=y/360)] if i < 4 else []
            hints.append(check.preview(frame, t, points).startswith("Step back"))
        if not throw or case == "turn" or (case == "level" and step):
            assert not any(hints)
        else:
            # If a possible return vanishes, warn when it vanishes.
            assert hints.index(True) <= (6 if case == "flash" and step else 5)


@pytest.mark.parametrize("shape", [(360, 640), (640, 360)])
@pytest.mark.parametrize("case", ["turn", "clip", "gone", "moving", "stationary"])
def test_warmup_turn_next_to_a_matching_light(shape, case):
    import cv2

    check = FramingCheck()
    h, w = shape
    frame = np.empty((h, w, 3), np.uint8)
    for throw in range(2):
        hints = []
        ys = [94, 64, 40, 22, 11, 6, 8, 16]
        if case == "clip":
            # On the first missing box the ball is still fully visible,
            # but the last two steps already predict a clipped peak.
            ys = [104, 68, 40, 20, 7, 1, 3, 13]
        if case == "gone":
            ys[4:] = [-6] * 4
        for i, y in enumerate(ys):
            frame.fill(76)
            x, t = w // 2, throw + i * .04
            color = (93,) * 3
            # An unrelated mark even touches the top of the picture.
            cv2.rectangle(frame, (x - 24, 0), (x - 20, 15), color, -1)
            offset = i if case == "moving" else 0
            cv2.circle(frame, (x + 18 + offset, 14), 4, color, -1)
            if case == "stationary" and i >= 3:
                # A second moving object cannot take over a stationary box.
                cv2.circle(frame, (x, 22), 4, color, -1)
                x += 10
            cv2.circle(frame, (x, y), 4, color, -1)
            points = [Detection(frame_idx=i, t=t, x=.5, y=y/h)] if i < 4 else []
            hints.append(check.preview(frame, t, points).startswith("Step back"))
        if not throw or case == "turn":
            assert not any(hints)
        else:
            assert hints.index(True) == 4


@pytest.mark.parametrize("case", ["turn", "clip", "gap", "edge"])
def test_warmup_tracks_the_throw_beside_an_independently_moving_shape(case):
    import cv2

    check = FramingCheck()
    frame = np.empty((360, 640, 3), np.uint8)
    ys = [94, 64, 40, 22, 11, 6, 8, 16]
    if case == "clip":
        ys = [104, 68, 40, 20, 7, 1, 3, 13]
    for throw in range(2):
        hints = []
        for i, y in enumerate(ys):
            t = throw + i / 24
            if case == "gap" and i >= 4:
                t += .08
            frame.fill(114)
            # The second shape moves too. Keep the warning if it reaches
            # the top, or if a missing frame could conceal a clipped peak.
            cv2.circle(frame, (341 + i, 3 if case == "edge" else 13), 5, (134,) * 3, -1)
            x = 320 + (i - 3) * (-2 if throw else 2)
            cv2.circle(frame, (x, y), 4, (134,) * 3, -1, cv2.LINE_AA)
            points = [Detection(frame_idx=i, t=t, x=x/640, y=y/360,
                                w=8/640, h=8/360)] if i < 4 else []
            hints.append(check.preview(frame, t, points).startswith("Step back"))
        if not throw or case == "turn":
            assert not any(hints)
        else:
            assert hints.index(True) == 4


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("case", ["enter", "leave", "behind", "top", "inside", "clip"])
def test_clear_toss_after_one_exit_beside_a_moving_object(case, side):
    import cv2

    check = FramingCheck()
    frame = np.empty((640, 360, 3), np.uint8)
    ink = (134,) * 3
    for throw in range(2):
        # The first toss goes out of the picture. Only the second can
        # tell us whether the juggler needs to adjust the camera.
        peak = -7 if not throw else 1 if case == "clip" else 7
        hints = []
        for k in range(-3, 6):
            frame.fill(114)
            t = throw + (k + 3) / 24
            x = 180 - side * round(100 * k / 24)
            y = peak + round(.5 * 640 * 5.5 * ((k - 2.25) / 24)**2)
            # The local crop extends 36 pixels on either side of x=180.
            offset = 42 - k
            if case == "leave":
                offset = 41 + k
            elif case == "behind":
                offset = 12 + k
            elif case == "inside":
                offset = 24 if k > 0 else 43
            cv2.circle(frame, (180 + side * offset, 4 if case == "top" else 13), 5, ink, -1)
            cv2.circle(frame, (x, y), 4, ink, -1, cv2.LINE_AA)
            boxes = [Detection(frame_idx=throw*9+k+3, t=t, x=x/360, y=y/640,
                               w=8/360, h=8/640)] if k <= 0 else []
            hints.append(check.preview(frame, t, boxes).startswith("Step back"))
        if throw and case in ("top", "inside", "clip"):
            assert hints.index(True) == 4
        else:
            assert not any(hints)


@pytest.mark.parametrize("diameter", [10, 16])
def test_warmup_clipped_rim_beside_a_shape_at_the_crop_edge(diameter):
    import cv2

    # The upper rim crosses the picture boundary. Only the inner disk
    # shares the center color, and the box may cover just that disk.
    check = FramingCheck()
    ink = (125, 171, 154)
    for throw in range(2):
        hints = []
        for i, y in enumerate([98, 68, 43, 25, 13, 7, 8, 15, 28]):
            frame = np.full((720, 960, 3), (80, 84, 91), np.uint8)
            x = 480 + round((i - 4) * 4.8)
            t = throw + i / 29.97
            cv2.circle(frame, (x, y), 8, (160, 97, 126), -1, cv2.LINE_AA)
            cv2.circle(frame, (x, y), 5, ink, -1, cv2.LINE_AA)
            cv2.circle(frame, (401 if i == 5 else 399, 21), 8, ink, -1)
            boxes = [Detection(frame_idx=throw*9+i, t=t, x=x/960, y=y/720,
                               w=diameter/960, h=diameter/720)] if i <= 4 else []
            hints.append(check.preview(frame, t, boxes).startswith("Step back"))
        if throw:
            assert hints.index(True) == 5
        else:
            assert not any(hints)


def test_faint_outer_rim_above_an_undersized_box():
    import cv2

    # A bright center offset by one pixel can fit the box perfectly
    # even when the faint rim crosses the top on the next frame.
    check = FramingCheck()
    ink = (125, 171, 154)
    for throw in range(2):
        hints = []
        for k in range(-4, 9):
            frame = np.full((720, 960, 3), (80, 84, 91), np.uint8)
            x, y = round(480 + 2.41*k), round(14 - .92 + 1.42 * (k - 1.59)**2)
            t = throw + (k + 4) / 48
            cv2.circle(frame, (x, y), 14, (95, 99, 106), -1, cv2.LINE_AA)
            cv2.circle(frame, (x, y+1), 13, ink, -1, cv2.LINE_AA)
            cv2.circle(frame, (395 if k == 1 else 393, 26), 14, ink, -1)
            boxes = [Detection(frame_idx=throw*13+k+4, t=t, x=x/960, y=y/720,
                               w=26/960, h=26/720)] if k <= 0 else []
            hints.append(check.preview(frame, t, boxes).startswith("Step back"))
        if throw:
            assert hints.index(True) == 5
        else:
            assert not any(hints)


@pytest.mark.parametrize("obscured,rim", [
    (None, None), (-3, None), (-1, None), (None, "strip"), (None, "shaded"),
])
def test_warmup_uses_visible_outlines_beside_a_moving_object(obscured, rim):
    import cv2

    # At 24 fps the first two centers round in opposite directions.
    # The first and third outlines together can confirm the ball fits.
    # Reuse the camera buffer so those outlines must survive the next read.
    check = FramingCheck()
    frame = np.empty((360, 640, 3), np.uint8)
    ink = (134,) * 3
    background = np.full_like(frame, 114)
    if rim == "shaded":
        # A smooth lighting gradient can disguise a faint rim even
        # when we compare it to both sides at the same height.
        rows, cols = np.indices(frame.shape[:2])
        wall = 114 + np.clip(.15 * (cols - 334), -15, 15) + 2 * np.cos(rows * 2 * np.pi / 22)
        background[:] = np.round(wall)[:, :, None]
    for throw in range(2):
        for k in range(-7, 8):
            t = throw + (k + 7) / 24
            offset = (k - 2.25) / 24
            x = 320 - round(100 * offset)
            y = (6 if rim == "shaded" else 7) + round(990 * offset**2)
            frame[:] = background
            if rim == "shaded":
                cv2.circle(frame, (x, y), 7, (116,) * 3, -1, cv2.LINE_AA)
            elif rim == "strip":
                # The bright core fits, but its dim rim covers a light
                # strip at the top and blends into the average background.
                frame[0], frame[1], frame[2] = 121, 119, 116
                cv2.circle(frame, (x, y), 9, (116,) * 3, -1, cv2.LINE_AA)
            cv2.circle(frame, (341 + k, 13), 5, ink, -1)
            if k != obscured:
                cv2.circle(frame, (x, y), 4, ink, -1, cv2.LINE_AA)
            boxes = [Detection(frame_idx=throw*15+k+7, t=t, x=x/640, y=y/360,
                               w=8/640, h=8/360)] if k <= 0 else []
            hint = check.preview(frame, t, boxes)
            warn = (rim or obscured is not None) and throw and k > 0
            assert hint.startswith("Step back" if warn else "Inconclusive")


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("case", [
    "clear", "one high", "both high", "gone", "gap", "edge", "extra",
    "rim", "exposure", "strip", "speck",
])
def test_moving_neighbor_passes_the_previous_position_of_a_toss(direction, case):
    import cv2

    check = FramingCheck()
    frame = np.empty((360, 640, 3), np.uint8)
    ink = (145,) * 3
    for throw in range(2):
        high = case == "both high" or (case == "one high" and throw == 1)
        # The neighbor touches the ball's earlier outline in a combined
        # picture. They stay separate in every individual picture.
        hints = []
        for k in range(-7, 9):
            t = throw + (k + 7) / 30
            if case == "gap" and k >= 2:
                t += .1
            x = 320 + direction * 3 * k
            y = round((1.1 if high else 8.2) + 1.42 * (k - 1.5)**2)
            frame.fill(119)
            if case == "extra":
                cv2.circle(frame, (348 + round(.8 * k), 23), 2, ink, -1)
            if case in ("rim", "exposure", "strip", "speck"):
                # The bright core fits but the faint rim obscures a
                # light strip at the top. Exposure can mask the change.
                frame[0] = 125
                if case == "strip":
                    frame[0], frame[1] = 121, 125
                if case == "speck":
                    frame[1:5] = 121
                    if k > 0:
                        frame[0, 320 - direction * 30] = 121
                cv2.circle(frame, (x, y), 10, (121,) * 3, -1)
            other_x = 320 + direction * round(-11 + .8 * k)
            other_y = 3 if case == "edge" else round(14.7 + .4 * k)
            cv2.circle(frame, (other_x, other_y), 4, ink, -1, cv2.LINE_AA)
            if case != "gone" or k < 2:
                cv2.circle(frame, (x, y), 4, ink, -1, cv2.LINE_AA)
            if case == "exposure" and k > 0:
                frame += 4
            boxes = [Detection(frame_idx=throw * 16 + k + 7, t=t, x=x/640, y=y/360,
                               w=8/640, h=8/360)] if k <= 0 else []
            if check.preview(frame, t, boxes).startswith("Step back"):
                hints.append(k)
        if not throw or case in ("clear", "one high", "extra"):
            assert not hints
        else:
            assert hints[0] == (1 if case in ("both high", "edge") else 2)


def test_trailing_shape_cannot_hide_a_faint_rim_at_the_top():
    import cv2

    # Only the bright core is detected. On the first missed frame
    # the outer rim reaches the top, before the neighbor moves closer.
    check = FramingCheck()
    ink = (151, 155, 159)
    for throw in range(2):
        hints = []
        for i, y in enumerate([50, 32, 19, 9, 5, 6, 11, 20]):
            t = throw + i / 24
            x = 202 + 2 * i
            frame = np.full((240, 384, 3), 116, np.uint8)
            cv2.circle(frame, (x, y), 5, (120, 121, 122), -1)
            cv2.circle(frame, (x, y), 4, ink, -1)
            # Half-pixel positions for the faster object catching up.
            other_y = [22, 22, 22, 22, 23, 24, 26, 28][i]
            cv2.circle(frame, (352 + 9 * i, other_y), 10, ink, -1, shift=1)
            boxes = [Detection(frame_idx=throw * 8 + i, t=t, x=x/384, y=y/240,
                               w=8/384, h=8/240)] if i < 4 else []
            if check.preview(frame, t, boxes).startswith("Step back"):
                hints.append(i)
        assert hints == ([5, 6, 7] if throw else [])


@pytest.mark.parametrize("case", ["clear", "missing", "different path", "clip", "wrong box"])
def test_ball_touches_neighbor_at_one_pixel_corner(case):
    import cv2

    check = FramingCheck()
    frame = np.empty((360, 640, 3), np.uint8)
    for throw in range(2):
        for k in range(-8, 9):
            t = throw + (k + 8) / 30
            x = 320 - round(100 * (k - 2.25) / 30)
            y = 7 + round(990 * ((k - 2.25) / 30)**2)
            if case in ("clip", "wrong box"):
                # This throw clips the top. One unrelated observation
                # three pixels lower makes its peak look safe.
                y = 4 + round(0.76 * k**2 - 5.48 * k + 9.23)
                if case == "wrong box" and k == -4:
                    y += 3
            if case == "different path" and k == -5:
                x -= 12
            frame.fill(114)
            cv2.circle(frame, (341 + k, 13), 5, (134,) * 3, -1)
            if case != "missing" or k != -5:
                cv2.circle(frame, (x, y), 4, (134,) * 3, -1, cv2.LINE_AA)
            boxes = [Detection(frame_idx=throw * 17 + k + 8, t=t, x=x/640, y=y/360,
                               w=8/640, h=8/360)] if k <= 0 else []
            hint = check.preview(frame, t, boxes)
            warn = case != "clear" and throw and k > 0
            assert hint.startswith("Step back" if warn else "Inconclusive")


def test_biased_early_boxes_do_not_delay_a_clipped_throw():
    import cv2

    # The early detector centers alone suggest clearance. The pixels
    # disagree and the top of the ball crosses the border two frames later.
    check = FramingCheck()
    tops = [33, 23, 14, 7, 3, 0, -1, 1, 4, 9, 16]
    bias = [1.7, .34, -.88, -.26]
    for throw in range(2):
        for i, top in enumerate(tops):
            t = throw + i / 30
            x = 320 - round(100 * (i - 5.87) / 30)
            frame = np.full((360, 640, 3), 114, np.uint8)
            cv2.circle(frame, (338 + i, 13), 5, (134,) * 3, -1)
            cv2.circle(frame, (x, top + 4), 4, (134,) * 3, -1, cv2.LINE_AA)
            boxes = [Detection(frame_idx=throw*len(tops)+i, t=t, x=x/640,
                               y=(top+4+bias[i])/360, w=8/640, h=8/360)] if i < 4 else []
            hint = check.preview(frame, t, boxes)
            assert hint.startswith("Step back" if throw and i >= 4 else "Inconclusive")



@pytest.mark.parametrize("peak,skip,expected", [(4, False, False), (-1, False, True), (4, True, True)])
def test_uneven_warmup_beside_a_moving_object(peak, skip, expected):
    import cv2

    # Two earlier frames are missing, as is the frame nearest the peak.
    # For the clipped throw the sampled tops are still 1 and 3 pixels
    # inside the picture. Rounding makes the last three look safe.
    h, w = 480, 640
    check = FramingCheck()
    for throw in range(2):
        for k in (-5, -3, -1, 0, 1, 2, 4):
            if skip and k == 1:
                continue
            t = throw + (k + 5) / 24
            y = 8 + peak + round(2.6 * (k - 2.8)**2)
            assert y > 8
            frame = np.full((h, w, 3), 80, np.uint8)
            cv2.circle(frame, (320, y), 8, (140,) * 3, -1)
            cv2.circle(frame, (352 + k, 23), 5, (140,) * 3, -1)
            boxes = [Detection(frame_idx=k+5, t=t, x=.5, y=y/h,
                               w=16/w, h=16/h)] if k <= 0 else []
            hint = check.preview(frame, t, boxes)
            assert hint.startswith("Step back" if throw and k > 0 and expected else "Inconclusive")



@pytest.mark.parametrize("fps,radius,frames,heights", [
    (12, 10, [0, 1, 2, 3, 4, 5], [140, 75, 32, 11, 12, 35]),
    (15, 8, [0, 1, 2, 3, 5, 6], [96, 55, 26, 9, 11, 30]),
    (15, 16, [0, 1, 2, 3, 4, 5, 6], [253, 158, 87, 40, 17, 18, 43]),
    (30, 22, [0, 2, 4, 5, 6, 7, 9, 10], [269, 159, 81, 54, 35, 24, 26, 39]),
])
def test_moving_neighbor_cannot_hide_a_clip_between_sightings(fps, radius, frames, heights):
    import cv2

    # Each parabola cuts the ball off between two visible samples.
    # The camera can skip the highest point even at a steady cadence.
    h, w = (800, 900) if radius == 22 else (480, 640)
    check = FramingCheck()
    for throw in range(2):
        for i, (idx, y) in enumerate(zip(frames, heights)):
            t = throw + idx / fps
            frame = np.full((h, w, 3), 114, np.uint8)
            # In one case the light only moves after the ball reappears.
            shift = int(i >= 5) if radius == 8 else i - 3
            x = w // 2 + max(24, 2 * radius + 12) + shift
            cv2.circle(frame, (x, 14), 5, (134,) * 3, -1)
            cv2.circle(frame, (w // 2, y), radius, (134,) * 3, -1, cv2.LINE_AA)
            points = [Detection(frame_idx=idx, t=t, x=.5, y=y/h,
                                w=2*radius/w, h=2*radius/h)] if i < 4 else []
            hint = check.preview(frame, t, points)
        assert hint.startswith("Step back" if throw else "Inconclusive")


@pytest.mark.parametrize("shape", [(360, 640), (640, 360)])
@pytest.mark.parametrize("case", ["clip", "clear", "static", "gap", "hidden"])
def test_slow_rise_reaches_the_top_during_warmup(shape, case):
    import cv2

    h, w = shape
    frame = np.empty((h, w, 3), np.uint8)
    check = FramingCheck()
    # At 60 fps the center travels too slowly to infer an exit. The
    # silhouette reaches the top before the last detection disappears.
    for throw in range(2):
        for i, y in enumerate((9, 6, 4, 2, 1)):
            frame.fill(70)
            t = throw + i / 60
            x = w // 2 + (i - 3) * 2
            if case == "clear":
                y += 4
            if case == "static":
                # A false track on a stationary spot, with a separate flash.
                cv2.circle(frame, (w // 2, 2), 4, (90,) * 3, -1)
                if i == 4:
                    cv2.circle(frame, (x + 18, 1), 4, (90,) * 3, -1)
            elif i < 4 or case != "hidden":
                cv2.circle(frame, (x, y), 4, (90,) * 3, -1)
            if i == 4 and case == "gap":
                t += .08
            points = [Detection(frame_idx=i, t=t, x=x/w, y=y/h, w=8/w, h=8/h)] if i < 4 else []
            hint = check.preview(frame, t, points)
            warn = throw == 1 and i == 4 and case == "clip"
            assert hint.startswith("Step back" if warn else "Inconclusive")


def test_another_path_cannot_push_a_pending_exit_out_of_time_order():
    import cv2

    check = FramingCheck()
    frame = np.full((360, 640, 3), 76, np.uint8)

    def top(start):
        for i, y in enumerate((104, 68, 40, 20)):
            t = start + i * .04
            frame.fill(76)
            cv2.circle(frame, (320, y), 4, (93,) * 3, -1)
            check.preview(frame, t, [Detection(frame_idx=i, t=t, x=.5, y=y/360)])

    top(0.)
    frame.fill(76)
    cv2.circle(frame, (320, 7), 4, (93,) * 3, -1)
    check.preview(frame, .16, [])
    # Another object heads out the side while the top is unresolved.
    for i, x in enumerate((.08, .06, .04, .02)):
        t = .177 + i * .017
        check.preview(frame, t, [Detection(frame_idx=i, t=t, x=x, y=.5)])
    check.preview(frame, .245, [])
    frame.fill(76)
    check.preview(frame, .33, [])
    top(4.02)
    frame.fill(76)
    # The first throw left over four seconds ago.
    assert check.preview(frame, 4.18, []).startswith("Inconclusive")


@pytest.mark.parametrize("x", [np.nan, np.inf])
def test_invalid_horizontal_position_cannot_start_an_apex_crop(x):
    check = FramingCheck()
    frame = np.zeros((120, 160, 3), np.uint8)
    for i in range(4):
        point = Detection(frame_idx=i, t=i / 30, x=x, y=(3.5 - i) / 30)
        assert check.preview(frame, i / 30, [point]).startswith("Inconclusive")


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_objects_at_rest_do_not_hide_the_exits(fps):
    check = FramingCheck()
    # One lies under the ball. The other lies at the edge where the ball
    # leaves and has two boxes. All boxes shake a little and are missing in
    # every third frame.
    objects = np.array([(.5, .69), (.17, .03), (.185, .03)])
    shake = np.random.default_rng(0).normal(0, .002, (6 * fps, 3, 2))
    hints = []
    for i in range(6 * fps):
        t = i / fps
        places = [*(objects + shake[i])] if i % 3 else []
        toss = i % (2 * fps)
        if i >= 2 * fps and toss < 4:
            places.append((.5, (3.5 - toss) * .6 / fps))
        hints.append(check.feed(t, [Detection(frame_idx=i, t=t, x=x, y=y) for x, y in places]))
    second_exit = 4 * fps + 4
    assert all(hint.startswith("Inconclusive") for hint in hints[:second_exit])
    assert hints[second_exit].startswith("Step back")


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("rest,toss", [
    ((.02, .514), [(x, .5) for x in (.17, .13, .09, .05, .03, .05, .09, .13, .17)]),
    ((.5, .94), [(.51, y) for y in (.56, .65, .74, .83, .92, *[.94] * 15)]),
], ids=["passes", "caught"])
def test_ball_in_front_of_an_object_at_rest_has_not_left(rest, toss, fps):
    check, leaving = FramingCheck(), LeavingThrows()
    for i in range(6 * fps):
        t = i / fps
        places = [rest]
        if i >= 2 * fps and i % (2 * fps) < len(toss):
            places.append(toss[i % (2 * fps)])
        boxes = [Detection(frame_idx=i, t=t, x=x, y=y) for x, y in places]
        assert check.feed(t, boxes).startswith("Inconclusive")
        assert leaving.feed(t, boxes) is None


def test_a_stray_box_does_not_wake_an_object_at_rest():
    check = FramingCheck()
    for i in range(92):
        # The first box and the stray one lie on both sides of the object.
        places = [(.3 if i == 0 else .308, .5)] + ([(.316, .5)] if i == 60 else [])
        places += [(.6, (.07, .05, .03, .01)[i - s]) for s in (66, 87) if 0 <= i - s < 4]
        hint = check.feed(i / 30, [Detection(frame_idx=i, t=i / 30, x=x, y=y)
                                   for x, y in places])
    assert hint.startswith("Step back")


@pytest.mark.parametrize("returns", [True, False])
def test_return_at_the_top_is_judged_on_the_ball_beside_an_object_at_rest(returns):
    import cv2

    check = FramingCheck()
    frame = np.empty((360, 640, 3), np.uint8)
    for i in range(126):
        t = i / 30
        frame.fill(80)
        cv2.circle(frame, (200, 18), 4, (40,) * 3, -1)
        points = [Detection(frame_idx=i, t=t, x=200 / 640, y=18 / 360)]
        toss = i % 60
        if i >= 60 and toss < 6 and (toss < 4 or returns):
            # The ball turns at .5/30 of the height. The detector loses it there.
            y = round(360 * (3.5 - toss) / 30) if toss < 4 else (8 if toss == 4 else 12)
            cv2.circle(frame, (320, y), 4, (79,) * 3, -1)
            if toss < 4:
                points.append(Detection(frame_idx=i, t=t, x=.5, y=y / 360))
        hint = check.preview(frame, t, points)
    assert hint.startswith("Inconclusive" if returns else "Step back")


@pytest.mark.parametrize("edge,leaves", [("top", "top"), ("left", "side"), ("right", "side"),
                                         ("bottom", None)])
@pytest.mark.parametrize("fps", [15, 30, 60])
def test_throws_leave_while_other_balls_are_in_the_air(edge, leaves, fps):
    leaving = LeavingThrows()
    seen = []
    for i in range(2 * fps):
        t = i / fps
        d = (3.5 - i % fps) / fps
        # Two balls go up and down in the middle, and one is thrown out twice.
        balls = [(.4, .5 + .1 * np.sin(6 * t)), (.6, .5 + .1 * np.cos(6 * t))]
        if d > 0:
            balls.append({"top": (.5, d), "left": (d, .7), "right": (1 - d, .7),
                          "bottom": (.5, 1 - d)}[edge])
        seen.append(leaving.feed(
            t, [Detection(frame_idx=i, t=t, x=x, y=y) for x, y in balls]))
    assert seen[:fps + 4] == [None] * (fps + 4)
    assert seen[fps + 4] == leaves


@pytest.mark.parametrize("top,leaves", [(-.05, {None, "top"}), (.05, {None})])
def test_cascade_near_the_top_with_objects_at_rest(top, leaves):
    params = CascadeParams(g=5, period_s=.3)
    params.hand_y = top + params.v0 ** 2 / (2 * params.g)
    sim = simulate_cascade(n_throws=60, params=params, noise=.004, dropout=.1)
    boxes = [[] for _ in range(600)]
    for d in sim.detections:
        boxes[d.frame_idx].append(d)
    shake = np.random.default_rng(0).normal(0, .002, (600, 3, 2))
    lamps = np.array([(.5, .05), (.42, .08), (.55, .03)])
    leaving = LeavingThrows()
    assert {leaving.feed(i / 30, boxes[i] + [Detection(frame_idx=i, t=i / 30, x=x, y=y)
                                             for x, y in lamps + shake[i]])
            for i in range(600)} == leaves


def test_one_throw_with_two_boxes_does_not_count_twice():
    leaving = LeavingThrows()
    for i in range(30):
        d = (4.5 - i) / 30
        boxes = [(.5, d), (.6, d)] if d > 0 else []
        assert leaving.feed(i / 30, [Detection(frame_idx=i, t=i / 30, x=x, y=y)
                                     for x, y in boxes]) is None


def test_repeated_time_does_not_stop_the_leaving_throws():
    leaving = LeavingThrows()
    for i in range(8):
        assert leaving.feed(1., [Detection(frame_idx=i, t=1., x=.5, y=.5 - i / 30)]) is None


@pytest.mark.parametrize("x", [np.nan, np.inf])
def test_invalid_box_does_not_stop_the_leaving_throws(x):
    leaving = LeavingThrows()
    for i in range(8):
        assert leaving.feed(i / 30, [Detection(frame_idx=i, t=i / 30, x=x, y=.5)]) is None


LOW_HANDS = "Hands low, a drop can go unseen: step back"


def _live_hints(monkeypatch, capsys, detections, n_frames, hint="Throws leave at the top: step back"):
    """Run live over a fake webcam at 30 fps. Returns the state of every frame,
    the hints printed, and whether each frame showed ``hint``."""
    frame = np.zeros((240, 320, 3), np.uint8)
    ticks = iter(i / 30 for i in range(n_frames))
    cap = SimpleNamespace(isOpened=lambda: True, read=lambda: (True, frame.copy()),
                          get=lambda _: 30, release=lambda: None)
    monkeypatch.setattr(live.cv2, "VideoCapture", lambda _: cap)
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    states, shown, lines = [], [], []
    monkeypatch.setattr(live, "draw_live_text", lambda frame, large, small: lines.extend(small))

    def on_state(state, _):
        states.append(state)
        shown.append(hint in lines)
        lines.clear()

    live.run_live(0, FakeDetector(detections), display=False, max_frames=n_frames,
                  on_state=on_state)
    return states, capsys.readouterr().err.splitlines(), shown


@pytest.mark.parametrize("hand_y,small", [(.93, LOW_HANDS), (.2, "Throws leave at the top: step back")])
def test_a_hint_stands_large_below_the_last_streak(monkeypatch, capsys, hand_y, small):
    read = []
    monkeypatch.setattr(live, "dim_live_text", lambda frame, large, lines: read.append(large))
    streak = _hands_at(hand_y)
    states, _, shown = _live_hints(monkeypatch, capsys, streak + _later(streak, 450), 30 * 30, small)
    # The next streak hides it like the small line, even before its first catch.
    assert {(state.run_active, large.final, large.hint) for state, large in zip(states, read) if large} == {
        (True, False, ""), (False, False, ""), (False, True, "step back"), (True, True, "")}
    assert all(line for line, large in zip(shown, read) if large and large.hint)


def _later(detections, frames):
    return [d.model_copy(update={"frame_idx": d.frame_idx + frames, "t": d.t + frames / 30})
            for d in detections]


def _hands_at(y, n_throws=12, **drop):
    """Throws with the hands at ``y`` and the floor far below the picture."""
    params = CascadeParams(hand_y=y, floor_y=2.)
    return simulate_cascade(n_throws=n_throws, params=params, **drop).detections


def test_live_says_that_low_hands_hide_a_drop(monkeypatch, capsys):
    low, roomy = _hands_at(.93, drop_at_throw=11), _hands_at(.65, drop_at_throw=11)
    states, printed, shown = _live_hints(
        monkeypatch, capsys, low + _later(low, 450) + _later(roomy, 900), 30 * 45, LOW_HANDS)
    assert [state.runs_completed for state in states[449::450]] == [1, 2, 3]
    # The drop is the same each time, and only the third one is seen.
    assert [state.drops_total for state in states[449::450]] == [0, 0, 1]
    assert len(printed) == 1
    assert "lower edge" in printed[0] and printed[0].endswith("unseen: step back")
    active = [state.run_active for state in states]
    assert not any(on and running for on, running in zip(shown, active))
    third = active.index(True, 900)
    assert shown[449] and shown[899] and shown[third - 1]
    assert not any(shown[third:])


def test_live_still_shows_low_hands_after_a_drop_it_saw(monkeypatch, capsys):
    states, printed, shown = _live_hints(
        monkeypatch, capsys, _hands_at(.88, drop_at_throw=11), 450, LOW_HANDS)
    assert states[-1].drops_total == 1 and shown[-1] and len(printed) == 1


def test_live_judges_the_hands_only_after_three_catches(monkeypatch, capsys):
    two = [d for d in _hands_at(.93, 3) if d.t <= 2]
    states, printed, shown = _live_hints(
        monkeypatch, capsys, two + _later(_hands_at(.93), 450), 900, LOW_HANDS)
    assert [state.catches_total for state in states[449::450]] == [2, 14]
    assert not any(shown[:450]) and shown[-1] and len(printed) == 1


def test_live_judges_the_hands_of_a_streak_cut_off_by_the_end(monkeypatch, capsys):
    low = _hands_at(.93)
    states, printed, shown = _live_hints(
        monkeypatch, capsys, low, max(d.frame_idx for d in low) + 1, LOW_HANDS)
    assert states[-1].run_active and not any(shown)
    assert len(printed) == 1 and "lower edge" in printed[0]


@pytest.mark.parametrize("detections", [
    _hands_at(.88),
    _hands_at(.2),
], ids=["low hands", "throws leave"])
def test_live_goes_on_when_a_hint_cannot_be_printed(monkeypatch, capsys, detections):
    n_frames = max(d.frame_idx for d in detections) + 1
    states, printed, _ = _live_hints(monkeypatch, capsys, detections, n_frames)
    assert len(states) == n_frames and printed

    def closed(_):
        raise BrokenPipeError

    monkeypatch.setattr(sys, "stderr", SimpleNamespace(write=closed, flush=lambda: None))
    states, _, _ = _live_hints(monkeypatch, capsys, detections, n_frames)
    assert len(states) == n_frames


def test_live_judges_the_hands_over_the_whole_streak(monkeypatch, capsys):
    # The hands sink only for the last throws.
    streak = ([d for d in _hands_at(.65, 40) if d.t <= 12]
              + [d for d in _hands_at(.93, 40) if d.t > 12])
    states, printed, shown = _live_hints(monkeypatch, capsys, streak, 694, LOW_HANDS)
    assert states[-1].runs_completed == 1
    assert [state.hand_line_y for state in states if state.run_active][-1] > .9
    assert not printed and not any(shown)


def test_live_says_nothing_when_the_hands_have_room(monkeypatch, capsys):
    _, printed, shown = _live_hints(
        monkeypatch, capsys, _hands_at(.84), 450, LOW_HANDS)
    assert not printed and not any(shown)


def test_live_shows_the_hint_in_the_break_until_the_next_streak(monkeypatch, capsys):
    high = CascadeParams()
    # Raise the hands until the tops of the throws are a tenth above the picture.
    high.hand_y = high.v0 ** 2 / (2 * high.g) - .1
    leaves = simulate_cascade(n_throws=12, params=high).detections
    fits = simulate_cascade(n_throws=12).detections
    # The third streak fits the picture, as if the juggler had stepped back.
    states, printed, shown = _live_hints(
        monkeypatch, capsys, leaves + _later(leaves, 450) + _later(fits, 900), 30 * 45)
    assert [state.runs_completed for state in states[449::450]] == [1, 2, 3]
    assert len(printed) == 1
    assert "at the top" in printed[0] and printed[0].endswith("catches: step back")
    active = [state.run_active for state in states]
    assert not any(on and running for on, running in zip(shown, active))
    third = active.index(True, 900)
    assert shown[449] and shown[899] and shown[third - 1]
    assert not any(shown[third:])


def test_live_drops_the_hint_when_the_next_streak_starts_soon(monkeypatch, capsys):
    fits = simulate_cascade(n_throws=12)
    # Two balls leave in the break, and 1.5 s later a streak starts that fits.
    first = round(30 * (fits.run_end + 2.6))
    out = [Detection(frame_idx=i, t=i / 30, x=.5, y=(4.5 - i) / 30) for i in range(5)]
    start = first + 18 + 45
    states, printed, shown = _live_hints(
        monkeypatch, capsys,
        fits.detections + _later(out, first) + _later(out, first + 18)
        + _later(fits.detections, start), start + 30 * 12)
    assert len(printed) == 1 and states[-1].runs_completed == 2
    second = next(i for i in range(start, len(states)) if states[i].run_active)
    assert shown.index(True) == first + 18 + 5 and shown[second - 1]
    assert not any(shown[second:])


def test_live_prints_each_edge_once(monkeypatch, capsys):
    side = [Detection(frame_idx=i, t=i / 30, x=.8 + .045 * i, y=.5) for i in range(5)]
    top = [Detection(frame_idx=i, t=i / 30, x=.5, y=(4.5 - i) / 30) for i in range(5)]
    detections = [d for start, out in enumerate((side, side, top, top, side, side, top, top))
                  for d in _later(out, 30 * start)]
    _, printed, _ = _live_hints(monkeypatch, capsys, detections, 30 * 9)
    assert ["at the side" in printed[0], "at the top" in printed[1]] == [True, True]
    assert len(printed) == 2


@pytest.mark.parametrize("drop_at_throw", [None, 6])
def test_live_says_nothing_about_throws_in_the_picture(monkeypatch, capsys, drop_at_throw):
    sim = simulate_cascade(n_throws=12, drop_at_throw=drop_at_throw)
    states, printed, shown = _live_hints(monkeypatch, capsys, sim.detections, 30 * 8)
    assert states[-1].catches_total > 0
    assert not printed and not any(shown)


def test_warmup_never_enters_practice(monkeypatch):
    sim = simulate_cascade(n_throws=12, fps=30., seed=1)
    n = max(d.frame_idx for d in sim.detections) + 1
    raw = np.zeros((240, 320, 3), dtype=np.uint8)
    monkeypatch.setattr(live.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(live.cv2, "destroyAllWindows", lambda: None)

    def run(setup):
        keys = iter(([-1] * 30 + [ord("r"), ord(" ")] if setup else []) + [-1] * n)
        ticks = iter(([0] + [i / 30 for i in range(32)] if setup else [])
                     + [10 + i / 30 for i in range(n)])
        cap = SimpleNamespace(isOpened=lambda: True, read=lambda: (True, raw.copy()),
                              get=lambda _: 30, release=lambda: None)
        monkeypatch.setattr(live.cv2, "VideoCapture", lambda _: cap)
        monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))
        monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
        events, times = [], []
        state, fps = live.run_live(
            0, FakeDetector(sim.detections), check_framing=setup, max_frames=n,
            on_state=lambda s, f: times.append(s.t), catch_events=events,
        )
        assert state.catches_total > 0 and events and times[0] == 0
        return times, events, state.catches_total, fps

    assert run(True) == run(False)


@pytest.mark.parametrize("args", [["0", "--no-display"], ["clip.mp4"]])
def test_setup_requires_interactive_webcam(args):
    result = CliRunner().invoke(app, ["live", *args, "--check-framing"])
    assert result.exit_code == 2
    assert "requires a webcam and display" in result.output


def test_reset_clears_advice_and_quit_leaves_frames_untouched(monkeypatch):
    raw = np.zeros((320, 240, 3), dtype=np.uint8)
    keys = iter([-1] * 9 + [ord("r"), ord("q")])
    ticks = iter([0] + [i / 10 for i in range(11)])
    points = [Detection(frame_idx=i, t=i/10, x=.5, y=.35-.1*(i%5))
              for i in range(10) if i % 5 != 4]
    messages = []
    hint = ""
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(live.cv2, "imshow", lambda *args: messages.append(hint))
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))
    put = live.cv2.putText

    def capture(frame, text, *args):
        nonlocal hint
        if text.startswith(("Step", "Inconclusive")):
            hint = text
        return put(frame, text, *args)

    monkeypatch.setattr(live.cv2, "putText", capture)
    with pytest.raises(live.SetupCancelled):
        live._camera_setup(SimpleNamespace(read=lambda: (True, raw)), FakeDetector(points))
    assert messages[-2].startswith("Step back")
    assert messages[-1].startswith("Inconclusive")
    assert not raw.any()


@pytest.mark.parametrize("dx,dy", [(16, 0), (0, -16), (-12, 9)])
def test_reframing_discards_both_the_hint_and_prior_exits(dx, dy):
    check = FramingCheck()
    room = np.random.default_rng(7).integers(0, 256, (200, 200, 3), dtype=np.uint8)

    def toss(frame, start):
        for i in range(4):
            t = start + i/30
            point = Detection(frame_idx=i, t=t, x=.5, y=(3.5-i)/30)
            check.preview(frame, t, [point])
        return check.preview(frame, start + 4/30, [])

    assert toss(room, 0).startswith("Inconclusive")
    assert toss(room, 1).startswith("Step back")
    # Moving just one side of the image should not be treated as a pan.
    moved = np.roll(room, (dy, dx), axis=(0, 1))
    person = room.copy()
    person[:, :100] = moved[:, :100]
    assert check.preview(person, 1.2, []).startswith("Step back")
    assert check.preview(moved, 1.3, []).startswith("Inconclusive")
    assert toss(moved, 2).startswith("Inconclusive")
    assert toss(moved, 3).startswith("Step back")


def test_setup_does_not_combine_exits_across_a_gradual_camera_move(monkeypatch):
    room = np.random.default_rng(4).integers(0, 256, (200, 200, 3), dtype=np.uint8)
    frames = iter((True, np.roll(room, min(20, max(0, i-5)), axis=0)) for i in range(36))
    points = [Detection(frame_idx=i, t=i/30, x=.5, y=(3.5-i%30)/30)
              for i in range(36) if i%30 < 4]
    ticks = iter([0] + [i/30 for i in range(36)])
    keys = iter([-1]*35 + [ord(" ")])
    messages = []
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(live.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))
    monkeypatch.setattr(live.cv2, "putText", lambda frame, text, *args: messages.append(text))
    live._camera_setup(SimpleNamespace(read=frames.__next__), FakeDetector(points))
    assert any(text.startswith("Inconclusive") for text in messages)
    assert not any(text.startswith("Step back") for text in messages)


def _setup_session(monkeypatch, reads, keys, made=None):
    """run_live with camera setup over a fake webcam whose reads succeed or
    fail as `reads` says, then succeed. Each read's outcome is added to
    `made`. Returns (states counted, reads made)."""
    raw = np.zeros((240, 320, 3), dtype=np.uint8)
    pending, states = iter(reads), []
    made = [] if made is None else made
    keys = iter(keys)

    def read():
        made.append(next(pending, True))
        return (True, raw.copy()) if made[-1] else (False, None)

    cap = SimpleNamespace(isOpened=lambda: True, read=read, get=lambda _: 30,
                          release=lambda: None)
    monkeypatch.setattr(live.cv2, "VideoCapture", lambda _: cap)
    monkeypatch.setattr(live.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys, -1))
    monkeypatch.setattr(live.cv2, "destroyAllWindows", lambda: None)
    live.run_live(0, FakeDetector([]), check_framing=True, max_frames=2,
                  on_state=lambda state, frame: states.append(state))
    return len(states), len(made)


@pytest.mark.parametrize("reads", [
    [False], [False] * 2, [False] * 3,
    # The allowance is for consecutive failures: a good frame restores it.
    [False] * 3 + [True] + [False] * 3,
])
def test_setup_survives_a_camera_hiccup(monkeypatch, reads):
    keys = [-1] * reads.count(True) + [ord(" ")]
    counted, made = _setup_session(monkeypatch, reads, keys)
    assert counted == 2
    assert made == len(reads) + 3


@pytest.mark.parametrize("before", [[], [True]])
def test_setup_ends_when_the_camera_stops(monkeypatch, before):
    # Let the reconnect prompt time out without opening a window.
    ticks = iter([0., 0., 0., 31., 62.])
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=ticks.__next__))
    monkeypatch.setattr(live.cv2, "getWindowProperty", lambda *_: 1)
    reads = before + [False] * 4
    made = []
    with pytest.raises(live.SetupCancelled, match="Camera stopped during setup"):
        _setup_session(monkeypatch, reads + [False] * 100, [], made)
    assert made == reads


@pytest.mark.parametrize("key", [ord("q"), ord("Q"), 27])
def test_setup_can_be_quit_after_a_hiccup(monkeypatch, key):
    with pytest.raises(live.SetupCancelled, match="Setup cancelled"):
        _setup_session(monkeypatch, [False] * 3, [key])


@pytest.mark.parametrize("first_key", [ord("p"), ord(" ")])
def test_reconnect_restarts_setup_before_counting(monkeypatch, first_key):
    reads = iter([11, None, None, None, None, 22, 33, 44])
    keys = iter([first_key, ord(" "), ord("c"), ord("C"), ord("p"), ord(" "), -1])
    opened, previews, practice = [], [], []

    def reopen(index):
        opened.append(index)
        if first_key == ord("p") and len(opened) == 1:
            raise live.cv2.error("not connected")
        return len(opened) == 2

    def read():
        value = next(reads)
        if value is None:
            if first_key == ord(" "):
                raise live.cv2.error("disconnected")
            return False, None
        return True, np.full((240, 320, 3), value, np.uint8)

    camera = SimpleNamespace(isOpened=lambda: True, read=read, get=lambda _: 30,
                             release=lambda: None, open=reopen)
    monkeypatch.setattr(live.cv2, "VideoCapture", lambda _: camera)
    monkeypatch.setattr(live.cv2, "imshow", lambda _, frame: previews.append(int(frame[0, 0, 0])))
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))
    monkeypatch.setattr(live.cv2, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(live.cv2, "destroyAllWindows", lambda: None)
    recording = SimpleNamespace(
        error=None, add=lambda f, i, t, wait: practice.append((i, t, int(f[0, 0, 0]), wait)),
    )
    live.run_live(7, FakeDetector([]), check_framing=True, max_frames=1, recording=recording)
    assert opened == [7, 7]  # Space during the outage cannot reopen the camera.
    assert previews[-3:-1] == [22, 22]  # Replay starts in the new view.
    assert practice == [(0, 0., 44, False)]


@pytest.mark.parametrize("mode", ["q", "close", "stop"])
def test_no_first_picture_preserves_previous_session(monkeypatch, tmp_path, mode):
    old = {name: b"previous" for name in ("live_session.json", "raw.mp4", "frames.csv", "drops.json")}
    for name, data in old.items():
        (tmp_path / name).write_bytes(data)
    keys = iter([ord(" "), ord("q") if mode == "q" else ord("c")])
    stop = live.SessionStop()
    monkeypatch.setattr(live, "SessionStop", lambda: stop)
    first = True

    def read():
        nonlocal first
        if first:
            first = False
            return True, np.zeros((240, 320, 3), np.uint8)
        if mode == "stop":
            stop.requested = True  # Signal while waiting for the first practice frame.
            return True, np.zeros((240, 320, 3), np.uint8)
        return False, None

    camera = SimpleNamespace(isOpened=lambda: True, read=read, get=lambda _: 30, release=lambda: None)
    monkeypatch.setattr(live.cv2, "VideoCapture", lambda _: camera)
    monkeypatch.setattr(live.cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))
    monkeypatch.setattr(live.cv2, "getWindowProperty", lambda *_: int(mode != "close"))
    monkeypatch.setattr(live.cv2, "destroyAllWindows", lambda: None)
    detector = SimpleNamespace(imgsz=640, detect=FakeDetector([]).detect)
    monkeypatch.setattr("juggletrack.detect.yolo.YOLODetector", lambda **_: detector)
    result = CliRunner().invoke(app, [
        "live", "0", "--check-framing", "--model", "unused.pt", "--out", str(tmp_path),
        "--drop-timeline", str(tmp_path / "drops.json"),
    ])
    assert result.exit_code == 1
    assert "No practice session saved" in result.output
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == old


@pytest.mark.parametrize("ok,message", [
    (True, "Camera setup requires a working display"),
    (False, "Camera stopped during setup"),
])
def test_setup_message_survives_opencv_without_windows(monkeypatch, ok, message):
    raw = np.zeros((240, 320, 3), dtype=np.uint8)
    released = []
    cap = SimpleNamespace(isOpened=lambda: True, read=lambda: (ok, raw.copy() if ok else None),
                          get=lambda _: 30, release=lambda: released.append(True))

    def no_windows(*args):
        raise live.cv2.error("The function is not implemented")

    monkeypatch.setattr(live.cv2, "VideoCapture", lambda _: cap)
    monkeypatch.setattr(live.cv2, "imshow", no_windows)
    monkeypatch.setattr(live.cv2, "destroyAllWindows", no_windows)
    with pytest.raises(live.SetupCancelled, match=message):
        live.run_live(0, FakeDetector([]), check_framing=True)
    assert released


@pytest.mark.parametrize("during_replay", [False, True])
@pytest.mark.parametrize("first_key", [-1, ord("z")])
def test_space_after_warmup_replay_preserves_practice_events(monkeypatch, during_replay, first_key):
    sim = simulate_cascade(n_throws=12, fps=30., drop_at_throw=6, seed=1)
    n = max(d.frame_idx for d in sim.detections) + 1
    monkeypatch.setattr(live.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(live.cv2, "destroyAllWindows", lambda: None)

    def session(warmup):
        keys = iter(warmup + [-1] * n)
        times = iter(([0.] + [i / 30 for i in range(len(warmup))] if warmup else [])
                     + [10 + i / 30 for i in range(n)])
        frames = iter([np.zeros((240, 320, 3), np.uint8)] * len(warmup)
                      + [np.full((240, 320, 3), 42, np.uint8)] * n)
        cap = SimpleNamespace(isOpened=lambda: True, read=lambda: (True, next(frames).copy()),
                              get=lambda _: 30, release=lambda: None)
        monkeypatch.setattr(live.cv2, "VideoCapture", lambda _: cap)
        monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))
        monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(times)))
        events, shown = [], []
        state, fps = live.run_live(
            0, FakeDetector(sim.detections), max_frames=n, check_framing=bool(warmup),
            on_state=lambda s, f: shown.append((s.t, int(f[-1, -1, 0]))),
            catch_events=events,
        )
        assert events and shown[0] == (0., 42)
        return events, shown, state.catches_total, state.drops_total, fps

    prefix = [first_key] + [-1] * 9 + [ord("p")] + [-1] * (3 if during_replay else 25)
    reference = session([])
    assert session(prefix + [ord(" ")]) == reference
    if during_replay:
        assert session(prefix + [ord("j"), ord("k"), -1, ord(" ")]) == reference


def test_step_back_to_skipped_frame_and_hold_its_zoom(monkeypatch):
    raw = np.empty((240, 320, 3), np.uint8)
    shown = []
    # A camera stall jumps from frame 0 to 3. J recovers frame 2.
    keys = iter([-1] * 4 + [
        ord("p"), -1, ord("J"), ord("z"), -1, ord("k"), ord("K"), ord("k"),
        -1, ord("j"), ord("P"), ord(" "),
    ])
    clock = iter([0, 0, .1, .2, .3, .4, 1., 1.61] + list(range(2, 12)))

    def read():
        raw.fill(50 + len(shown))
        return True, raw

    def detect(frame, idx, t):
        return [Detection(frame_idx=idx, t=t, x=.5, y=.5)]

    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    monkeypatch.setattr(live.cv2, "imshow", lambda _, frame: shown.append(frame.copy()))
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))
    live._camera_setup(SimpleNamespace(read=read), SimpleNamespace(detect=detect))
    assert [int(f[0, 0, 0]) for f in shown[5:]] == [50, 53, 52, 52, 52, 53, 54, 54, 54, 53, 65]
    for view in shown[8:]:
        assert np.all(view[38:294, 332:588] == view[0, 0])


@pytest.mark.parametrize("key", [ord("r"), ord("p")])
def test_step_at_start_then_leave_and_replay_fresh_history(monkeypatch, key):
    keys = iter([-1, ord("p"), ord("j"), -1, key, -1, ord("p"), -1, ord(" ")])
    ticks = iter([0.] + [i / 30 for i in range(9)])
    shown = []
    cap = SimpleNamespace(read=lambda: (True, np.full((240, 320, 3), len(shown), np.uint8)))
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(live.cv2, "imshow", lambda _, im: shown.append(int(im[0, 0, 0])))
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))
    live._camera_setup(cap, FakeDetector([]))
    assert shown == [0, 1, 0, 0, 0, 5, 6, 5, 5]


@pytest.mark.parametrize("move, expected", [
    ("still", [0, 0, 1, 1]),
    ("shift", [10, 10, 11, 11]),
    ("delayed", [10, 10, 11, 11]),
    ("again", [12, 12, 13, 13]),
    ("last", [14, 14, 14, 14]),
])
def test_replay_after_adjusting_the_camera(monkeypatch, move, expected):
    room = np.random.default_rng(17).integers(0, 256, (200, 200, 3), dtype=np.uint8)
    raw = room.copy()
    shown = []
    ticks = iter([0.] + [i / 16 for i in range(22)])
    keys = iter([-1] * 14 + [ord("p"), -1, -1, -1, ord("j"), ord("j"), ord("k"), 32])
    points = [Detection(frame_idx=i, t=i/16, x=.5, y=(3.5-i%5)/16)
              for i in range(10) if i % 5 != 4]

    def read():
        i = len(shown)
        offset = 0
        if i >= 10 and move in ("shift", "again", "delayed"):
            offset = 16
        if move == "again" and i >= 12:
            offset = 32
        if move == "last" and i >= 14:
            offset = 16
        raw[:] = np.roll(room, offset, axis=0)
        if move == "delayed" and i == 10:
            raw.fill(255)  # One washed-out frame before the new view is recognized.
        raw[0, 0] = i
        return True, raw

    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(live.cv2, "imshow", lambda _, f: shown.append(int(f[0, 0, 0])))
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))
    live._camera_setup(SimpleNamespace(read=read), FakeDetector(points))

    # Half speed from the new origin, or paused if only one picture is available.
    assert shown[15:19] == expected
    # J twice, then K. The pictures before the adjustment are still available.
    before = max(0, expected[-1] - 2)
    assert shown[19:] == [expected[-1] - 1, before, before + 1]


def test_setup_replay_uses_elapsed_time_and_keeps_both_edges_clear(monkeypatch):
    raw = np.empty((240, 320, 3), dtype=np.uint8)
    shown = []
    keys = iter([-1] * 4 + [ord("P")] + [-1] * 6 + [32])
    ticks = iter([0, 0, .5, 1., 2., 2.5, 3.5, 4., 4.5, 5.5, 6.5, 7.5, 7.625])

    def read():
        raw.fill(50 + len(shown))
        return True, raw

    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(live.cv2, "imshow", lambda _, f: shown.append(f.copy()))
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))
    live._camera_setup(SimpleNamespace(read=read), FakeDetector([]))
    # The first capture is too old. The one-second gap stays twice as
    # long as the half-second gap, even with a reused camera buffer.
    assert len(shown) == 12
    for frame, value in zip(shown[5:11], [51, 51, 52, 52, 53, 54], strict=True):
        assert np.all(frame[:240] == value)
        assert np.any(frame[240:])
    assert len({frame.shape for frame in shown}) == 1
    assert np.all(shown[-1][:240] == 61)


@pytest.mark.parametrize("key", [ord("r"), ord("p")])
def test_leaving_replay_clears_history(monkeypatch, key):
    frames = iter((True, np.full((800, 450, 3), i, np.uint8)) for i in range(8))
    ticks = iter([0.] + [i / 30 for i in range(8)])
    keys = iter([-1, -1, ord("p"), key, -1, ord("p"), ord("q")])
    shown = []
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(live.cv2, "imshow", lambda _, f: shown.append(f))
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))
    with pytest.raises(live.SetupCancelled, match="Setup cancelled"):
        live._camera_setup(SimpleNamespace(read=frames.__next__), FakeDetector([]))
    assert len({frame.shape for frame in shown}) == 1
    assert shown[3].shape[1] == 360 and shown[3].shape[0] > 640
    assert np.all(shown[3][:640] == 0)
    assert np.all(shown[-1][:640] == 4)


@pytest.mark.parametrize("height,width", [(360, 640), (640, 360), (1080, 1920), (1920, 1080)])
def test_warmup_leaves_the_throw_visible_above_the_controls(monkeypatch, height, width):
    raw = np.random.default_rng(3).integers(0, 256, (height, width, 3), dtype=np.uint8)
    original = raw.copy()
    shown = []
    keys = iter([-1, ord("p"), ord(" ")])
    monkeypatch.setattr(live.cv2, "imshow", lambda _, frame: shown.append(frame))
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))

    def detect(frame, idx, t):
        assert np.array_equal(frame, original)
        return []

    live._camera_setup(SimpleNamespace(read=lambda: (True, raw)), SimpleNamespace(detect=detect))
    expected = live._warmup_frame(original)
    assert len(shown) == 3 and len({view.shape for view in shown}) == 1
    for view in shown:
        assert np.array_equal(view[:len(expected)], expected)
        footer = view[len(expected):]
        assert not footer[:, [0, -1]].any()
        assert all(line.any() for line in np.split(footer, 3))
    assert not np.array_equal(shown[1], shown[2])
    assert np.array_equal(raw, original)


@pytest.mark.parametrize("shape", [(1080, 1920), (1920, 1080)])
def test_zoom_during_replay_shows_original_edge_pixels(monkeypatch, shape):
    # On the full preview a single pixel of clearance blends into the ball.
    # Press Z only after replay has started. The camera reuses one buffer.
    raw = np.empty((*shape, 3), np.uint8)
    shown = []
    ticks = iter([0., 0., .125, .25, .375, .5])
    keys = iter([-1, ord("p"), ord("Z"), ord("z"), ord(" ")])
    values = iter([40, 80, 120, 160, 200])

    def read():
        raw.fill(next(values))
        raw[1:10, 5:14] = 240
        return True, raw

    def detect(frame, i, t):
        assert i < 2
        h, w = shape
        return [Detection(frame_idx=i, t=t, x=9/w, y=5/h)]

    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(live.cv2, "imshow", lambda _, view: shown.append(view))
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))
    live._camera_setup(SimpleNamespace(read=read), SimpleNamespace(detect=detect))

    # At half speed, the first two replay ticks show the first capture.
    a, zoom, b = shown[2:]
    assert a.shape == b.shape
    np.testing.assert_array_equal(zoom[:, :a.shape[1]], a)
    panel = zoom[:, a.shape[1]:]
    detail = panel[38:294, 12:268]
    assert np.all(detail[128, 128] == 240)
    # Two rows of the actual background between the ball and the camera edge.
    assert np.all(detail[118:120, 128] == 40)
    assert np.all(detail[116:118, 128] == live._OUTSIDE_CAMERA)
    assert np.all(detail[120, 128] == 240)


def test_detail_needs_a_unique_leader_and_never_borrows_the_camera_buffer():
    frame = np.zeros((180, 320, 3), np.uint8)
    frame[-1, -1] = 217
    a = Detection(frame_idx=0, t=0., x=.2, y=.3, confidence=.4)
    b = Detection(frame_idx=0, t=0., x=1., y=1., confidence=.8)
    assert live._ball_detail(frame, []) is None
    assert live._ball_detail(frame, [a, a]) is None
    assert live._ball_detail(frame, [a.model_copy(update={"x": -1.})]) is None
    patch = live._ball_detail(frame, [a, b])
    assert patch is not None and patch.shape == (128, 128, 3)
    frame.fill(51)
    assert np.all(patch[64, 64] == 217)
    assert np.all(patch[65:, :] == live._OUTSIDE_CAMERA)
    assert np.all(patch[:, 65:] == live._OUTSIDE_CAMERA)


@pytest.mark.parametrize("replay", [False, True])
def test_zoom_shows_new_pixels_at_the_last_position_during_a_miss(monkeypatch, replay):
    # The camera writes each picture into the same array. The top row
    # clears the ball only in the picture with no detection.
    raw = np.empty((1080, 1920, 3), np.uint8)
    shown, titles = [], []
    put_text = live.cv2.putText

    def label(frame, text, xy, *args):
        if xy == (12, 25):
            titles.append(text)
        return put_text(frame, text, xy, *args)

    monkeypatch.setattr(live.cv2, "putText", label)
    keys = iter([-1, -1, ord("p"), ord("k"), ord("z"), 32] if replay else [ord("z"), 32])
    ticks = iter([0.] + [i / 30 for i in range(6)])

    def read():
        i = len(shown)
        raw.fill(40 + i)
        top = 1 if i == 1 else 0
        raw[top:10, 956:965] = 240
        return True, raw

    def detect(frame, i, t):
        if i == 1:
            return []
        return [Detection(frame_idx=i, t=t, x=.5, y=5/1080)]

    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(live.cv2, "imshow", lambda _, view: shown.append(view))
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))
    live._camera_setup(SimpleNamespace(read=read), SimpleNamespace(detect=detect))
    panel = shown[-1][:, 640:]
    assert titles[-1] == "Last position (no detection)"
    detail = panel[38:294, 12:268]
    assert np.all(detail[116:118, 128] == live._OUTSIDE_CAMERA)
    assert np.all(detail[118:120, 128] == 41)
    assert np.all(detail[120:122, 128] == 240)
    assert np.all(raw[0, 960] == (240 if replay else 41))


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("step", [5, 21, -21])
def test_setup_zoom_keeps_a_fast_pass_and_the_camera_edge_in_view(monkeypatch, step, replay):
    # The ball travels 84 pixels across the top of the picture during
    # four missed frames. It clears the top by one native pixel.
    raw = np.empty((360, 640, 3), np.uint8)
    shown = []
    if replay:
        keys = [-1] * 5 + [ord("p")] + [ord("k")] * 5 + [ord("z"), 32]
    else:
        keys = [ord("z")] + [-1] * 4 + [32]
    ticks = iter([0.] + [i / 30 for i in range(len(keys))])

    def read():
        i = len(shown)
        raw.fill(40 + i)
        x = 320 + (i - 1) * step
        y = 5 + (5 - i)**2
        raw[y - 4:y + 5, x - 4:x + 5] = 240
        return True, raw

    def detect(frame, i, t):
        if i > 1:
            return []
        return [Detection(frame_idx=i, t=t, x=(320 + (i - 1) * step) / 640, y=(5 + (5 - i)**2) / 360)]

    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(live.cv2, "imshow", lambda _, view: shown.append(view))
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: keys.pop(0))
    live._camera_setup(SimpleNamespace(read=read), SimpleNamespace(detect=detect))
    detail = shown[-1][38:294, 652:908]
    scale = 2 if step == 5 else 1
    row = 128 - 21 * scale
    col = 128 + 4 * step * scale
    assert np.all(detail[row - 1, col] == live._OUTSIDE_CAMERA)
    assert np.all(detail[row:row + scale, col] == 45)
    assert np.all(detail[row + scale:row + 10 * scale, col] == 240)
    assert np.all(detail[128, 128] == 45)  # still centered on the last detection


@pytest.mark.parametrize("break_at", ["timeout", "resize", "tie", "invalid"])
def test_setup_zoom_ignores_motion_across_a_break(break_at):
    frame = np.zeros((360, 640, 3), np.uint8)
    check = FramingCheck()
    first = Detection(frame_idx=0, t=0., x=.2, y=.2, confidence=0. if break_at == "invalid" else 1.)
    check.preview(frame, 0., [first, first] if break_at == "tie" else [first])
    if break_at == "resize":
        frame = frame.transpose(1, 0, 2)
    t = .2 if break_at == "timeout" else .04
    check.preview(frame, t, [Detection(frame_idx=1, t=t, x=.8, y=.2)])
    check.preview(frame, t + .1, [])
    assert check.last_position is not None
    assert check.estimated_travel_px(t + .1) == 0.


@pytest.mark.parametrize("stop", ["timeout", "pan", "resize", "tie", "several", "reset", "replay"])
def test_zoom_forgets_the_position_between_throws(monkeypatch, stop):
    room = np.random.default_rng(7).integers(0, 256, (200, 200, 3), dtype=np.uint8)
    actions = {"reset": [ord("r")], "replay": [ord("p"), ord("p")], "pan": [-1, ord("p")]}
    keys = iter([ord("z"), *actions.get(stop, [-1]), 32])
    clock = iter([0., 0., .1, .151 if stop == "timeout" else .12, .13])
    shown = []

    def read():
        if len(shown) == 2:
            if stop == "pan":
                return True, np.roll(room, 14, axis=0)
            if stop == "resize":
                return True, room[:190]
        return True, room

    def detect(frame, i, t):
        d = Detection(frame_idx=i, t=t, x=.5, y=.5)
        if i == 0:
            return [d]
        if i == 1 and stop == "tie":
            return [d, d]
        if i == 1 and stop == "several":
            return [d, d.model_copy(update={"x": .75, "confidence": .25})]
        return []

    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    monkeypatch.setattr(live.cv2, "imshow", lambda _, view: shown.append(view))
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))
    live._camera_setup(SimpleNamespace(read=read), SimpleNamespace(detect=detect))
    if stop == "pan":
        # Replay must also start at the new camera angle.
        np.testing.assert_array_equal(shown[-1][:200, :200], np.roll(room, 14, axis=0))
    # Compare a strip clear of the empty-state text.
    first, last = [view[38:80, 212:468] for view in (shown[1], shown[-1])]
    assert bool(first.var(axis=0).any()) == (stop != "tie")
    assert not last.var(axis=0).any()


@pytest.mark.parametrize(
    ("key", "launch", "model", "extra", "trace", "expected"),
    [
        ("3", 640, "fake.pt", [], True, 320),
        ("6", 320, "fake.pt", [], False, 640),
        ("3", 640, "fake.onnx", [], True, 640),
        ("3", 512, "fake.pt", [], True, 512),
        ("3", 640, "fake.pt", ["--color-calibration-imgsz", "320"], True, 640),
        (None, 640, "fake.pt", [], False, 640),
    ],
)
def test_live_setup_size_rules(monkeypatch, tmp_path, key, launch, model, extra, trace, expected):
    warmup = key is not None
    predicts = []

    class FakeYOLO:
        names = {0: "ball"}

        def predict(self, images, **kwargs):
            predicts.extend((int(image[0, 0, 0]), kwargs["imgsz"]) for image in images)
            return [SimpleNamespace(boxes=None) for _ in images]

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda _: FakeYOLO()))

    frames = iter(np.full((240, 320, 3), i, np.uint8) for i in range(5))
    camera = SimpleNamespace(isOpened=lambda: True, get=lambda _: 30,
                             read=lambda: (True, next(frames)), release=lambda: None)
    cameras = iter([camera])
    monkeypatch.setattr(live.cv2, "VideoCapture", lambda _: next(cameras))
    setup_keys = [ord(key), ord("p"), ord(" ")] if warmup else []
    keys = chain(setup_keys, repeat(-1))
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))
    monkeypatch.setattr(live.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(live.cv2, "destroyAllWindows", lambda: None)
    ticks = iter(i / 30 for i in range(6))
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=ticks.__next__))

    out = tmp_path / "new-session"
    args = [
        "live", "0", "--model", model, "--device", "cpu", "--imgsz", str(launch),
        "--out", str(out), "--max-frames", "2", "--drop-timeline", str(tmp_path / "drops.json"),
        *extra,
    ]
    if trace:
        args.extend(["--learn-colors-for", "0.1", "--catch-events"])
    if warmup:
        args.append("--check-framing")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    # The replay frame (2) never reaches the model. Practice starts on
    # the next fresh image, at exactly the size chosen during setup.
    primary = ([(0, launch), (1, expected), (3, expected), (4, expected)]
               if warmup else [(0, expected), (1, expected)])
    if extra:
        assert predicts[:2] == primary[:2]
        assert predicts[2:] == [(3, 640), (3, 320), (4, 640), (4, 320)]
    else:
        assert predicts == primary
    report = json.loads((out / "live_session.json").read_text())
    if trace:
        assert report["catch_events"]["detector"]["imgsz"] == expected
        assert report["color_enrollment"]["detector"]["imgsz"] == expected
    if extra:
        assert report["color_enrollment"]["calibration_detector"]["imgsz"] == 320
    timeline = json.loads((tmp_path / "drops.json").read_text())
    for saved in (report, timeline):
        if expected != launch:
            assert saved["detector_imgsz"] == expected
            assert f"--imgsz {expected}" in result.output
        else:
            assert "detector_imgsz" not in saved


def test_size_change_starts_fresh_guidance_and_replay(monkeypatch):
    # Two clipped throws give a hint at 640. The first picture at 320
    # must be the oldest one available in replay, with the hint cleared.
    detector = object.__new__(live.YOLODetector)
    detector.variable_imgsz = True
    detector.imgsz = 640
    points = [Detection(frame_idx=i, t=i/10, x=.5, y=.35-.1*(i%5))
              for i in range(10) if i % 5 != 4]
    detector.detect = FakeDetector(points).detect
    keys = iter([-1] * 9 + list(map(ord, "33p6 ")))
    ticks = iter([0] + [i/10 for i in range(14)])
    views, titles = [], []
    put = live.cv2.putText

    def draw(frame, text, *args):
        titles.append(text)
        return put(frame, text, *args)

    def read():
        return True, np.full((320, 240, 3), len(views), np.uint8)

    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(live.cv2, "putText", draw)
    monkeypatch.setattr(live.cv2, "imshow", lambda _, frame: views.append(frame))
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: next(keys))
    live._camera_setup(SimpleNamespace(read=read), detector)
    assert "640px" in titles[9 * 3] and "3 for 320" in titles[9 * 3]
    assert titles[9 * 3 + 1].startswith("Step back")
    assert "320px" in titles[10 * 3] and "6 for 640" in titles[10 * 3]
    assert titles[10 * 3 + 1].startswith("Inconclusive")
    assert views[12][0, 0, 0] == 10
    assert detector.imgsz == 320
