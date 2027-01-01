"""A low turn can be a secure hold or a deflection followed by a real loss."""
import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.types import Detection


def _take(tmp_path, scene, *, rounded=False):
    video = tmp_path / "practice.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (240, 320))
    assert writer.isOpened()
    rows = []
    brake, low = .695, .82
    turn = 6 + 2 * (low - brake) / .6025
    for i in range(300):
        t = i / 30
        d = t - turn
        if t < 4:
            u = t % 2
            x = .52 + .07 * (u - 1) * (1 if t < 2 else -1)
            y = .65 + .31 * u * (u - 2)
        elif t < 6:
            u = t - 4
            x = .44 + .05 * u
            y = .65 + .29 * u * (u - 2) + (brake - .65) * u / 2
        else:
            x = .54 + .05 * (min(t, turn + .68) - 6)
            u = min(1., d / .68)
            y = (low - (low - brake) * (d / (turn - 6))**2 if d <= 0
                 else low - (low - .59) * u**2 * (3 - 2 * u))
            if scene.startswith("pause") and d > 0:
                # Keep the catch low until just before drop confirmation.
                x = .54 + .05 * (turn - 6)
                u = min(1., max(0., (t - 8.05) / .55))
                y = low - .17 * u**2 * (3 - 2 * u)
                if scene == "pause and coast":
                    # Constant speed alone doesn't establish a lift.
                    y = low - .17 * u
                if scene == "pause and slip":
                    y = min(.91, low + .4 * max(0., t - 8.05)**2)
                if scene == "pause and bounce":
                    dt = max(0., t - 8.05)
                    y = low - .52 * dt + .29 * dt**2
            if scene == "late slip" and d > 1:
                y = min(.90, .59 + 1.2 * (d - 1)**2)
        frame = np.full((320, 240, 3), 175, np.uint8)
        swap = (scene == "swap" and d > 0) or (scene == "pause and swap" and d > 1)
        color = (20, 20, 245) if swap else (245, 80, 25)
        cv2.circle(frame, (round(240 * x), round(320 * y)), 6, color, -1)
        if scene == "second ball" and d > .1:
            cv2.circle(frame, (90, 255), 6, color, -1)
        writer.write(frame)
        if ((scene == "late slip" and d > 1 and y > .65)
                or (scene == "gap" and abs(d) < .03)
                or (scene == "later gap" and t > 8.6)):
            continue
        stamp = t + 1 / 30 if scene == "clock" else t
        if rounded:
            x, y = round(x * 240) / 240, round(y * 320) / 320
        ball = Detection(frame_idx=i, t=stamp, x=x, y=y, w=.05, h=.0375)
        rows.append(ball)
        if scene == "duplicate" and abs(d) < .03:
            rows.append(ball.model_copy(update={"x": x + .004}))
    writer.release()
    saved = tmp_path / "boxes.jsonl"
    save_detections_jsonl(rows, saved)
    return ["live", str(video), "--detections", str(saved), "--no-display", "--catch-events"]


@pytest.mark.parametrize("scene", [
    "save", "swap", "gap", "duplicate", "late slip", "second ball", "later gap", "clock",
    "pause and lift", "pause and slip", "pause and bounce", "pause and swap",
])
def test_only_an_uninterrupted_save_removes_the_drop(tmp_path, scene):
    _check_save(tmp_path, scene, rounded=False)


@pytest.mark.parametrize("scene", [
    "pause and lift", "pause and slip", "pause and bounce", "pause and swap", "pause and coast",
])
def test_paused_ball_with_whole_pixel_centers(tmp_path, scene):
    _check_save(tmp_path, scene, rounded=True)


def _check_save(tmp_path, scene, *, rounded):
    args = _take(tmp_path, scene, rounded=rounded)

    def replay(name, *flags):
        out = tmp_path / name
        drops = tmp_path / f"{name}.json"
        result = CliRunner().invoke(app, [
            *args, *flags, "--out", str(out), "--drop-timeline", str(drops),
        ])
        assert result.exit_code == 0, result.output
        return json.loads((out / "live_session.json").read_text()), json.loads(drops.read_text())

    original, before = replay("original")
    checked, after = replay("checked", "--check-floor-y", ".90")
    assert "check_floor_y" not in original and "check_floor_y" not in before
    assert after["check_floor_y"] == checked["check_floor_y"] == .90
    assert original["catches_total"] == checked["catches_total"] >= 2
    assert original["catch_events"] == checked["catch_events"]
    assert original["drops_total"] == len(before["confirmations"]) == 1
    if scene in ("save", "later gap", "pause and lift"):
        assert checked["drops_total"] == 0 and not after["confirmations"]
        shallow, _ = replay("shallow", "--check-floor-y", ".82")
        assert shallow["drops_total"] == 1
    else:
        assert checked["drops_total"] == 1
        assert before["confirmations"] == after["confirmations"]


@pytest.mark.parametrize("floor", ["0", "1", "nan"])
def test_invalid_floor_stops_before_capture(floor):
    assert CliRunner().invoke(app, ["live", "--check-floor-y", floor]).exit_code == 2
