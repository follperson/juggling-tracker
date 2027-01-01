"""A caught ball slips, bounces and stays down while the other balls keep moving."""
from collections import defaultdict
from math import sqrt

import cv2
import numpy as np
import pytest

from juggletrack.data.synthetic import render_frame
from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline.drop_timeline import DropTimeline
from juggletrack.pipeline.live import run_live
from juggletrack.pipeline.realtime import RealtimeConfig
from juggletrack.sim import simulate_cascade
from juggletrack.types import Detection


def _replay(tmp_path, seed, mode="paired", scene="slip", floor=.92):
    sim = simulate_cascade(60, noise=.008, seed=seed)
    samples = [
        (ball, d) for ball, d in zip(sim.ball_ids, sim.detections, strict=True)
        if ball and d.frame_idx < 180 and (ball != 1 or d.t <= 1.6)
    ]
    # The first ball arrives at 1.6 s. It sits in the hand until 1.81 s,
    # falls from rest, rebounds once and settles at the calibrated floor.
    rng = np.random.default_rng(seed + 1100009)
    duration = sqrt(.92 - .65)
    for i in range(49, 180):
        t = i / 30
        dt = max(0., t - 1.81)
        x = .59 + .10 * min(dt, duration)
        y = .65 + dt**2
        if dt > duration:
            u = min(dt - duration, .7 * duration)
            x += .03 * u
            y = .92 - .7 * duration * u + u**2
        d = Detection(frame_idx=i, t=t, x=x + rng.normal(0, .008), y=y + rng.normal(0, .008))
        samples.append((5 if scene == "swap" and i >= 55 else 1, d))
        if scene == "spare" and 67 <= i <= 71:
            samples.append((4, Detection(frame_idx=i, t=t, x=.59, y=.65)))

    samples.sort(key=lambda item: item[1].frame_idx)
    positions = defaultdict(dict)
    for ball, d in samples:
        positions[d.frame_idx][ball] = (d.x, d.y)
    video = tmp_path / f"session-{floor}.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (480, 320))
    assert writer.isOpened()
    background = np.full((320, 480, 3), 48, np.uint8)
    for i in range(180):
        frame = render_frame(background, positions[i], radius=8)[0]
        writer.write(background if scene == "gap" and i == 55 else frame)
    writer.release()
    drops = DropTimeline(source=str(video), provisional=True)
    catches = []
    final, _ = run_live(
        str(video), FakeDetector([d for _, d in samples]), display=False, check_floor_y=floor,
        config=RealtimeConfig(catch_matching=mode), drop_timeline=drops, catch_events=catches,
    )
    assert final.catches_total == len(catches)
    assert final.drops_total == len(drops.report["confirmations"])
    return catches, drops.report["confirmations"]


@pytest.mark.parametrize("seed", [831082, 831119])
@pytest.mark.parametrize("mode", ["paired", "flight"])
def test_floor_loss_keeps_the_earlier_catch_and_later_catches(tmp_path, seed, mode):
    before, losses = _replay(tmp_path, seed, mode, floor=None)
    assert losses == []
    catches, drops = _replay(tmp_path, seed, mode)
    assert catches == before
    assert catches[0]["estimated_event_t"] == pytest.approx(1.6, abs=.03)
    assert len(drops) == 1
    assert drops[0]["estimated_event_t"] == pytest.approx(1.81, abs=.02)
    assert drops[0]["phase"] == "feed"
    assert drops[0]["state_t"] > 2.33


@pytest.mark.parametrize(("scene", "floor"), [
    ("slip", None), ("slip", .8), ("slip", .96), ("swap", .92), ("spare", .92), ("gap", .92),
])
def test_uncertain_ownership_or_floor_keeps_original_result(tmp_path, scene, floor):
    _, drops = _replay(tmp_path, 831082, scene=scene, floor=floor)
    assert drops == []
