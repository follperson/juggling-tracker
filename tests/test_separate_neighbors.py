"""An enrolled prop passes a narrow strip of the same color at the apex."""
import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.detect.registered import register_ball, registered_proposals
from juggletrack.pipeline.offline import load_detections_jsonl

GREEN = (35, 206, 84)


def pass_by(mode="gap", width=480, height=360):
    frames = []
    for i in range(11):
        image = np.full((height, width, 3), (38, 41, 55), np.uint8)
        x = width//2 + int((i-5)*9.6)
        y = 120 + int(.38*(i-5)**2)
        tip = 113 if mode == "touch" else 112
        cv2.rectangle(image, (width//2-1, 0), (width//2+1, tip), GREEN, -1)
        if i == 5 and mode == "accent":
            cv2.rectangle(image, (x-6, y-6), (x+6, y+6), GREEN, -1)
        elif i != 5 or mode != "hidden":
            cv2.circle(image, (x, y), 6, GREEN, -1)
        frames.append((i, i/30, image))
    profile = register_ball(frames[0][2], width//2-48, 129, 6)
    return frames, profile


@pytest.mark.parametrize("width,height", [(480, 360), (360, 480)])
def test_separate_neighbors_recovers_observed_center_only(width, height):
    frames, profile = pass_by(width=width, height=height)
    ordinary = list(registered_proposals(iter(frames), [profile]))
    assert [d.frame_idx for d in ordinary] == [i for i in range(11) if i != 5]
    recovered = list(registered_proposals(iter(frames), [profile], separate_neighbors=True))
    assert recovered[:5]+recovered[6:] == ordinary
    hit = recovered[5]
    assert hit.frame_idx == 5 and hit.t == frames[5][1]
    assert (hit.x*width, hit.y*height) == pytest.approx((width//2, 120))


@pytest.mark.parametrize("mode", ["touch", "hidden", "accent", "short", "skipped"])
def test_separate_neighbors_needs_round_pixels_and_two_confirmed_sides(mode):
    frames, profile = pass_by(mode)
    if mode == "short":
        frames = frames[3:]
    if mode == "skipped":
        del frames[4]
    ordinary = list(registered_proposals(iter(frames), [profile]))
    assert ordinary and all(d.frame_idx != 5 for d in ordinary)
    assert list(registered_proposals(iter(frames), [profile], separate_neighbors=True)) == ordinary


def test_separate_neighbors_export(tmp_path):
    frames, profile = pass_by()
    video = tmp_path/"pass.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 30., (480, 360))
    assert writer.isOpened()
    try:
        for _, _, image in frames:
            writer.write(image)
    finally:
        writer.release()
    config = tmp_path/"green.json"
    config.write_text(profile.model_dump_json())
    out = tmp_path/"points.jsonl"
    args = ["balls", "propose", str(video), "--profile", str(config), "--out", str(out),
            "--separate-neighbors"]
    runner = CliRunner()
    for incompatible in ["--merge-overlapping-profiles", "--ballistic-apex"]:
        assert runner.invoke(app, [*args, incompatible]).exit_code == 2
        assert not out.exists()
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert [d.frame_idx for d in load_detections_jsonl(out)] == list(range(11))
