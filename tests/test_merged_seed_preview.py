"""A split of the first merged match is a review alternative to the original stop."""

import hashlib
import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.detect import seed_track


def image(*centers, near_background=True):
    bg = (35, 45, 200) if near_background else (235, 235, 235)
    frame = np.full((200, 200, 3), bg, np.uint8)
    for x in centers:
        cv2.circle(frame, (x, 100), 16, (20, 30, 220), -1)
    return frame


def recording(directory, frames):
    video = directory / "source.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 25, (200, 200))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()
    region = directory / "seed.json"
    region.write_text(json.dumps(dict(
        schema_version=1, kind="source_track_seed_region",
        source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
        frame_idx=1, width=200, height=200, source_pts_s=0.04, source_pts_offset_s=0.,
        box_px=[80, 80, 120, 120],
    )))
    return video, region


def inspect(directory, video, region, name, *options):
    out = directory / f"{name}.json"
    run = CliRunner().invoke(app, [
        "inspect-seed-track", str(video), "--seed-region", str(region),
        "--out", str(out), *options,
    ])
    assert run.exit_code == 0, run.output
    return json.loads(out.read_text())


def test_native_preview_preserves_primary_stop_and_records_later_loss(tmp_path):
    frames = [image(), image(100), image(104), image(108), image()]
    video, region = recording(tmp_path, frames)
    base = inspect(tmp_path, video, region, "base", "--preview-foreground")
    report = inspect(tmp_path, video, region, "split", "--preview-foreground", "--preview-merged-seed")
    preview = report.pop("merged_seed_preview")
    assert report == base
    assert report["frames"][-1]["status"] == "abstained_no_pixel_component"
    assert "center_px" not in report["frames"][-1]
    rows = preview["frames"]
    assert [row["frame_idx"] for row in rows] == [2, 3, 4]
    assert [row["status"] for row in rows] == ["proposed", "proposed", "stopped"]
    assert rows[0]["center_px"] == pytest.approx([104, 100], abs=1)
    assert rows[1]["center_px"] == pytest.approx([108, 100], abs=1)
    assert rows[2]["stop_reason"] == "abstained_no_pixel_component"
    assert "center_px" not in rows[2]
    for row in rows:
        idx = row["frame_idx"]
        assert row["t"] == pytest.approx(idx / 25)
        assert row["frame_rgb_sha256"] == hashlib.sha256(frames[idx][:, :, ::-1].tobytes()).hexdigest()
    assert preview["kind"] == "unconfirmed_foreground_track"
    assert preview["parent"]["area_px"] > report["frames"][-1]["rejected_components"]["thresholds"]["maximum_area_px"]


@pytest.mark.parametrize("next_centers", [(), (73, 127)])
def test_absent_or_multiple_possible_subregions_produce_no_path(tmp_path, next_centers):
    video, region = recording(tmp_path, [image(), image(100), image(*next_centers)])
    report = inspect(tmp_path, video, region, "preview", "--preview-merged-seed")
    assert report["frames"][-1]["status"] == "abstained_no_pixel_component"
    assert "merged_seed_preview" not in report


def test_ordinary_first_position_prevents_later_split(tmp_path):
    video, region = recording(tmp_path, [image(), image(100),
                                          image(104, near_background=False), image(108)])
    base = inspect(tmp_path, video, region, "base")
    assert [r["status"] for r in base["frames"]] == ["seed", "observed", "abstained_no_pixel_component"]
    assert inspect(tmp_path, video, region, "preview", "--preview-merged-seed") == base


def test_short_horizon_and_seed_at_end_are_respected(tmp_path):
    video, region = recording(tmp_path, [image(), image(100), image(104), image(108)])
    seed_only = inspect(tmp_path, video, region, "one", "--max-frames", "1", "--preview-merged-seed")
    assert "merged_seed_preview" not in seed_only
    two = inspect(tmp_path, video, region, "two", "--max-frames", "2", "--preview-merged-seed")
    assert [r["frame_idx"] for r in two["merged_seed_preview"]["frames"]] == [2]
    data = json.loads(region.read_text())
    data.update(frame_idx=3, source_pts_s=.12)
    region.write_text(json.dumps(data))
    last = inspect(tmp_path, video, region, "last", "--preview-merged-seed")
    assert len(last["frames"]) == 1 and "merged_seed_preview" not in last


def test_split_must_come_from_oversized_parent_at_its_own_centroid():
    original = np.ones((70, 70), np.uint8)
    ring = np.zeros_like(original)
    cv2.circle(ring, (35, 35), 9, 1, -1)
    cv2.circle(ring, (35, 35), 3, 0, -1)
    gates = (np.array([35., 35.]), (0, 0), (70, 70), 15, 450, 24, 31)
    large = seed_track._measure_components(original, *gates)
    split = seed_track._measure_components(ring, *gates)
    assert seed_track._merged_parent(large, split, (0, 0)) is None
    ring[32:39, 32:39] = 1
    solid = seed_track._measure_components(ring, *gates)
    assert seed_track._merged_parent(solid, solid, (0, 0)) is None
    assert seed_track._merged_parent(large, solid, (0, 0))["area_px"] == 4900
