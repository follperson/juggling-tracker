import json

import cv2
import numpy as np
import pytest

from juggletrack.data import flight_enrollment as module
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.types import Arc, Detection, SessionResult


@pytest.fixture
def source(tmp_path, monkeypatch):
    video, detections = tmp_path/"source.mp4", tmp_path/"detections.jsonl"
    video.write_bytes(b"source fixture")
    arc = Arc(id=4, t_start=0., t_end=1., ay=1., by=-1., cy=.5,
              bx=.2, cx=.35, n_points=11, rmse=.001)
    points = [Detection(frame_idx=i, t=i/10, x=arc.x_at(i/10), y=arc.y_at(i/10),
                        w=.24, h=.24) for i in range(11)]
    save_detections_jsonl(points, detections)
    frames = []
    for i in range(13):
        image = np.full((200, 200, 3), 220, np.uint8)
        if i <= 10:
            cv2.circle(image, (round(200*points[i].x), round(200*points[i].y)), 24, (0, 0, 180), -1)
        frames.append((i, i/10, image))
    class Reader:
        def __init__(self, path):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def frames(self):
            yield from frames
    monkeypatch.setattr(module, "VideoReader", Reader)
    monkeypatch.setattr(module, "_source_frame_pts", lambda path: [2+i/10 for i in range(13)])
    monkeypatch.setattr(module, "analyze_detections", lambda ds, **kwargs: SessionResult(arcs=[arc]))
    return video, detections, frames


def test_native_offset_inclusive_cutoff_exports_portable_bank(source, tmp_path):
    video, detections, _ = source
    report = module.enroll_flights(video, detections, tmp_path/"bank", before=1., broaden=True)
    assert len(report["profiles"]) == 1
    assert report["decoded_prefix_frames"] == 11
    assert report["source_first_pts"] == 2.
    assert max(row["t"] for row in report["samples"]) == 1.
    assert all(row["source_pts"] >= 2 for row in report["samples"])
    assert all(row["detection"]["frame_idx"] == row["frame_idx"] for row in report["samples"])
    profile = json.loads((tmp_path/"bank/profile-0.json").read_text())
    assert profile == report["profiles"][0]["profile"]
    assert len(report["source_sha256"]) == 64


@pytest.mark.parametrize("split_hues", [False, True])
def test_later_pixels_cannot_change_exported_bank(source, tmp_path, split_hues):
    video, detections, frames = source
    first = module.enroll_flights(video, detections, tmp_path/"one", before=1., split_hues=split_hues)
    frames[11][2][:] = 0
    frames[12][2][:] = 255
    second = module.enroll_flights(video, detections, tmp_path/"two", before=1., split_hues=split_hues)
    assert first["profiles"] == second["profiles"]
    assert first["decoded_prefix_bgr_sha256"] == second["decoded_prefix_bgr_sha256"]
    if split_hues:
        assert first["grouping"] == "shared_palette"
        assert first["profiles"][0]["arc_ids"] == [4]
        assert len(first["profiles"][0]["source_frames"]) >= 3


def test_bad_clock_and_overwrite_fail_before_output(source, tmp_path):
    video, detections, _ = source
    output = tmp_path/"bank"
    output.mkdir()
    with pytest.raises(ValueError, match="already exist"):
        module.enroll_flights(video, detections, output, before=1.)
    row = Detection(frame_idx=1, t=.2, x=.5, y=.5, w=.2, h=.2)
    save_detections_jsonl([row], detections)
    with pytest.raises(ValueError, match="time disagrees"):
        module.enroll_flights(video, detections, tmp_path/"bad", before=1.)
    assert not (tmp_path/"bad").exists()


@pytest.mark.parametrize("split_hues", [False, True])
def test_empty_support_abstains_and_invalid_cutoff_fails(source, tmp_path, monkeypatch, split_hues):
    video, detections, _ = source
    monkeypatch.setattr(module, "analyze_detections", lambda ds, **kwargs: SessionResult())
    result = module.enroll_flights(video, detections, tmp_path/"empty", before=1., split_hues=split_hues)
    assert result["abstained"] and not result["profiles"]
    for value in (0., -1., float("nan"), True):
        with pytest.raises(ValueError):
            module.enroll_flights(video, detections, tmp_path/"invalid", before=value)


def test_shorter_donor_records_observed_end(source, tmp_path):
    video, detections, _ = source
    result = module.enroll_flights(video, detections, tmp_path/"short", before=12.)
    assert result["before"] == 12.
    assert result["observed_end"] == pytest.approx(1.2)
    assert result["decoded_prefix_frames"] == 13


def test_write_failure_removes_partial_bank(source, tmp_path, monkeypatch):
    from pathlib import Path

    video, detections, _ = source
    original = Path.write_text
    def fail_receipt(self, *args, **kwargs):
        if self.name == "enrollment.json":
            raise OSError("simulated full disk")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "write_text", fail_receipt)
    with pytest.raises(OSError, match="full disk"):
        module.enroll_flights(video, detections, tmp_path/"partial", before=1.)
    assert not (tmp_path/"partial").exists()
