"""Enrollment packages retain real source evidence, never future labels."""
import hashlib
import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data import color_enrollment as enrollment
from juggletrack.detect.registered import BallProfile


@pytest.fixture
def video(tmp_path, monkeypatch):
    path = tmp_path / "calibration.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10., (240, 200))
    for _ in range(12):
        image = np.zeros((200, 240, 3), dtype=np.uint8)
        cv2.circle(image, (100, 100), 18, (0, 0, 230), -1)
        writer.write(image)
    writer.release()
    # Native metadata is synthetic here; real ffprobe is exercised in the local CLI receipt.
    monkeypatch.setattr(enrollment, "_source_frame_pts", lambda _: [i / 10 for i in range(12)])
    return path


def sample(video, **kwargs):
    return enrollment.enroll_color(video, **{
        "frame": 2, "circle": (100, 100, 18), "before_s": .5,
        "note": "Held red prop, full silhouette reviewed", **kwargs,
    })


def test_cli_package_is_reusable_and_bound_to_native_pixels(video, tmp_path):
    out = tmp_path / "new-package"
    result = CliRunner().invoke(app, ["balls", "enroll-color", str(video), "--frame", "2",
                                      "--circle", "100", "100", "18", "--before-s", ".5",
                                      "--note", "Held red prop", "--out", str(out)])
    assert result.exit_code == 0, result.output
    profile = BallProfile.model_validate_json((out / "profile.json").read_text())
    receipt = json.loads((out / "enrollment.json").read_text())
    assert receipt["profile"] == profile.model_dump()
    assert receipt["source_sha256"] == hashlib.sha256(video.read_bytes()).hexdigest()
    assert receipt["session_t"] == pytest.approx(.2)
    assert receipt["source_pts_s"] - receipt["source_pts_offset_s"] == receipt["session_t"]
    assert receipt["timestamp_mode"] == "ffprobe_frame_pts_no_fallback"
    assert receipt["declared_before_s"] == .5
    with enrollment.VideoReader(video) as reader:
        image = next(im for i, _, im in reader.frames() if i == 2)
    assert receipt["frame_bgr_sha256"] == hashlib.sha256(image.tobytes()).hexdigest()


@pytest.mark.parametrize("cutoff", [.2, .1, float("nan"), True])
def test_cutoff_must_follow_selected_frame(video, cutoff):
    with pytest.raises(ValueError, match="cutoff|before_s"):
        sample(video, before_s=cutoff)


def test_native_clock_disagreement_fails(video, monkeypatch):
    monkeypatch.setattr(enrollment, "_source_frame_pts", lambda _: [1. + i * .11 for i in range(12)])
    with pytest.raises(ValueError, match="disagrees"):
        sample(video)


def test_source_mutation_fails(video, monkeypatch):
    hashes = iter(["a" * 64, "b" * 64])
    monkeypatch.setattr(enrollment, "sha256_file", lambda _: next(hashes))
    with pytest.raises(ValueError, match="source changed"):
        sample(video)


def test_existing_package_is_preserved(video, tmp_path):
    profile, receipt = sample(video)
    out = tmp_path / "package"
    enrollment.write_enrollment(out, profile, receipt)
    original = (out / "enrollment.json").read_bytes()
    with pytest.raises(FileExistsError):
        enrollment.write_enrollment(out, profile, {"different": True})
    assert (out / "enrollment.json").read_bytes() == original


def test_late_or_invalid_selection_never_creates_output(video, tmp_path):
    out = tmp_path / "invalid"
    result = CliRunner().invoke(app, ["balls", "enroll-color", str(video), "--frame", "2",
                                      "--circle", "100", "100", "18", "--before-s", ".1",
                                      "--note", "Held red prop", "--out", str(out)])
    assert result.exit_code != 0
    assert not out.exists()


def test_missing_native_pts_does_not_fall_back_to_fps(video, monkeypatch):
    def unavailable(_):
        raise ValueError("native PTS unavailable")

    monkeypatch.setattr(enrollment, "_source_frame_pts", unavailable)
    with pytest.raises(ValueError, match="native PTS unavailable"):
        sample(video)


def test_cutoff_uses_nonzero_epoch_irregular_native_pts(video, monkeypatch):
    pts = [5., 5.08, 5.27, 5.31, 5.48, 5.6, 5.7, 5.8, 5.9, 6., 6.1, 6.2]
    original_frames = enrollment.VideoReader.frames

    def native_frames(reader):
        for i, _, image in original_frames(reader):
            yield i, pts[i] - pts[0], image

    monkeypatch.setattr(enrollment, "_source_frame_pts", lambda _: pts)
    monkeypatch.setattr(enrollment.VideoReader, "frames", native_frames)
    with pytest.raises(ValueError, match="precede cutoff"):
        sample(video, before_s=.25)  # idx/fps=.2 would incorrectly allow sampling.
    _, receipt = sample(video, before_s=.3)
    assert receipt["source_pts_offset_s"] == 5.
    assert receipt["source_pts_s"] == 5.27
    assert receipt["session_t"] == pytest.approx(.27)


def test_cutoff_beyond_eof_allows_last_frame_without_inventing_duration(video):
    _, receipt = sample(video, frame=11, before_s=10.)
    assert receipt["session_t"] == pytest.approx(1.1)
    assert receipt["declared_before_s"] == 10.
    assert receipt["recorded_last_frame_session_t"] == pytest.approx(1.1)
