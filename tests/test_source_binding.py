"""A matching clock is not evidence that detections came from those pixels."""
import json
import shutil

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.types import Detection
from tests.helpers import write_test_video

runner = CliRunner()


@pytest.fixture()
def recorded(tmp_path, monkeypatch):
    video, wrong = tmp_path / "source.mp4", tmp_path / "wrong.mp4"
    centers = write_test_video(video, n_frames=12)
    writer = cv2.VideoWriter(str(wrong), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    assert writer.isOpened()
    for _ in centers:
        writer.write(np.full((240, 320, 3), (0, 0, 180), dtype=np.uint8))
    writer.release()
    dets = [Detection(frame_idx=i, t=i / 30, x=x, y=y) for i, (x, y) in enumerate(centers)]
    monkeypatch.setattr("juggletrack.cli._resolve_model", lambda _: "test")
    monkeypatch.setattr("juggletrack.detect.yolo.YOLODetector", lambda **_: FakeDetector(dets))
    return video, wrong


def detect(video, out, stride=1):
    result = runner.invoke(app, ["analyze", str(video), "--out", str(out), "--no-overlay",
                                "--save-intermediates", "--no-recover-color-runs",
                                "--stride", str(stride)])
    assert result.exit_code == 0, result.output
    return out / "detections.jsonl"


@pytest.mark.parametrize("stride", [1, 2])
def test_detector_origin_survives_move_and_stride_but_rejects_same_clock_wrong_pixels(
    recorded, tmp_path, stride,
):
    video, wrong = recorded
    source = detect(video, tmp_path / "raw", stride)
    meta = json.loads(source.with_name("analysis.json").read_text())["meta"]
    assert meta["detector_source_sha256"] == sha256_file(video)
    assert meta["detector_detections_sha256"] == sha256_file(source)
    moved = tmp_path / "moved"
    shutil.copytree(source.parent, moved)
    source = moved / source.name
    for command in ("analyze", "tracks"):
        out = tmp_path / "must-not-create" / command
        args = (["analyze", str(wrong), "--detections", str(source), "--no-overlay"]
                if command == "analyze" else ["tracks", str(source), "--video", str(wrong)])
        result = runner.invoke(app, [*args, "--out", str(out)])
        assert result.exit_code == 2, result.output
        assert "SHA-256" in result.output
        assert not out.parent.exists()
    out = tmp_path / "correct.json"
    result = runner.invoke(app, ["tracks", str(source), "--video", str(video), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())["meta"]["detector_source_binding"] == "verified_detector_source"
    # The path is unchanged, but replacing its bytes must also be rejected.
    shutil.copyfile(wrong, video)
    result = runner.invoke(app, ["tracks", str(source), "--video", str(video),
                                "--out", str(tmp_path / "overwritten.json")])
    assert result.exit_code == 2


@pytest.mark.parametrize("adjacent", ["absent", "unrelated", "overwritten-stream"])
def test_legacy_or_stale_metadata_is_usable_but_never_certifies_detector_origin(
    recorded, tmp_path, adjacent,
):
    video, wrong = recorded
    source = detect(video, tmp_path / "raw")
    report = source.with_name("analysis.json")
    if adjacent == "absent":
        report.unlink()
    elif adjacent == "unrelated":
        data = json.loads(report.read_text())
        data["meta"]["detector_detections_sha256"] = "0" * 64
        report.write_text(json.dumps(data))
    else:
        source.write_bytes(source.read_bytes() + b"\n")
    # Both videos have the same clock and dimensions, so legacy clock validation
    # accepts this. The export must explicitly leave the detector origin unbound.
    out = tmp_path / "legacy.json"
    result = runner.invoke(app, ["tracks", str(source), "--video", str(wrong), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())["meta"]["detector_source_binding"] == "unbound"
    replay = tmp_path / "replay"
    result = runner.invoke(app, ["analyze", str(wrong), "--detections", str(source),
                                "--no-overlay", "--save-intermediates", "--out", str(replay)])
    assert result.exit_code == 0, result.output
    meta = json.loads((replay / "analysis.json").read_text())["meta"]
    assert not any(k.startswith("detector_") for k in meta)


def test_verified_replay_does_not_claim_a_new_detector_pass(recorded, tmp_path):
    video, _ = recorded
    source = detect(video, tmp_path / "raw")
    out = tmp_path / "replay"
    result = runner.invoke(app, ["analyze", str(video), "--detections", str(source),
                                "--no-overlay", "--save-intermediates", "--stride", "2",
                                "--out", str(out)])
    assert result.exit_code == 0, result.output
    meta = json.loads((out / "analysis.json").read_text())["meta"]
    assert not any(k.startswith("detector_") for k in meta)


def test_concurrent_replacement_cannot_bind_another_writers_bytes(recorded, tmp_path, monkeypatch):
    from pathlib import Path

    from juggletrack.pipeline import source_binding
    from juggletrack.tracking.export import export_tracks

    video, wrong = recorded
    out = tmp_path / "interleaved"
    out.mkdir()
    previous_report = '{"meta": {"old_complete_report": true}}'
    (out / "analysis.json").write_text(previous_report)
    original_save = source_binding.save_bound_stream
    original_replace = Path.replace
    captured = {}

    def other_writer_replaces_target(detections, path):
        own_digest = original_save(detections, path)
        captured["own_digest"] = own_digest
        # Writer B publishes a different complete stream after A's stream rename
        # but before A gets to publish its analysis report.
        original_save([Detection(frame_idx=0, t=0, x=.1, y=.1)], path)
        return own_digest

    def observe_report_replace(path, target):
        if Path(target).name == "analysis.json":
            assert path.name.startswith(".analysis-")
            assert Path(target).read_text() == previous_report
            assert json.loads(path.read_text())["meta"]["detector_source_sha256"] == sha256_file(video)
            captured["atomic_report"] = True
        return original_replace(path, target)

    monkeypatch.setattr(source_binding, "save_bound_stream", other_writer_replaces_target)
    monkeypatch.setattr(Path, "replace", observe_report_replace)
    source = detect(video, out)
    meta = json.loads((out / "analysis.json").read_text())["meta"]
    assert captured["atomic_report"]
    assert meta["detector_detections_sha256"] == captured["own_digest"]
    assert meta["detector_detections_sha256"] != sha256_file(source)
    assert not list(out.glob(".detections-*"))
    assert not list(out.glob(".analysis-*"))
    # The torn pair is detectable and unbound; neither video gets certified.
    for i, supplied in enumerate((video, wrong)):
        destination = tmp_path / f"tracks-{i}.json"
        export_tracks(source, destination, video=supplied)
        assert json.loads(destination.read_text())["meta"]["detector_source_binding"] == "unbound"


@pytest.mark.parametrize("empty", [False, True])
def test_adjacent_report_does_not_bind_renamed_identical_stream(
    recorded, tmp_path, monkeypatch, empty,
):
    video, wrong = recorded
    if empty:
        monkeypatch.setattr("juggletrack.detect.yolo.YOLODetector", lambda **_: FakeDetector([]))
    source = detect(video, tmp_path / "raw")
    renamed = source.with_name("unrelated.jsonl")
    shutil.copyfile(source, renamed)
    assert sha256_file(renamed) == sha256_file(source)
    out = tmp_path / "unrelated-tracks.json"
    result = runner.invoke(app, ["tracks", str(renamed), "--video", str(wrong), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())["meta"]["detector_source_binding"] == "unbound"
