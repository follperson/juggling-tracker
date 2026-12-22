"""Choosing a practice start must leave the original recording reusable."""
import json

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline.offline import (
    load_detections_jsonl, run_offline, save_detections_jsonl,
)
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.sim import simulate_cascade
from juggletrack.types import Detection
from tests.helpers import cli_words, write_test_video


def test_skip_setup_preserves_clean_flights_and_saved_observations(tmp_path):
    video = tmp_path / "setup.mp4"
    parked = [Detection(frame_idx=i, t=i / 30, x=.5, y=.35) for i in range(90)]
    flight = [
        d.model_copy(update={"frame_idx": d.frame_idx + 120, "t": d.t + 4})
        for d in simulate_cascade(n_throws=60).detections
    ]
    write_test_video(video, n_frames=flight[-1].frame_idx + 1, size=(64, 48))
    rows = parked + flight
    clean = run_offline(video, flight, stride=3).session
    assert sum(r.catches for r in clean.runs) == 60
    out = tmp_path / "detector"
    selected = run_offline(video, FakeDetector(rows), stride=3, from_s=4.,
                           out_dir=out, save_intermediates=True)
    assert selected.detections == [d for d in flight if d.frame_idx % 3 == 0]
    assert selected.detections[0].t == 4.5
    stream = out / "detections.jsonl"
    assert load_detections_jsonl(stream) == [d for d in rows if d.frame_idx % 3 == 0]
    assert selected.session.meta["detector_detections_sha256"] == sha256_file(stream)
    replay = tmp_path / "replay"
    result = CliRunner().invoke(app, [
        "analyze", str(video), "--detections", str(stream), "--from-s", "4",
        "--no-overlay", "--save-intermediates", "--out", str(replay),
    ])
    assert result.exit_code == 0, result.output
    assert (replay / "detections.jsonl").read_bytes() == stream.read_bytes()
    report = json.loads((replay / "analysis.json").read_bytes())
    assert report["meta"]["analysis_from_s"] == 4.
    assert "detector_binding_version" not in report["meta"]
    for key in ("runs", "arcs", "catches", "drops"):
        assert report[key] == selected.session.model_dump(mode="json")[key] == clean.model_dump(mode="json")[key]


def test_saved_clock_selects_start_without_rephasing_stride(tmp_path):
    video = tmp_path / "practice.mp4"
    write_test_video(video)
    rows = [Detection(frame_idx=i, t=t, x=.5, y=.5)
            for i, t in enumerate([0., .04, .06, .071, .08, .11, .15])]
    run = run_offline(video, rows, stride=2, from_s=.08)
    assert run.detections == [rows[4], rows[6]]
    assert "analysis_from_s" not in run_offline(video, rows).session.meta


@pytest.mark.parametrize("start", ["nan", "inf", "-1", "20"])
def test_invalid_start_preserves_previous_output(tmp_path, start):
    video, stream = tmp_path / "setup.mp4", tmp_path / "dets.jsonl"
    write_test_video(video)
    save_detections_jsonl([], stream)
    out = tmp_path / "out"
    out.mkdir()
    previous = out / "analysis.json"
    previous.write_text("previous")
    result = CliRunner().invoke(app, [
        "analyze", str(video), "--detections", str(stream), "--from-s", start,
        "--no-overlay", "--out", str(out),
    ])
    assert result.exit_code == 2 and "--from-s" in cli_words(result.output)
    assert previous.read_text() == "previous"


def test_replay_cannot_overwrite_original_detector_binding(tmp_path):
    video = tmp_path / "setup.mp4"
    write_test_video(video)
    out = tmp_path / "original"
    run_offline(video, FakeDetector([]), out_dir=out, save_intermediates=True)
    stream = out / "detections.jsonl"
    report = out / "analysis.json"
    before = report.read_bytes()
    result = CliRunner().invoke(app, [
        "analyze", str(video), "--detections", str(stream), "--from-s", "1",
        "--no-overlay", "--out", str(out),
    ])
    assert result.exit_code == 2 and "--out" in cli_words(result.output)
    assert report.read_bytes() == before
