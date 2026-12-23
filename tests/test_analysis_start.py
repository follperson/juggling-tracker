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


@pytest.mark.parametrize("bound", ["--from-s", "--to-s"])
def test_replay_cannot_overwrite_original_detector_binding(tmp_path, bound):
    video = tmp_path / "setup.mp4"
    write_test_video(video)
    out = tmp_path / "original"
    run_offline(video, FakeDetector([]), out_dir=out, save_intermediates=True)
    stream = out / "detections.jsonl"
    report = out / "analysis.json"
    before = report.read_bytes()
    result = CliRunner().invoke(app, [
        "analyze", str(video), "--detections", str(stream), bound, "1",
        "--no-overlay", "--out", str(out),
    ])
    assert result.exit_code == 2 and "--out" in cli_words(result.output)
    assert report.read_bytes() == before


def test_parked_ball_after_practice_cannot_erase_the_previous_run(tmp_path):
    video = tmp_path / "finish.mp4"
    write_test_video(video, n_frames=36 * 30, size=(64, 48))
    flight = [
        d.model_copy(update={"frame_idx": d.frame_idx + 120, "t": d.t + 4})
        for d in simulate_cascade(n_throws=60).detections
    ]
    tail = [Detection(frame_idx=i, t=i / 30, x=.5, y=.35) for i in range(33 * 30, 36 * 30)]
    rows = flight + tail
    clean = run_offline(video, flight, stride=3)
    assert sum(r.catches for r in clean.session.runs) == 60
    out = tmp_path / "original"
    selected = run_offline(video, FakeDetector(rows), stride=3, to_s=33.,
                           out_dir=out, save_intermediates=True)
    assert selected.detections == clean.detections
    assert selected.session.arcs == clean.session.arcs
    assert selected.session.runs == clean.session.runs
    assert not selected.session.drops
    stream = out / "detections.jsonl"
    assert load_detections_jsonl(stream) == [d for d in rows if d.frame_idx % 3 == 0]

    replay = tmp_path / "replay"
    result = CliRunner().invoke(app, [
        "analyze", str(video), "--detections", str(stream), "--to-s", "33",
        "--no-overlay", "--out", str(replay),
    ])
    assert result.exit_code == 0, result.output
    assert "Choose a pause after the last catch" in cli_words(result.output)
    report = json.loads((replay / "analysis.json").read_bytes())
    assert report["meta"]["analysis_to_s"] == 33.
    for key in ("runs", "arcs", "catches", "drops"):
        assert report[key] == clean.session.model_dump(mode="json")[key]


def test_exclusive_end_uses_observation_time_and_keeps_stride_phase(tmp_path):
    video = tmp_path / "clock.mp4"
    write_test_video(video)
    rows = [Detection(frame_idx=i, t=t, x=.5, y=.5)
            for i, t in enumerate([0., .04, .06, .071, .08, .11, .15])]
    selected = run_offline(video, rows, stride=2, from_s=.06, to_s=.15)
    assert selected.detections == [rows[2], rows[4]]
    assert "analysis_to_s" not in run_offline(video, rows).session.meta


@pytest.mark.parametrize("end", ["nan", "inf", "-1", "0", "0.5", "1"])
def test_invalid_end_preserves_previous_output(tmp_path, end):
    video, stream = tmp_path / "finish.mp4", tmp_path / "dets.jsonl"
    write_test_video(video)
    save_detections_jsonl([], stream)
    out = tmp_path / "out"
    out.mkdir()
    previous = out / "analysis.json"
    previous.write_text("previous")
    result = CliRunner().invoke(app, [
        "analyze", str(video), "--detections", str(stream), "--from-s", "1",
        "--to-s", end, "--no-overlay", "--out", str(out),
    ])
    assert result.exit_code == 2 and "--to-s" in cli_words(result.output)
    assert previous.read_text() == "previous"
    with pytest.raises(ValueError, match="analysis end"):
        run_offline(video, [], from_s=1., to_s=float(end))
