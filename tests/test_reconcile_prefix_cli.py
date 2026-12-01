import hashlib
import json

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.sim import simulate_cascade
from tests.helpers import cli_words, write_test_video


@pytest.fixture
def recording(tmp_path):
    video = tmp_path / "test.mp4"
    primary = tmp_path / "primary.jsonl"
    supplemental = tmp_path / "colors.jsonl"
    detections = simulate_cascade(n_throws=14, fps=30.0, seed=1).detections
    write_test_video(video, n_frames=1 + max(d.frame_idx for d in detections), fps=30)
    save_detections_jsonl(detections, primary)
    supplemental.write_bytes(b"")
    return video, primary, supplemental


def test_reconciles_native_clock_video_with_empty_supplement(recording, tmp_path):
    video, primary, supplemental = recording
    out = tmp_path / "report.json"
    runner = CliRunner()
    result = runner.invoke(app, ["reconcile-prefix", str(video), "--detections", str(primary),
                                 "--proposals", str(supplemental), "--out", str(out)])
    assert result.exit_code == 0, result.output
    live = tmp_path / "live"
    result = runner.invoke(app, ["live", str(video), "--detections", str(primary),
                                 "--catch-events", "--catch-matching", "persistent", "--no-display",
                                 "--out", str(live)])
    assert result.exit_code == 0, result.output
    previous = json.loads((live / "live_session.json").read_text())["catch_events"]["confirmations"]
    actual = json.loads(out.read_text())
    assert actual["catches_total"] == len(previous) > 0
    assert actual["supplemental_catches_total"] == 0
    assert [r["estimated_event_t"] for r in actual["confirmations"]] == pytest.approx(
        [r["estimated_event_t"] for r in previous])
    assert [r["issued_frame"] for r in actual["confirmations"]] == [r["frame_idx"] for r in previous]
    assert actual["inputs"]["primary"]["detections_sha256"] == hashlib.sha256(primary.read_bytes()).hexdigest()
    assert actual["inputs"]["proposals"]["detector_source_binding"] == "unbound"


def test_mistimed_proposals_preserve_existing_report(recording, tmp_path):
    video, primary, supplemental = recording
    row = json.loads(primary.read_text().splitlines()[0])
    row["t"] += .1
    supplemental.write_text(json.dumps(row))
    out = tmp_path / "report.json"
    out.write_text("existing review")
    result = CliRunner().invoke(app, ["reconcile-prefix", str(video), "--detections", str(primary),
                                      "--proposals", str(supplemental), "--out", str(out)])
    assert result.exit_code == 2
    assert "clock" in cli_words(result.output)
    assert out.read_text() == "existing review"
