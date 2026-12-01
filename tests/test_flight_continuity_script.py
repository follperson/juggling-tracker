import json
import subprocess
import sys
from pathlib import Path

from tests.helpers import write_test_video
from tests.test_flight_score import _inputs, _save_clip

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "flight_continuity.py"


def run(data, out, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(out), "--root", str(data / "outputs"),
         "--csv-dir", str(data / "csv"), "--video-dir", str(data / "videos"), *args],
        cwd=data.parent, capture_output=True, text=True,
    )


def make_clip(tmp_path):
    data = tmp_path / "data"
    predictions = _save_clip(data, "cascade")
    n_frames = len((data / "csv" / "cascade.csv").read_text().splitlines()) - 1
    write_test_video(data / "videos" / "cascade.MP4", n_frames=n_frames,
                     fps=30, size=(320, 240))
    return data, predictions


def test_script_reports_controls_reproducibly_without_mutating_inputs(tmp_path):
    data, _ = make_clip(tmp_path)
    before = _inputs(data)
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    for out in (first, second):
        proc = run(data, out, "--controls")
        assert proc.returncode == 0, proc.stderr
    assert first.read_bytes() == second.read_bytes()
    assert _inputs(data) == before
    row = json.loads(first.read_text())["clips"]["cascade"]
    assert row["flights"] == 24
    assert row["visible_recall"] == 1
    controls = row["controls"]
    assert controls["label_centers"] == controls["duplicated_labels"]
    assert controls["empty"]["matched_frames"] == 0
    assert 0 < controls["apex_gap"]["visible_recall"] < 1
    assert controls["apex_gap"]["longest_miss_s"] > 0


def test_script_refuses_input_alias_and_mismatched_source_lengths(tmp_path):
    data, predictions = make_clip(tmp_path)
    alias = tmp_path / "alias.json"
    alias.symlink_to(predictions)
    before = predictions.read_bytes()
    proc = run(data, alias)
    assert proc.returncode == 2
    assert "overwrite an input" in proc.stderr
    assert predictions.read_bytes() == before
    write_test_video(data / "videos" / "cascade.MP4", n_frames=5, fps=30, size=(320, 240))
    proc = run(data, tmp_path / "report.json")
    assert proc.returncode == 2
    assert "frame counts" in proc.stderr
