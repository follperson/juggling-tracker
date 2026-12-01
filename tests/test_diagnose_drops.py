import importlib.util
import json
from pathlib import Path

import pytest

from juggletrack.types import ColorRecoveredRun, SessionResult

SCRIPT = Path(__file__).parents[1] / "scripts" / "diagnose_drops.py"
spec = importlib.util.spec_from_file_location("diagnose_drops", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_local_height_runs_remain_recorded_but_are_not_rederived(tmp_path, monkeypatch):
    saved = SessionResult(
        hand_line_y=0.2,
        runs=[ColorRecoveredRun(start_t=0, end_t=1, catches=1, throws=1,
                                hand_line_y=0.7)],
    )
    source = tmp_path / "analysis.json"
    source.write_text(saved.model_dump_json())
    target = tmp_path / "trace.json"
    monkeypatch.setattr("sys.argv", [str(SCRIPT), str(source), "--out", str(target)])
    module.main()
    report = json.loads(target.read_text())
    assert report["recorded_runs"] == json.loads(source.read_text())["runs"]
    assert report["scope"]["skipped_local_height_run_indices"] == [0]
    assert report["scope"]["estimated_run_indices"] == []
    assert report["diagnostic_rederived_run_ends"] == []


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_refuses_input_aliases(tmp_path, monkeypatch, alias):
    source = tmp_path / "analysis.json"
    raw = SessionResult().model_dump_json()
    source.write_text(raw)
    target = tmp_path / "trace.json"
    if alias == "same":
        target = source
    elif alias == "symlink":
        target.symlink_to(source)
    else:
        target.hardlink_to(source)
    monkeypatch.setattr("sys.argv", [str(SCRIPT), str(source), "--out", str(target)])
    with pytest.raises(SystemExit):
        module.main()
    assert source.read_text() == raw
