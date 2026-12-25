import json

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.types import DropEvent, Run, SessionResult
from tests.helpers import cli_words

runner = CliRunner()


@pytest.fixture()
def inputs(tmp_path):
    session = SessionResult(runs=[Run(start_t=1.0, end_t=6.0, catches=12, throws=12,
                                      end_reason="stop", period_s=0.45, quality=0.8)])
    analysis = tmp_path / "analysis.json"
    analysis.write_text(session.model_dump_json())
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({
        "video": "v.mp4", "runs": [{"start_t": 1.0, "end_t": 6.0, "catches": 12}], "drops": [],
    }))
    return analysis, labels


def test_eval_creates_missing_report_directories(inputs, tmp_path):
    analysis, labels = inputs
    report = tmp_path / "nested" / "dir" / "report.json"
    result = runner.invoke(app, ["eval", str(analysis), str(labels), "--out", str(report)])
    assert result.exit_code == 0, result.output
    assert json.loads(report.read_text())["frac_catch_within_1"] == 1.0


@pytest.mark.parametrize("which", [0, 1], ids=["analysis", "labels"])
def test_eval_refuses_to_overwrite_an_input(inputs, which):
    before = [p.read_bytes() for p in inputs]
    result = runner.invoke(app, ["eval", *map(str, inputs), "--out", str(inputs[which])])
    assert result.exit_code == 2
    assert "must not overwrite an input" in cli_words(result.output)
    assert [p.read_bytes() for p in inputs] == before


def test_eval_prints_na_for_scores_with_an_empty_denominator(inputs):
    analysis, labels = inputs
    labels.write_text(json.dumps({"video": "idle.mp4", "runs": [], "drops": []}))
    result = runner.invoke(app, ["eval", str(analysis), str(labels)])
    assert result.exit_code == 0, result.output
    assert "runs: 1 predicted / 0 labeled" in result.output
    assert "run boundary IoU>=0.9: n/a" in result.output
    assert "catch count within +/-1: n/a" in result.output
    assert "drops: precision n/a recall n/a (tp=0 fp=0 fn=0)" in result.output


@pytest.mark.parametrize(("labeled_runs", "predicted", "labeled", "unmeasured"), [
    (True, [], [], {"drop_precision", "drop_recall"}),
    (True, [3.0], [], {"drop_recall"}),
    (True, [], [6.0], {"drop_precision"}),
    (False, [3.0], [6.0], {"frac_runs_iou90", "frac_catch_within_1"}),
], ids=["no_drops", "false_drop_only", "missed_drop_only", "no_labeled_runs"])
def test_eval_report_holds_null_only_where_nothing_was_measured(
    inputs, tmp_path, labeled_runs, predicted, labeled, unmeasured,
):
    analysis, labels = inputs
    session = SessionResult.model_validate_json(analysis.read_text())
    session.drops = [DropEvent(t=t, x=0.5, arc_id=None) for t in predicted]
    analysis.write_text(session.model_dump_json())
    truth = json.loads(labels.read_text())
    truth["drops"] = labeled
    if not labeled_runs:
        truth["runs"] = []
    labels.write_text(json.dumps(truth))
    report = tmp_path / "report.json"
    result = runner.invoke(app, ["eval", str(analysis), str(labels), "--out", str(report)])
    assert result.exit_code == 0, result.output
    document = json.loads(report.read_text())
    scores = ("frac_runs_iou90", "frac_catch_within_1", "drop_precision", "drop_recall")
    assert {key for key in scores if document[key] is None} == unmeasured


@pytest.mark.parametrize("document", [
    {},
    {"t": 30.0, "catches_total": 12, "drops_total": 1, "runs_completed": 1, "run_active": False},
], ids=["empty_object", "live_session"])
def test_eval_rejects_analysis_without_schema_version(inputs, document):
    analysis, labels = inputs
    analysis.write_text(json.dumps(document))
    result = runner.invoke(app, ["eval", str(analysis), str(labels)])
    assert result.exit_code == 2
    assert "schema_version" in cli_words(result.output)
    assert "runs:" not in result.output


@pytest.mark.parametrize("document", [
    {"schema_version": "1", "split": "development", "clips": []},
    {"schema_version": "1", "split": "development", "clips": [], "summary": {}},
], ids=["benchmark_manifest", "benchmark_report"])
def test_eval_rejects_versioned_json_that_is_not_an_analysis(inputs, document):
    analysis, labels = inputs
    analysis.write_text(json.dumps(document))
    result = runner.invoke(app, ["eval", str(analysis), str(labels)])
    assert result.exit_code == 2, result.output
    assert "has no runs, arcs key" in cli_words(result.output)
    assert "predicted" not in result.output


@pytest.mark.parametrize("text", ["null", "5"], ids=["null", "number"])
def test_eval_rejects_analysis_that_is_not_an_object(inputs, text):
    analysis, labels = inputs
    analysis.write_text(text)
    result = runner.invoke(app, ["eval", str(analysis), str(labels)])
    assert result.exit_code == 2, result.output
    assert "has no schema_version, runs, arcs key" in cli_words(result.output)


def test_eval_has_a_help_summary():
    result = runner.invoke(app, ["--help"])
    assert "Score a saved analysis.json" in cli_words(result.output)


def test_eval_includes_both_contact_reports_with_exhaustive_windows(tmp_path):
    from juggletrack.types import Arc, TimedCatch
    analysis, labels, report = [tmp_path / f"{name}.json" for name in ("analysis", "labels", "report")]
    session = SessionResult(
        arcs=[Arc(id=0, t_start=0, t_end=2, ay=1, by=-2, cy=.65,
                  bx=0, cx=.5, n_points=20, rmse=0)], hand_line_y=.65,
        runs=[Run(start_t=0, end_t=2, catches=1, throws=1, arc_ids=[0])],
        catches=[TimedCatch(t=2.3, crossing_t=2, crossing_x=.5, x=.5, arc_id=0,
                            timing_source="ball_motion")],
    )
    analysis.write_text(session.model_dump_json())
    labels.write_text(json.dumps({"video": "v", "catch_windows": [
        {"start_t": 1, "end_t": 3, "catches": [{"earliest_t": 2, "latest_t": 2.1}]}]}))
    result = runner.invoke(app, ["eval", str(analysis), str(labels), "--out", str(report),
                                 "--catch-diagnostic-tolerance", "0.25"])
    assert result.exit_code == 0, result.output
    document = json.loads(report.read_text())
    assert document["catch_timing"]["tp"] == 0
    assert document["catch_clock_comparison"]["associated_pairs"] == 1
    assert document["catch_clock_comparison"]["clocks"]["reported"]["inside_bracket"] == 0
    assert document["catch_clock_comparison"]["clocks"]["reported"]["within_diagnostic_tolerance"] == 1


def test_eval_invalid_contact_analysis_preserves_existing_output(tmp_path):
    analysis, labels, report = [tmp_path / f"{name}.json" for name in ("analysis", "labels", "report")]
    analysis.write_text(SessionResult(runs=[Run(start_t=0, end_t=2, catches=1, throws=1)]).model_dump_json())
    labels.write_text(json.dumps({"video": "v", "catch_windows": []}))
    report.write_text("preserve me")
    result = runner.invoke(app, ["eval", str(analysis), str(labels), "--out", str(report)])
    assert result.exit_code == 2, result.output
    assert report.read_text() == "preserve me"


def test_contact_only_review_does_not_label_an_unreviewed_drop_negative(tmp_path):
    from juggletrack.types import DropEvent
    analysis, labels, report = [tmp_path / f"{name}.json" for name in ("analysis", "labels", "report")]
    analysis.write_text(SessionResult(
        drops=[DropEvent(t=20, x=.5, arc_id=None)],
    ).model_dump_json())
    contact = {"video": "v", "catch_windows": [{"start_t": 1, "end_t": 2, "catches": []}]}
    labels.write_text(json.dumps(contact))
    result = runner.invoke(app, ["eval", str(analysis), str(labels), "--out", str(report)])
    assert result.exit_code == 0, result.output
    document = json.loads(report.read_text())
    assert document["evaluation_scope"] == "contact_only"
    assert "drop_fp" not in document and "n_pred_runs" not in document
    assert "drops:" not in result.output and "runs:" not in result.output
    assert document["catch_clock_comparison"]["extra_reports"] == 0
    # Explicit [] preserves full-video negative labeling and its legacy metrics.
    contact.update(runs=[], drops=[])
    labels.write_text(json.dumps(contact))
    result = runner.invoke(app, ["eval", str(analysis), str(labels), "--out", str(report)])
    assert result.exit_code == 0, result.output
    assert json.loads(report.read_text())["drop_fp"] == 1
    assert "drops:" in result.output
