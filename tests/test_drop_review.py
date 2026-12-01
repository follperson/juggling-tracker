import hashlib
import json

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.events.catches import derive_events
from juggletrack.practice import drop_review
from juggletrack.types import Arc, DropEvent, Run, SessionResult


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"fixture video")
    analysis = tmp_path / "analysis.json"
    height = 0.6

    def flight(i, t, duration):
        return Arc(
            id=i,
            t_start=t,
            t_end=t + duration,
            ay=1,
            by=-1,
            cy=height,
            bx=0.1,
            cx=0.4,
            n_points=15,
            rmse=0.001,
        )

    arcs = [flight(1, 0.25, 1.25), flight(2, 1.25, 1.25), flight(3, 1.5, 1.0)]
    throws, catches = derive_events(arcs, height)
    assert len(catches) == 1
    session = SessionResult(
        arcs=arcs,
        hand_line_y=height,
        drops=[DropEvent(t=t, x=0.5, arc_id=idx) for idx, t in ((1, 1.25), (2, 2.25))],
        runs=[
            Run(
                arc_ids=[1, 2, 3],
                catches=len(catches),
                throws=len(throws),
                start_t=0.25,
                end_t=1.25,
                end_reason="drop",
            )
        ],
        meta={
            "detector_source_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
            "frames_decoded": 31,
            "decoded_last_t": 3.0,
        },
    )
    analysis.write_text(session.model_dump_json())
    monkeypatch.setattr(drop_review, "_source_frame_pts", lambda _: [4 + j / 10 for j in range(31)])
    return video, analysis


def test_next_confirmed_drop_ends_run_while_surviving_catch_still_counts(inputs):
    report = drop_review.review_drops(*inputs, ["0:10:14"], ["1:20:24"], "human")
    assert [
        report[k]
        for k in ("automatic_drops", "drops_after_review", "confirmed_drops", "counted_catches")
    ] == [2, 1, 1, 1]
    assert report["runs"][0]["reviewed_end_t"] == 2.25
    assert report["runs"][0]["end_basis"] == "confirmed_drop"
    assert report["drops"][0]["first_source_pts"] == 5.0
    partial = drop_review.review_drops(*inputs, ["0:10:14"], [], "human")
    assert partial["unreviewed_drops"] == 1 and partial["runs"][0]["end_basis"] == "unreviewed"


def test_all_retained_restore_group_landing_without_creating_catches(inputs):
    video, analysis = inputs
    out = analysis.parent / "review.json"
    args = ["review-drops", str(video), str(analysis), "--out", str(out)]
    runner = CliRunner()
    before = analysis.read_bytes()
    assert runner.invoke(app, args).exit_code == 0
    assert json.loads(out.read_text())["unreviewed_drops"] == 2
    done = runner.invoke(app, [*args, "--retained", "1:21:25", "--retained", "0:10:14"])
    assert done.exit_code == 0, done.output
    report = json.loads(out.read_text())
    assert analysis.read_bytes() == before
    assert report["analysis_sha256"] == hashlib.sha256(before).hexdigest()
    assert report["runs"][0]["reviewed_end_t"] == 2.5
    assert report["runs"][0]["end_basis"] == "last_fitted_landing"
    assert report["counted_catches"] == 1 and report["drops_after_review"] == 0
    prior = out.read_bytes()
    for bad in ("0:14:10", "99:12:13", "0:0:1", "0:5:90", "invalid"):
        assert runner.invoke(app, [*args, "--retained", bad]).exit_code != 0
        assert out.read_bytes() == prior
    assert (
        runner.invoke(app, [*args, "--retained", "0:11:14", "--confirmed", "0:11:14"]).exit_code
        != 0
    )
    assert out.read_bytes() == prior
    alias = analysis.parent / "alias.json"
    alias.hardlink_to(analysis)
    assert (
        runner.invoke(
            app, ["review-drops", str(video), str(analysis), "--out", str(alias)]
        ).exit_code
        != 0
    )
    video.write_bytes(b"different source")
    assert runner.invoke(app, args).exit_code != 0
    assert out.read_bytes() == prior


def test_rejects_unbound_analysis_and_mismatched_frame_clock(inputs):
    video, analysis = inputs
    s = SessionResult.model_validate_json(analysis.read_bytes())
    s.meta["frames_decoded"] = 52
    analysis.write_text(s.model_dump_json())
    with pytest.raises(ValueError, match="clock"):
        drop_review.review_drops(video, analysis, [], [], "unspecified")
    del s.meta["detector_source_sha256"]
    analysis.write_text(s.model_dump_json())
    with pytest.raises(ValueError, match="bound"):
        drop_review.review_drops(video, analysis, [], [], "unspecified")


def test_source_only_loss_with_empty_analysis(inputs):
    video, analysis = inputs
    s = SessionResult.model_validate_json(analysis.read_bytes())
    s.arcs, s.drops, s.runs = [], [], []
    analysis.write_text(s.model_dump_json())
    original = analysis.read_bytes()
    report = drop_review.review_drops(video, analysis, [], [], "model_assisted",
                                     ["10:14", "20:24"], True)
    assert report["automatic_drops"] == 0
    assert report["drops_after_review"] == report["confirmed_drops"] == 2
    assert report["confirmed_automatic_drops"] == report["unreviewed_drops"] == 0
    assert report["counted_catches"] == 0 and report["runs"] == report["drops"] == []
    loss = report["source_only_losses"][0]
    assert (loss["first_source_pts"], loss["last_source_pts"]) == (5, 5.4)
    assert loss["first_t"] == 1 and loss["last_t"] == pytest.approx(1.4)
    assert loss["t"] is loss["arc_id"] is loss["run_index"] is None
    assert loss["evidence_basis"] == "source_only"
    assert loss["review_method"] == "model_assisted"
    assert loss["no_matching_existing_drop_asserted"] is True
    assert analysis.read_bytes() == original


def test_observed_loss_keeps_automatic_events_runs_and_catches(inputs):
    baseline = drop_review.review_drops(*inputs, [], [], "human")
    result = drop_review.review_drops(*inputs, [], [], "human", ["27:29"], True)
    assert result["drops"] == baseline["drops"]
    assert result["runs"] == baseline["runs"]
    assert result["counted_catches"] == baseline["counted_catches"] == 1
    assert result["automatic_drops"] == result["unreviewed_drops"] == 2
    assert result["drops_after_review"] == 3
    assert result["confirmed_drops"] == result["observed_losses"] == 1


@pytest.mark.parametrize("retained,confirmed", [([], []), (["0:10:14"], []),
                                               ([], ["0:10:14"])])
def test_existing_alarm_cannot_be_duplicated_or_dismissed_and_replaced(inputs, retained, confirmed):
    with pytest.raises(ValueError, match="overlaps existing drop 0"):
        drop_review.review_drops(*inputs, retained, confirmed, "human", ["12:13"], True)
    if retained or confirmed:
        # The review bracket also blocks a replacement outside the alarm's exact time.
        with pytest.raises(ValueError, match="overlaps existing drop 0"):
            drop_review.review_drops(*inputs, retained, confirmed, "human", ["9:10"], True)


@pytest.mark.parametrize("specs", [["bad"], ["1:2:3"], ["-1:3"], ["2:2"], ["4:3"],
                                    ["28:31"], ["27:29", "27:29"], ["25:28", "28:30"]])
def test_invalid_and_overlapping_observed_intervals(inputs, specs):
    with pytest.raises(ValueError):
        drop_review.review_drops(*inputs, [], [], "human", specs, True)


def test_observed_loss_requires_review_method_and_matching_assertion(inputs):
    with pytest.raises(ValueError, match="assert-no-matching-drop"):
        drop_review.review_drops(*inputs, [], [], "human", ["27:29"])
    with pytest.raises(ValueError, match="reviewer"):
        drop_review.review_drops(*inputs, [], [], "unspecified", ["27:29"], True)


def test_observed_cli_repeat_and_atomic_failure(inputs):
    video, analysis = inputs
    out = analysis.parent / "observed.json"
    args = ["review-drops", str(video), str(analysis), "--out", str(out),
            "--reviewer", "human", "--assert-no-matching-drop"]
    runner = CliRunner()
    result = runner.invoke(app, [*args, "--observed-loss", "1:3", "--observed-loss", "27:29"])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())["drops_after_review"] == 4
    assert "2 source-only" in result.output
    before = out.read_bytes()
    result = runner.invoke(app, [*args, "--retained", "0:10:14", "--observed-loss", "12:13"])
    assert result.exit_code != 0
    assert out.read_bytes() == before
