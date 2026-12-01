"""Uncounted observed fits use the existing source review without minting events."""
import json

from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.eval.fitted_receptions import review_fitted_receptions
from juggletrack.practice.catch_review import export_catch_review
from juggletrack.types import SessionResult
from tests.test_catch_differences import flight, session, write_run
from tests import test_catch_differences as helpers

inputs = helpers.inputs


def test_uncounted_fit_queues_observations_without_handline_or_run(inputs, tmp_path):
    video, times, points, directory, _ = inputs
    uncounted = SessionResult(arcs=[flight()], hand_line_y=.1)
    write_run(directory, video, times, uncounted, points)
    before = {p: p.read_bytes() for p in directory.iterdir()}
    report_path = tmp_path / "candidates.json"
    result = CliRunner().invoke(app, ["balls", "review-fitted-receptions", str(video),
                                      "--analysis", str(directory), "--out", str(report_path)])
    assert result.exit_code == 0, result.output
    report = json.loads(report_path.read_text())
    candidate, = report["candidates"]
    assert candidate["arc"] == flight().model_dump()
    assert candidate["event"]["t"] == flight().t_end
    assert candidate["event_reference"] == "observed_flight_end"
    assert candidate["physical_contact_verified"] is False
    assert report["primary"]["reported_catches"] == 0
    for phase in candidate["witnesses"]["detector"].values():
        assert phase["supported"] and len(phase["points"]) >= 3
        assert all(p["source_pts_s"] == times[p["frame_idx"]] for p in phase["points"])
    manifest = export_catch_review(video, report_path, directory / "analysis.json", tmp_path / "page")
    assert manifest["primary_count"] == 0
    assert manifest["candidates"][0]["event_reference"] == "observed_flight_end"
    assert all(path.read_bytes() == payload for path, payload in before.items())


def test_counted_fit_and_missing_descent_are_not_queued(inputs):
    video, times, points, directory, _ = inputs
    write_run(directory, video, times, session(flight()), points)
    assert review_fitted_receptions(video, directory)["candidates"] == []
    write_run(directory, video, times, SessionResult(arcs=[flight()]), points[:7])
    report = review_fitted_receptions(video, directory)
    assert report["candidates"] == []
    assert report["rejected"] == {"insufficient_observed_rise_or_fall": 1}


def test_source_binding_is_required(inputs):
    import pytest

    video, times, points, directory, _ = inputs
    write_run(directory, video, times, SessionResult(arcs=[flight()]), points)
    path = directory / "analysis.json"
    data = json.loads(path.read_text())
    data["meta"]["detector_source_sha256"] = "0" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="bound to this video"):
        review_fitted_receptions(video, directory)


def test_duplicate_uncounted_fit_ids_cannot_offer_two_accepted_additions(inputs):
    video, times, points, directory, _ = inputs
    write_run(directory, video, times, SessionResult(arcs=[flight(), flight(99)]), points)
    report = review_fitted_receptions(video, directory)
    assert report["candidate_count"] == 0
    assert report["rejected"] == {"ambiguous_uncounted_pair": 2}


def test_time_interleaved_same_direction_fits_abstain_even_with_different_coefficients(inputs):
    video, times, points, directory, _ = inputs
    # A partially shifted fit can represent the same physical incoming ball.
    other = flight(99, .1)
    observations = points + [p.model_copy(update={"frame_idx": p.frame_idx + 1, "t": p.t + .1})
                             for p in points]
    write_run(directory, video, times, SessionResult(arcs=[flight(), other]), observations)
    report = review_fitted_receptions(video, directory)
    assert report["candidate_count"] == 0
    assert report["rejected"] == {"ambiguous_uncounted_pair": 2}


