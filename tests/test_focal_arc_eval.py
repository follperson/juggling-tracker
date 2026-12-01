import json
import math
import os

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.eval.focal_arc import score_focal_arcs
from juggletrack.events.catches import landing_catches
from juggletrack.types import Arc, Run, SessionResult, TimedCatch
from tests.test_focal_track_eval import files


def inputs(tmp_path, *, counted=True):
    manifest, review, _ = files(tmp_path)
    arc = Arc(id=7, t_start=0., t_end=.2, ay=4., by=-.6, cy=.52,
              bx=0., cx=.5, n_points=8, rmse=.001)
    session = SessionResult(arcs=[arc], hand_line_y=.56,
                            runs=[Run(start_t=0., end_t=.2, catches=1, throws=1,
                                      arc_ids=[7])] if counted else [])
    if counted:
        e, = landing_catches(session)
        session.catches = [TimedCatch(arc_id=7, t=.14, x=.5, crossing_t=e.t,
                                      crossing_x=e.x, timing_source="ball_motion")]
    analysis = tmp_path / "analysis.json"
    analysis.write_text(session.model_dump_json())
    return manifest, review, analysis


def score(paths, **kwargs):
    return score_focal_arcs(*paths, min_frames=2, max_median_error_px=1., **kwargs)


def test_spatial_identity_and_both_clocks_use_inclusive_decoded_contact_frames(tmp_path):
    paths = inputs(tmp_path)
    result = score(paths, contact_frames=(12, 13))
    assert result["status"] == "single" and result["candidate_arc_ids"] == [7]
    assert result["airborne_frames"] == 2
    assert result["analysis_source_binding"] == "unbound"
    arc, = result["arcs"]
    assert arc["overlap_frames"] == 2 and arc["median_error_px"] < 1e-10
    assert arc["counted"] and arc["run_member"]
    assert arc["reported_catch"]["inside_inclusive_interval"]
    assert arc["reported_catch"]["signed_interval_error_s"] == 0
    assert arc["geometric_catch"]["signed_interval_error_s"] == pytest.approx(.05)
    result = score(paths, contact_frames=(14, 15))
    assert result["arcs"][0]["reported_catch"]["signed_interval_error_s"] == pytest.approx(-.06)


def test_overlapping_candidates_keep_uncounted_arc_and_ambiguity(tmp_path):
    paths = inputs(tmp_path)
    session = SessionResult.model_validate_json(paths[2].read_text())
    session.arcs.append(session.arcs[0].model_copy(update={"id": 8}))
    paths[2].write_text(session.model_dump_json())
    result = score(paths)
    assert result["status"] == "multiple" and result["candidate_arc_ids"] == [7, 8]
    assert result["arcs"][1]["counted"] is False
    assert result["arcs"][1]["reported_catch"] is None


def test_nearby_catch_timestamp_on_wrong_arc_does_not_match_identity(tmp_path):
    paths = inputs(tmp_path)
    session = SessionResult.model_validate_json(paths[2].read_text())
    session.arcs[0].cx = .9
    session.catches[0].x = .9
    session.catches[0].crossing_x = .9
    paths[2].write_text(session.model_dump_json())
    result = score(paths, contact_frames=(12, 13))
    assert result["status"] == "absent" and not result["candidate_arc_ids"]
    assert result["arcs"][0]["reported_catch"]["inside_inclusive_interval"]


def test_nonairborne_marks_do_not_match_and_no_extrapolation(tmp_path):
    paths = inputs(tmp_path, counted=False)
    review = json.loads(paths[1].read_text())
    review["frames"][1]["state"] = "uncertain"
    paths[1].write_text(json.dumps(review))
    assert score(paths)["status"] == "absent"
    assert score(paths)["arcs"][0]["overlap_frames"] == 1
    session = SessionResult.model_validate_json(paths[2].read_text())
    session.arcs[0].t_end = .04
    paths[2].write_text(session.model_dump_json())
    assert score(paths)["arcs"][0]["overlap_frames"] == 0


@pytest.mark.parametrize("bounds", [(-1, 12), (13, 12), (9, 12), (12, 16)])
def test_contact_frame_bounds_rejected(tmp_path, bounds):
    with pytest.raises(ValueError, match="contact"):
        score(inputs(tmp_path), contact_frames=bounds)


@pytest.mark.parametrize("key,value", [("width", 100), ("height", 200),
                                        ("source_sha256", "b" * 64),
                                        ("detector_source_sha256", "b" * 64),
                                        ("source_pts_offset_s", 0), ("clock", "frame_fps")])
def test_metadata_mismatch_rejected(tmp_path, key, value):
    paths = inputs(tmp_path)
    session = SessionResult.model_validate_json(paths[2].read_text())
    session.meta[key] = value
    paths[2].write_text(session.model_dump_json())
    with pytest.raises(ValueError, match="analysis"):
        score(paths)


def test_matching_source_declaration_is_not_verified_derivation(tmp_path):
    paths = inputs(tmp_path)
    session = SessionResult.model_validate_json(paths[2].read_text())
    session.meta.update(width=200, height=100, detector_source_sha256="a" * 64)
    paths[2].write_text(session.model_dump_json())
    report = score(paths)
    assert report["analysis_source_binding"] == "metadata_source_match"
    assert "does not verify" in report["provenance_note"]


@pytest.mark.parametrize("error", [0, -1, math.nan, math.inf])
def test_thresholds_are_bounded(tmp_path, error):
    with pytest.raises(ValueError):
        score_focal_arcs(*inputs(tmp_path), max_median_error_px=error)


@pytest.mark.parametrize("alias", ["direct", "symlink", "hardlink"])
def test_cli_protects_inputs_and_preserves_prior_output_on_error(tmp_path, alias):
    paths = inputs(tmp_path)
    out = tmp_path / "out.json"
    original = paths[2].read_bytes()
    if alias == "direct":
        out = paths[2]
    elif alias == "symlink":
        out.symlink_to(paths[2])
    else:
        os.link(paths[2], out)
    args = ["focal-arc-eval", *map(str, paths), "--min-frames", "2",
            "--max-median-error-px", "1", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and paths[2].read_bytes() == original
    out = tmp_path / "previous.json"
    out.write_text("previous")
    result = CliRunner().invoke(app, args[:-1] + [str(out), "--contact-frames", "1", "2"])
    assert result.exit_code == 2 and out.read_text() == "previous"


def test_cli_reports_single_and_contact_frame_pair(tmp_path):
    paths = inputs(tmp_path)
    out = tmp_path / "out.json"
    result = CliRunner().invoke(app, ["focal-arc-eval", *map(str, paths), "--min-frames", "2",
        "--max-median-error-px", "1", "--contact-frames", "12", "13", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "single" in result.output and "unbound" in result.output
    assert json.loads(out.read_text())["contact_interval"]["frames"] == [12, 13]


def test_contact_clock_uses_checked_pts_and_ignores_saved_fps(tmp_path):
    paths = inputs(tmp_path)
    for path in paths[:2]:
        data = json.loads(path.read_text())
        frame = next(f for f in data["frames"] if f["frame_idx"] == 13)
        frame.update(t=.1234, source_pts_s=5.1234, offset_s=.1234 - data["target_t"])
        path.write_text(json.dumps(data))
    session = SessionResult.model_validate_json(paths[2].read_text())
    session.meta["fps"] = 999
    paths[2].write_text(session.model_dump_json())
    report = score(paths, contact_frames=(13, 13))
    assert report["contact_interval"]["t"] == [.1234, .1234]
    assert report["arcs"][0]["reported_catch"]["signed_interval_error_s"] == pytest.approx(.0166)


@pytest.mark.parametrize("kind", ["negative_frame", "out_of_bounds_center", "inconsistent_clock"])
def test_bad_review_or_gallery_rejected_before_report(tmp_path, kind):
    paths = inputs(tmp_path)
    review = json.loads(paths[1].read_text())
    if kind == "negative_frame":
        review["frames"][0]["frame_idx"] = -1
    elif kind == "out_of_bounds_center":
        review["frames"][1]["center"]["x"] = 1.1
    else:
        review["frames"][1]["source_pts_s"] += .02
    paths[1].write_text(json.dumps(review))
    with pytest.raises(ValueError):
        score(paths)


def test_only_negative_contact_states_cannot_supply_airborne_evidence(tmp_path):
    paths = inputs(tmp_path)
    review = json.loads(paths[1].read_text())
    for frame in review["frames"]:
        frame.update(state="uncertain", center=dict(x=.5, y=.5))
    paths[1].write_text(json.dumps(review))
    report = score(paths)
    assert report["airborne_frames"] == 0 and report["status"] == "absent"
    assert report["arcs"][0]["median_error_px"] is None


@pytest.mark.parametrize("kind", ["duplicate_id", "nonfinite", "reversed_span", "bad_count"])
def test_invalid_analysis_rejected(tmp_path, kind):
    paths = inputs(tmp_path)
    session = SessionResult.model_validate_json(paths[2].read_text())
    if kind == "duplicate_id":
        session.arcs.append(session.arcs[0])
    elif kind == "nonfinite":
        session.arcs[0].ay = math.inf
    elif kind == "reversed_span":
        session.arcs[0].t_end = -1
    else:
        session.runs[0].catches = 2
    paths[2].write_text(session.model_dump_json())
    with pytest.raises(ValueError):
        score(paths)
