import json

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.eval.focal_track import reception_motion, score_focal_track
from tests.test_focal_track_eval import files


def test_reception_motion_uses_source_pixels_and_clears_velocity_across_gap(tmp_path):
    manifest, labels, tracks = files(tmp_path)
    review = json.loads(labels.read_text())
    review.update(schema_version=2, receiving_hand="screen_left")
    for i, frame in enumerate(review["frames"]):
        frame["palm"] = {"state": "visible", "center": {"x": 0.4 + 0.01 * i, "y": 0.6}}
    labels.write_text(json.dumps(review))
    result = CliRunner().invoke(
        app,
        ["reception-motion", str(manifest), str(labels), "--out", str(tmp_path / "measured.json")],
    )
    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / "measured.json").read_text())
    assert report["paired_frames"] == 4
    rows = report["frames"]
    assert rows[0]["offset_px"] is None
    assert rows[1]["offset_px"] == pytest.approx({"x": 18, "y": -10})
    assert rows[2]["relative_velocity_px_s"] == pytest.approx({"x": -40, "y": 0})
    assert rows[3]["distance_px"] is None
    assert rows[4]["relative_velocity_px_s"] is None
    assert score_focal_track(manifest, labels, tracks, radius_px=10)["counts"]["matched"] == 1

    review["frames"][2]["palm"] = {"state": "uncertain", "center": None}
    labels.write_text(json.dumps(review))
    assert reception_motion(manifest, labels)["paired_frames"] == 3


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_hand",
        "missing_palm",
        "hidden_with_center",
        "visible_no_center",
        "out_of_bounds",
        "legacy_palm",
    ],
)
def test_incomplete_or_mislabeled_palm_data_is_rejected(tmp_path, mutation):
    manifest, labels, _ = files(tmp_path)
    review = json.loads(labels.read_text())
    review.update(schema_version=2, receiving_hand="unknown")
    for frame in review["frames"]:
        frame["palm"] = {"state": None, "center": None}
    palm = review["frames"][0]["palm"]
    if mutation == "missing_hand":
        del review["receiving_hand"]
    elif mutation == "missing_palm":
        del review["frames"][0]["palm"]
    elif mutation == "hidden_with_center":
        palm.update(state="occluded", center={"x": 0.3, "y": 0.6})
    elif mutation == "visible_no_center":
        palm["state"] = "visible"
    elif mutation == "out_of_bounds":
        palm.update(state="visible", center={"x": 1, "y": 0.5})
    else:
        review["schema_version"] = 1
    labels.write_text(json.dumps(review))
    with pytest.raises(ValueError):
        reception_motion(manifest, labels)
