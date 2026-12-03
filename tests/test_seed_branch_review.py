import hashlib
import json

import cv2
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data import review
from juggletrack.data.seed_motion import export_seed_branch_review
from juggletrack.detect.seed_track import inspect_seed_track
from tests.test_seed_motion_review import scene


def test_original_conditioned_paths_and_native_clock(tmp_path, monkeypatch):
    video, _, seed = scene(tmp_path, monkeypatch, points=[[], [100], [110, 140], [168]])
    out = tmp_path / "comparison"
    cmd = ["review-seed-branches", str(video), str(seed), "--out", str(out)]
    assert CliRunner().invoke(app, cmd).exit_code == 0
    payload = (out / "review.json").read_bytes()
    report = json.loads(payload)
    ordinary = inspect_seed_track(video, region=seed, max_frames=3)["frames"]
    assert report["tracker_status"] == ordinary[1]["status"] == "observed"
    assert report["seed_region_sha256"] == hashlib.sha256(seed.read_bytes()).hexdigest()
    assert report["lookahead_s"] == pytest.approx(.04)
    assert [f["source_pts_s"] for f in report["frames"]] == [4.29, 4.34, 4.38]
    first, second = report["branches"]
    assert [first["ordinary_rank"], second["ordinary_rank"]] == [1, 2]
    assert first["ordinary_selected"] and not second["ordinary_selected"]
    assert first["first"]["center_px"] == ordinary[1]["center_px"] == [110., 100.]
    assert first["next_status"] == ordinary[2]["status"] == "abstained_no_pixel_component"
    assert first["next_candidates"] == []
    assert second["first"]["center_px"] == [140., 100.]
    assert second["next_status"] == "observed"
    match, = second["next_candidates"]
    assert match["center_px"] == [168., 100.]
    # The original motion is 40px/.05s, giving 32px of displacement on the next frame.
    assert match["prediction_distance_px"] == pytest.approx(4.)
    for item in report["frames"]:
        image = cv2.imread(str(out / item["image"]))
        assert item["frame_rgb_sha256"] == hashlib.sha256(image[:, :, ::-1].tobytes()).hexdigest()
    assert hashlib.sha256(payload).hexdigest() in (out / "index.html").read_text()
    assert CliRunner().invoke(app, cmd).exit_code != 0
    assert (out / "review.json").read_bytes() == payload


def test_first_ambiguity_and_competing_successors_are_preserved(tmp_path, monkeypatch):
    video, _, seed = scene(tmp_path, monkeypatch, points=[[], [100], [80, 120], [64, 136]])
    data = export_seed_branch_review(video, seed, tmp_path / "gallery")
    assert data["tracker_status"] == "abstained_ambiguous_components"
    assert all(not row["ordinary_selected"] for row in data["branches"])
    assert sorted(row["next_candidates"][0]["center_px"] for row in data["branches"]) == [
        [64., 100.], [136., 100.]]
    assert all(row["next_status"] == "observed" for row in data["branches"])


def test_second_step_can_be_ambiguous(tmp_path, monkeypatch):
    video, _, seed = scene(tmp_path, monkeypatch, points=[[], [100], [100], [86, 114]])
    region = json.loads(seed.read_text())
    seed.write_text(json.dumps(dict(region, box_px=[83, 83, 117, 117])))
    data = export_seed_branch_review(video, seed, tmp_path / "gallery")
    branch, = data["branches"]
    assert branch["next_status"] == "abstained_ambiguous_components"
    assert len(branch["next_candidates"]) == 2


@pytest.mark.parametrize("pts,expected_first,expected_next", [
    ([4.25, 4.29, 4.6, 4.64], "abstained_clock_gap", []),
    ([4.25, 4.29, 4.34, 4.6], "observed", ["abstained_clock_gap"]),
])
def test_source_clock_gaps(tmp_path, monkeypatch, pts, expected_first, expected_next):
    video, _, seed = scene(tmp_path, monkeypatch, points=[[], [100], [100], [100]])
    monkeypatch.setattr(review, "_source_frame_pts", lambda _: pts)
    data = export_seed_branch_review(video, seed, tmp_path / "gallery")
    assert data["tracker_status"] == expected_first
    assert [branch["next_status"] for branch in data["branches"]] == expected_next
    assert all(branch["next_candidates"] == [] for branch in data["branches"])


def test_empty_first_step_and_missing_lookahead(tmp_path, monkeypatch):
    video, _, seed = scene(tmp_path, monkeypatch, points=[[], [100], [], [100]])
    data = export_seed_branch_review(video, seed, tmp_path / "empty")
    assert data["tracker_status"] == "abstained_no_pixel_component" and data["branches"] == []
    region = json.loads(seed.read_text())
    seed.write_text(json.dumps(dict(region, frame_idx=2, source_pts_s=4.34)))
    out = tmp_path / "short"
    with pytest.raises(ValueError, match="frame range"):
        export_seed_branch_review(video, seed, out)
    assert not out.exists()
    seed.write_text(json.dumps(dict(region, source_sha256="a" * 64)))
    with pytest.raises(ValueError, match="different source"):
        export_seed_branch_review(video, seed, out)
    assert not out.exists()
