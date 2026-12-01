import copy
import json
import subprocess
import sys

import pytest

from juggletrack.data.synthetic import SceneConfig, generate_scene
from juggletrack.eval.synthetic_occlusion import score_synthetic_occlusion


@pytest.fixture
def probe(tmp_path):
    center = .5
    for kind in ("clean", "occluded"):
        manifest = generate_scene(tmp_path / kind, mode="cascade", seed=18, config=SceneConfig(
            width=160, height=120, frames=150, fps=30, radius=3, video=True,
            occluder=(center-.04, .30, center+.04, .78) if kind == "occluded" else None))
        center = manifest["physics"]["center_x"]
    coco = json.loads((tmp_path / "occluded/annotations.json").read_text())
    points = []
    for a in coco["annotations"]:
        i = a["image_id"] - 1
        x, y, w, h = a["bbox"]
        points.append(dict(frame_idx=i, t=i/30, track_id=a["instance_id"],
                           x=(x+w/2)/160, y=(y+h/2)/120))
    tracks = dict(schema_version=1, purpose="review_identities_not_catch_events", points=points,
                  meta=dict(source_video=dict(source_sha256=manifest["video_sha256"], width=160,
                      height=120, clock="session_seconds_zero_at_first_source_pts")))
    path = tmp_path / "tracks.json"
    path.write_text(json.dumps(tracks))
    return tmp_path / "clean", tmp_path / "occluded", path


def test_rendered_intervals_positive_switch_missing_and_competitor_exclusion(probe):
    report = score_synthetic_occlusion(*probe)
    assert report["counts"]["same_ball"] > 0
    assert report["counts"]["excluded"] > 0
    assert report["gap_origin"].startswith("rendered_rectangle")
    row = next(r for r in report["intervals"] if r["status"] == "same_ball")
    assert row["hidden_frames"]
    assert row["pre"]["t"] < row["post"]["t"]
    original = json.loads(probe[2].read_text())
    target = row["ball_id"]
    frame = row["post"]["frame_idx"]
    clean = json.loads((probe[0] / "annotations.json").read_text())
    competitor = next(a for a in clean["annotations"]
                      if a["image_id"] == frame+1 and a["instance_id"] != target)
    switched = copy.deepcopy(original)
    for p in switched["points"]:
        if p["frame_idx"] == frame and p["track_id"] == target:
            p["x"], p["y"] = competitor["projected_center"][0]/160, competitor["projected_center"][1]/120
    # Remove the other identity: a fixed ID now lands on another physical prop.
    probe[2].write_text(json.dumps(switched))
    changed = score_synthetic_occlusion(*probe)
    selected = next(r for r in changed["intervals"]
                    if r["ball_id"] == target and r.get("post") == row["post"])
    assert selected["status"] == "identity_switch"
    missing = copy.deepcopy(original)
    for p in missing["points"]:
        if p["frame_idx"] == frame and p["track_id"] == target:
            p["track_id"] = 999  # Perfect localization under a newly acquired ID is a failure.
    probe[2].write_text(json.dumps(missing))
    changed = score_synthetic_occlusion(*probe)
    selected = next(r for r in changed["intervals"]
                    if r["ball_id"] == target and r.get("post") == row["post"])
    assert selected["status"] == "missing_fixed_id"
    assert selected["post_target_track_ids"] == [999]
    assert all(r["status"] == "excluded" for r in
               score_synthetic_occlusion(*probe, radius_px=1000)["intervals"])


@pytest.mark.parametrize("fault", ["source", "pts", "duplicate", "pair", "mask", "raster_pair"])
def test_refuses_unbound_or_unpaired_or_wrong_clock(probe, fault):
    tracks = json.loads(probe[2].read_text())
    if fault == "source":
        tracks["meta"]["source_video"]["source_sha256"] = "a"*64
    elif fault == "pts":
        tracks["points"][-1]["t"] += .1
    elif fault == "duplicate":
        tracks["points"].append(tracks["points"][0])
    elif fault == "pair":
        path = probe[0] / "manifest.json"
        data = json.loads(path.read_text())
        data["seed"] += 1
        path.write_text(json.dumps(data))
    elif fault == "raster_pair":
        import cv2
        import numpy as np
        for path in sorted((probe[1] / "masks").glob("*.png")):
            mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if np.any(mask):
                break
        y, x = np.argwhere(mask > 0)[0]
        mask[0, 0], mask[y, x] = mask[y, x], 0  # Same ID areas, wrong raster positions.
        cv2.imwrite(str(path), mask)
    else:
        import cv2
        path = probe[1] / "masks/frame_000000.png"
        mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        mask[0, 0] = 42
        cv2.imwrite(str(path), mask)
    probe[2].write_text(json.dumps(tracks))
    with pytest.raises(ValueError):
        score_synthetic_occlusion(*probe)


def test_public_module_entry_point_and_rejects_overwrite(probe, tmp_path):
    out = tmp_path / "score.json"
    args = [sys.executable, "-m", "juggletrack.eval.synthetic_occlusion", *map(str, probe),
            "--out", str(out)]
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    payload = out.read_bytes()
    assert json.loads(payload)["counts"]["same_ball"] > 0
    assert subprocess.run(args, capture_output=True).returncode != 0
    assert out.read_bytes() == payload


def test_deleting_proposals_cannot_manufacture_rendered_intervals(probe):
    before = score_synthetic_occlusion(*probe)
    tracks = json.loads(probe[2].read_text())
    tracks["points"] = []
    probe[2].write_text(json.dumps(tracks))
    after = score_synthetic_occlusion(*probe)
    assert [(r["ball_id"], r["withheld_frames"], r["hidden_frames"]) for r in before["intervals"]] == [
        (r["ball_id"], r["withheld_frames"], r["hidden_frames"]) for r in after["intervals"]]
    assert after["counts"]["unseeded"] == before["counts"]["same_ball"]
    with pytest.raises(ValueError, match="unoccluded clean scene"):
        score_synthetic_occlusion(probe[0], probe[0], probe[2])
