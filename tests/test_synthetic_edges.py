"""Exact identity scores retain loss, abstention, source binding and requested scope."""

import hashlib
import json

import cv2
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.edge_pair import generate_edge_pair
from juggletrack.eval.synthetic_edges import score_edge_inspection
from juggletrack.pipeline.source_binding import sha256_file


def write(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def inputs(tmp_path):
    pair = tmp_path / "pair"
    generate_edge_pair(pair)
    scene = pair / "reentry"
    track = tmp_path / "inspection.json"
    result = CliRunner().invoke(
        app,
        [
            "inspect-seed-track",
            str(scene / "scene.avi"),
            "--seed-region",
            str(scene / "seed.json"),
            "--out",
            str(track),
            "--max-frames",
            "300",
        ],
    )
    assert result.exit_code == 0, result.output
    return scene, track


def full_track(scene, path):
    """Artificial source-bound observations for testing scorer categories, not efficacy."""
    data = json.loads(path.read_bytes())
    truth = json.loads((scene / "truth.json").read_bytes())
    cap = cv2.VideoCapture(str(scene / "scene.avi"))
    rows = []
    for t in truth["frames"]:
        ok, image = cap.read()
        assert ok
        center = t["visible_centroid_px"] or [8, 102]
        rows.append(
            dict(
                frame_idx=t["frame_idx"],
                t=t["source_pts_s"],
                status="observed" if t["frame_idx"] else "seed",
                center_px=center,
                frame_rgb_sha256=hashlib.sha256(
                    cv2.cvtColor(image, cv2.COLOR_BGR2RGB).tobytes()
                ).hexdigest(),
            )
        )
    cap.release()
    rows[0]["center_px"] = data["frames"][0]["center_px"]
    data["frames"], data["max_frames"] = rows, 30
    write(path, data)
    return data


def test_actual_normal_entry_reports_visible_loss_and_reentry(inputs):
    scene, track = inputs
    score = score_edge_inspection(scene, track)
    assert score["totals"]["frames"] == 29
    assert score["totals"]["target"] == 3
    assert score["totals"]["terminal_abstention"] == 1
    assert score["totals"]["after_stop_no_row"] == 25
    assert score["frames"][4]["terminal_abstention"]
    assert score["frames"][4]["visibility"] == "clipped"
    assert score["frames"][5]["observation"] == "no_observation"
    assert score["frames"][6]["visibility"] == "out_of_view"
    assert score["frames"][24]["visibility"] == "occluded"
    assert score["first_visible_reentry_frame"] == 11
    assert score["first_visible_reentry"]["observation"] == "no_observation"
    assert score["excluded"] == {"seed": 1}


def test_mask_ids_classify_actual_centers_and_keep_occlusion_separate(inputs):
    scene, track = inputs
    data = full_track(scene, track)
    data["frames"][2]["center_px"] = [8, 102]  # competitor, not the hidden/projected focal
    data["frames"][3]["center_px"] = [150, 150]
    write(track, data)
    score = score_edge_inspection(scene, track)
    assert [r["observation"] for r in score["frames"][1:4]] == [
        "target",
        "distractor",
        "background",
    ]
    assert score["frames"][6]["observation"] == "distractor"
    assert score["frames"][6]["visibility"] == "out_of_view"
    assert score["frames"][24]["observation"] == "distractor"
    assert score["frames"][24]["visibility"] == "occluded"
    assert score["totals"]["frames"] == 29
    assert not score["totals"]["terminal_abstention"]


def test_declared_horizon_excludes_unrequested_successors(inputs):
    scene, track = inputs
    data = full_track(scene, track)
    data["max_frames"], data["frames"] = 3, data["frames"][:3]
    write(track, data)
    score = score_edge_inspection(scene, track)
    assert score["totals"]["frames"] == 2
    assert score["excluded"] == {"seed": 1, "outside_requested_horizon": 27}
    assert score["first_visible_reentry"]["excluded"] == "outside_requested_horizon"
    assert score["totals"]["after_stop_no_row"] == 0


@pytest.mark.parametrize(
    "fault",
    [
        "other_outcome",
        "video",
        "mask",
        "moved_mask",
        "truth",
        "seed_pose",
        "seed_digest",
        "source",
        "clock",
        "dimensions",
        "rgb",
        "time",
        "nonconsecutive",
        "truncated",
        "past_stop",
        "unknown_status",
        "outside_horizon",
        "nan",
        "missing_center",
        "duplicate",
        "clock_gap",
    ],
)
def test_misbound_malformed_or_truncated_inputs_refused(inputs, fault):
    scene, track = inputs
    data = json.loads(track.read_bytes())
    if fault == "other_outcome":
        scene = scene.parent / "reversal"  # same seed, different outcome/video
    elif fault == "video":
        with (scene / "scene.avi").open("ab") as f:
            f.write(b"changed")
    elif fault == "mask":
        path = scene / "masks/frame_00000001.png"
        mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        mask[0, 0] = 1
        cv2.imwrite(str(path), mask)
    elif fault in {"moved_mask", "truth"}:
        path = scene / "truth.json"
        truth = json.loads(path.read_bytes())
        if fault == "moved_mask":
            truth["frames"][1]["mask"] = "../reversal/masks/frame_00000001.png"
        else:
            truth["frames"][1]["visible_px"] += 1
        write(path, truth)
        pair_path = scene.parent / "pair.json"
        pair = json.loads(pair_path.read_bytes())
        pair["scenes"]["reentry"]["truth_sha256"] = sha256_file(path)
        write(pair_path, pair)
    elif fault == "seed_pose":
        data["seed"]["x"] += 0.01
    elif fault == "seed_digest":
        data["seed_region_sha256"] = "0" * 64
    elif fault == "source":
        data["source_sha256"] = "0" * 64
    elif fault == "clock":
        data["timestamp_mode"] = "frame_idx_over_fps"
    elif fault == "dimensions":
        data["width"] += 1
    elif fault == "rgb":
        data["frames"][1]["frame_rgb_sha256"] = "0" * 64
    elif fault == "time":
        data["frames"][1]["t"] += 0.01
    elif fault == "nonconsecutive":
        data["frames"].pop(1)
    elif fault == "truncated":
        data["frames"].pop()
    elif fault == "past_stop":
        data["frames"][1].update(status="abstained_no_pixel_component", center_px=None)
    elif fault == "unknown_status":
        data["frames"][-1]["status"] = "stopped_something"
    elif fault == "outside_horizon":
        data["max_frames"] = 2
    elif fault == "nan":
        data["frames"][1]["center_px"][0] = float("nan")
    elif fault == "missing_center":
        data["frames"][1].pop("center_px")
    elif fault == "clock_gap":
        data["frames"][-1]["status"] = "abstained_clock_gap"
    elif fault == "duplicate":
        data["frames"][1]["frame_idx"] = 0
    write(track, data)
    with pytest.raises(ValueError):
        score_edge_inspection(scene, track)


def test_nearest_subpixel_center_at_border_is_in_image(inputs):
    scene, track = inputs
    data = full_track(scene, track)
    data["frames"][1]["center_px"] = [159.99, 159.99]
    write(track, data)
    score = score_edge_inspection(scene, track)
    assert score["frames"][1]["observation"] == "background"
    data["frames"][1]["center_px"] = [-0.01, 80]
    write(track, data)
    with pytest.raises(ValueError):
        score_edge_inspection(scene, track)


def test_projected_hidden_centers_never_classify_observations(inputs):
    scene, track = inputs
    path = scene / "truth.json"
    truth = json.loads(path.read_bytes())
    truth["frames"][1]["projected_center_px"] = [150, 150]
    write(path, truth)
    pair_path = scene.parent / "pair.json"
    pair = json.loads(pair_path.read_bytes())
    pair["scenes"]["reentry"]["truth_sha256"] = sha256_file(path)
    write(pair_path, pair)
    assert score_edge_inspection(scene, track)["frames"][1]["observation"] == "target"


@pytest.fixture
def disappearance_inputs(tmp_path):
    pair = tmp_path / "pair"
    generate_edge_pair(pair, scenario="disappearance", seed=71)
    scene = pair / "replacement"
    track = tmp_path / "inspection.json"
    result = CliRunner().invoke(app, [
        "inspect-seed-track", str(scene / "scene.avi"),
        "--seed-region", str(scene / "seed.json"), "--out", str(track),
        "--max-frames", "8",
    ])
    assert result.exit_code == 0, result.output
    return scene, track


def test_actual_disappearance_stops_without_reentry(disappearance_inputs):
    scene, track = disappearance_inputs
    score = score_edge_inspection(scene, track)
    assert score["scenario"] == "disappearance"
    assert score["totals"]["target"] == 3
    assert score["totals"]["distractor"] == 0
    assert score["by_visibility"]["removed"]["frames"] == 4
    assert score["by_visibility"]["removed"]["no_observation"] == 4
    assert score["by_visibility"]["removed"]["terminal_abstention"] == 1
    assert score["by_visibility"]["removed"]["after_stop_no_row"] == 3
    assert score["first_visible_reentry_frame"] is None
    assert score["by_phase"]["removed"] == score["by_visibility"]["removed"]


def test_artificial_removed_observation_is_identity_error(disappearance_inputs):
    scene, track = disappearance_inputs
    data = full_track(scene, track)
    data["max_frames"] = 8
    # Artificial observations exercise scoring; they are not tracker outcomes.
    for row in data["frames"][4:]:
        row["center_px"] = [4, 80]
    data["frames"][2]["center_px"] = [150, 150]
    write(track, data)
    score = score_edge_inspection(scene, track)
    assert score["by_visibility"]["removed"]["distractor"] == 4
    assert score["by_visibility"]["removed"]["visible_target_missed"] == 0
    assert score["by_visibility"]["visible"]["background"] == 1
    assert score["by_visibility"]["visible"]["visible_target_missed"] == 1
    assert score["first_visible_reentry_frame"] is None


@pytest.mark.parametrize("fault", ["scenario", "outcome", "removed_center", "removed_visibility"])
def test_disappearance_scenario_and_removal_contract(disappearance_inputs, fault):
    scene, track = disappearance_inputs
    truth_path, pair_path = scene / "truth.json", scene.parent / "pair.json"
    truth = json.loads(truth_path.read_bytes())
    pair = json.loads(pair_path.read_bytes())
    if fault == "scenario":
        pair["scenario"] = truth["scenario"] = "reversal"
    elif fault == "outcome":
        truth["outcome"] = "reentry"
    elif fault == "removed_center":
        truth["frames"][4]["projected_center_px"] = [4, 80]
    else:
        truth["frames"][4]["visibility"] = "out_of_view"
    write(truth_path, truth)
    pair["scenes"]["replacement"]["truth_sha256"] = sha256_file(truth_path)
    write(pair_path, pair)
    with pytest.raises(ValueError):
        score_edge_inspection(scene, track)


def test_legacy_pair_without_scenario_remains_scoreable(inputs):
    scene, track = inputs
    truth_path, pair_path = scene / "truth.json", scene.parent / "pair.json"
    truth = json.loads(truth_path.read_bytes())
    pair = json.loads(pair_path.read_bytes())
    truth.pop("scenario")
    pair.pop("scenario")
    write(truth_path, truth)
    pair["scenes"]["reentry"]["truth_sha256"] = sha256_file(truth_path)
    write(pair_path, pair)
    assert score_edge_inspection(scene, track)["scenario"] == "reversal"
