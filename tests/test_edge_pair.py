import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.edge_pair import generate_edge_pair
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.video.reader import VideoReader


@pytest.mark.parametrize("edge", ["left", "right", "top", "bottom"])
def test_shared_pixels_and_identity_through_edge_and_occlusion(tmp_path, edge):
    out = tmp_path / "pair"
    pair = generate_edge_pair(out, edge=edge, seed=8)
    shared = pair["shared_prefix_frames"]
    clips = {}
    for outcome in ("reversal", "reentry"):
        scene = out / outcome
        info = pair["scenes"][outcome]
        assert sha256_file(out / info["truth"]) == info["truth_sha256"]
        truth = json.loads((out / info["truth"]).read_text())
        with VideoReader(scene / "scene.avi") as reader:
            clips[outcome] = [image for _, _, image in reader.frames()]
        rows = truth["frames"]
        assert len(rows) == len(clips[outcome]) == 30
        states = [r["visibility"] for r in rows]
        assert states[:shared] == ["visible"] * 4 + ["clipped"] * 2
        assert states[-1] == "visible"
        assert "occluded" in states and "partly_occluded" in states
        if outcome == "reentry":
            assert states[shared:shared+5] == ["out_of_view"] * 5
            assert states[shared+5] == "clipped"
        else:
            assert "out_of_view" not in states

        for row in rows:
            path = scene / row["mask"]
            ids = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            assert ids.dtype == np.uint16 and sha256_file(path) == row["mask_sha256"]
            assert np.any(ids == 2)  # A second prop survives both kinds of disappearance.
            ys, xs = np.where(ids == 1)
            assert row["visible_px"] == len(xs)
            if len(xs):
                assert row["visible_centroid_px"] == pytest.approx([xs.mean(), ys.mean()])
            else:
                assert row["visible_centroid_px"] is None
                inside = all(0 <= v < ids.shape[0] for v in row["projected_center_px"])
                assert (row["visibility"] == "occluded") == inside
        part = cv2.imread(str(scene / rows[shared-1]["mask"]), cv2.IMREAD_UNCHANGED)
        borders = {"left": part[:, 0], "right": part[:, -1], "top": part[0], "bottom": part[-1]}
        assert np.any(borders[edge] == 1)

    assert all(np.array_equal(a, b) for a, b in zip(
        clips["reentry"][:shared], clips["reversal"][:shared], strict=True))
    assert not np.array_equal(clips["reentry"][shared], clips["reversal"][shared])


def test_command_emits_seed_for_normal_inspector_and_protects_outputs(tmp_path):
    out = tmp_path / "edge"
    cli = CliRunner()
    args = ["synthetic-edge-pair", "--out", str(out), "--seed", "7"]
    assert cli.invoke(app, [*args, "--edge", "diagonal"]).exit_code != 0
    assert not out.exists()
    assert cli.invoke(app, args).exit_code == 0
    scene = out / "reentry"
    report = tmp_path / "track.json"
    result = cli.invoke(app, ["inspect-seed-track", str(scene / "scene.avi"),
                             "--seed-region", str(scene / "seed.json"), "--out", str(report)])
    assert result.exit_code == 0, result.output
    track = json.loads(report.read_text())
    assert track["frames"][0]["status"] == "seed"
    assert track["source_sha256"] == sha256_file(scene / "scene.avi")
    assert cli.invoke(app, args).exit_code != 0
    assert json.loads((out / "pair.json").read_text())["seed"] == 7


@pytest.mark.parametrize("edge", ["left", "right", "top", "bottom"])
def test_disappearance_keeps_shared_prefix_then_true_removal(tmp_path, edge):
    out = tmp_path / "pair"
    pair = generate_edge_pair(out, scenario="disappearance", edge=edge, seed=71)
    assert pair["scenario"] == "disappearance" and pair["shared_prefix_frames"] == 4
    clips = {}
    for outcome in ("removed", "replacement"):
        scene = out / outcome
        truth = json.loads((scene / "truth.json").read_text())
        assert truth["scenario"] == "disappearance"
        with VideoReader(scene / "scene.avi") as reader:
            clips[outcome] = [image for _, _, image in reader.frames()]
        assert len(clips[outcome]) == 8
        for idx, row in enumerate(truth["frames"]):
            mask = cv2.imread(str(scene / row["mask"]), cv2.IMREAD_UNCHANGED)
            assert mask.dtype == np.uint16
            assert row["source_pts_s"] == idx / 25
            assert row["visibility"] == ("visible" if idx < 4 else "removed")
            assert row["visible_px"] == (317 if idx < 4 else 0)
            if idx < 4:
                assert set(np.unique(mask)) == {0, 1}
            else:
                assert row["projected_center_px"] is None
                assert row["visible_centroid_px"] is None
                assert set(np.unique(mask)) == ({0, 2} if outcome == "replacement" else {0})
                if outcome == "replacement":
                    border = {"left": mask[:, 0], "right": mask[:, -1],
                              "top": mask[0], "bottom": mask[-1]}[edge]
                    assert np.any(border == 2)
    for idx in range(8):
        assert np.array_equal(clips["removed"][idx], clips["replacement"][idx]) == (idx < 4)


def test_unknown_scenario_is_rejected_before_export(tmp_path):
    out = tmp_path / "pair"
    with pytest.raises(ValueError, match="scenario"):
        generate_edge_pair(out, scenario="unknown")
    assert not out.exists()


def test_failed_render_does_not_publish_partial_pair(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("injected render failure")

    monkeypatch.setattr("juggletrack.data.edge_pair.verify_pixel_frames", fail)
    out = tmp_path / "pair"
    with pytest.raises(OSError, match="injected"):
        generate_edge_pair(out, scenario="disappearance", seed=71)
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []
