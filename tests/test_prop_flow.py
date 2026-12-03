import hashlib
import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.eval.prop_flow import _propagate, score_prop_flow


def rectangle(label, x, y, width, height):
    return dict(
        label=label,
        points=[[x, y], [x + width - 1, y], [x + width - 1, y + height - 1], [x, y + height - 1]],
    )


@pytest.fixture
def pair(tmp_path):
    rng = np.random.default_rng(3405)
    target = rng.integers(20, 230, (28, 28), dtype=np.uint8)
    wrist = rng.integers(20, 230, (28, 28), dtype=np.uint8)
    common = dict(schema_version=1, source_sha256="a" * 64, width=160, height=96)
    rows, reviews = [], []
    for i, (x, y, u, v, pts) in enumerate([(20, 40, 95, 40, 7.0), (29, 47, 93, 41, 7.041)]):
        pixels = np.full((96, 160), 60, dtype=np.uint8)
        pixels[y : y + 28, x : x + 28] = target
        pixels[v : v + 28, u : u + 28] = wrist
        filename = f"frame_{i:08d}.png"
        path = tmp_path / filename
        assert cv2.imwrite(str(path), cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(
            dict(
                frame_idx=i,
                image=filename,
                t=pts - 7,
                source_pts_s=pts,
                offset_s=pts - 7,
                image_sha256=digest,
            )
        )
        review = dict(
            **common,
            frame_idx=i,
            kind="prop_pixel_review",
            focal_id="dark ball",
            source_pts_s=pts,
            frame_png_sha256=digest,
            review_method="synthetic",
            visibility="visible",
            polygons=[
                rectangle("target", x + 2, y + 2, 24, 24),
                rectangle("hand", u + 2, v + 2, 24, 24),
            ],
        )
        reviews.append(tmp_path / f"review{i}.json")
        reviews[-1].write_text(json.dumps(review))
    gallery = tmp_path / "manifest.json"
    gallery.write_text(
        json.dumps(
            dict(
                **common,
                frames=rows,
                clock="session_seconds_zero_at_first_source_pts",
                timestamp_mode="ffprobe_frame_pts_no_fallback",
                target_t=0,
                source_pts_offset_s=7,
            )
        )
    )
    return gallery, *reviews


def test_known_target_and_wrist_motions_and_stationary_baseline(pair, tmp_path):
    output = tmp_path / "score.json"
    args = ["prop-flow-eval", *map(str, pair), "--out", str(output)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    report = json.loads(output.read_text())
    assert report["elapsed_s"] == pytest.approx(0.041)
    assert [f["source_pts_s"] for f in report["frames"]] == [7, 7.041]
    target = report["classes"]["target"]
    assert target["same_label_endpoints"] >= 8
    assert target["same_label_endpoints"] > target["stationary_destinations"].get("target", 0)
    assert report["target_minus_hand"]["dx_px"] == pytest.approx(11, abs=0.3)
    assert report["target_minus_hand"]["dy_px"] == pytest.approx(6, abs=0.3)
    for name, score in report["classes"].items():
        assert (
            score["sampled"]
            == len(score["features"])
            == sum(score["stationary_destinations"].values())
        )
        assert score["accepted"] == sum(score["flow_destinations"].values())
        assert score["sampled"] == score["accepted"] + sum(score["rejections"].values())
        first = score["features"][0]
        assert len(first["start_px"]) == 2 and first["stationary_label"] is not None
        assert score["false_on_absent_frame"] is None
    guarded = output.read_bytes()
    assert CliRunner().invoke(app, args).exit_code != 0 and output.read_bytes() == guarded


@pytest.mark.parametrize("visibility", ["absent", "uncertain"])
def test_target_disappearance_and_unmarked_pixels(pair, visibility):
    gallery, start, end = pair
    data = json.loads(end.read_text())
    data.update(
        visibility=visibility, polygons=[p for p in data["polygons"] if p["label"] == "hand"]
    )
    end.write_text(json.dumps(data))
    r = score_prop_flow(gallery, start, end)
    target = r["classes"]["target"]
    assert target["accepted"] > 0 and target["flow_destinations"] == {
        "unmarked": target["accepted"]
    }
    assert target["false_on_absent_frame"] == (
        dict(flow=target["accepted"], stationary=target["sampled"])
        if visibility == "absent"
        else None
    )
    assert target["same_label_median_delta_px"] is None and r["target_minus_hand"] is None


def test_fully_unmarked_source_has_no_features(pair):
    gallery, start, end = pair
    data = json.loads(start.read_text())
    start.write_text(json.dumps(dict(data, polygons=[], visibility="uncertain")))
    r = score_prop_flow(gallery, start, end)
    assert r["target_minus_hand"] is None
    assert all(
        s["sampled"] == 0 and s["accepted"] == 0 and not s["features"]
        for s in r["classes"].values()
    )


def test_outcomes_include_cross_class_landings_and_preserve_tracks(pair):
    gallery, start, end = pair
    before = score_prop_flow(gallery, start, end)
    data = json.loads(end.read_text())
    data["polygons"][0]["label"] = "other_prop"
    data.update(visibility="uncertain")
    end.write_text(json.dumps(data))
    after = score_prop_flow(gallery, start, end)
    a, b = [r["classes"]["target"] for r in (before, after)]
    assert [f["end_px"] for f in a["features"]] == [f["end_px"] for f in b["features"]]
    assert b["flow_destinations"]["other_prop"] == a["same_label_endpoints"]
    assert b["same_label_median_delta_px"] is None and after["target_minus_hand"] is None


def test_reject_mismatched_identity_order_and_native_source(pair):
    gallery, start, end = pair
    with pytest.raises(ValueError, match="consecutive"):
        score_prop_flow(gallery, end, start)
    data = json.loads(end.read_text())
    end.write_text(json.dumps(dict(data, focal_id="different ball")))
    with pytest.raises(ValueError, match="same focal"):
        score_prop_flow(gallery, start, end)
    end.write_text(json.dumps(dict(data, frame_png_sha256="f" * 64)))
    with pytest.raises(ValueError, match="PNG digest"):
        score_prop_flow(gallery, start, end)


def test_bad_round_trip_never_counts_as_observed_even_if_forward_endpoint_exists(monkeypatch):
    points = np.array([[[6, 6]], [[7, 7]], [[8, 8]], [[9, 9]]], np.float32)
    forward = np.array([[[7, 6]], [[7, 7]], [[8, 8]], [[-1, 9]]], np.float32)
    reverse = np.array([[[10, 6]], [[7, 7]]], np.float32)
    passes = iter(
        [(forward, np.array([[1], [1], [0], [1]]), None), (reverse, np.array([[1], [0]]), None)]
    )
    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", lambda *a, **kw: next(passes))
    frame = np.zeros((24, 24), np.uint8)
    rows = _propagate(frame, frame, points)
    assert [r["status"] for r in rows] == [
        "round_trip_rejected",
        "backward_failed",
        "forward_failed",
        "outside_frame",
    ]
    assert all(r["end_px"] is None for r in rows)


def test_public_scores_verify_native_video_even_if_gallery_and_reviews_agree(tmp_path):
    from juggletrack.data.review import export_source_review
    from tests.helpers import write_test_video

    video = tmp_path / "moving.mp4"
    write_test_video(video, n_frames=5, fps=25, size=(80, 60))
    folder = tmp_path / "gallery"
    gallery = export_source_review(video, folder, frames=(1, 2))
    manifest = folder / "manifest.json"
    prediction_png = tmp_path / "empty.png"
    assert cv2.imwrite(str(prediction_png), np.zeros((60, 80), np.uint8))
    cli = CliRunner()

    def run_both(label, expected_ok):
        reviews = []
        for frame in gallery["frames"]:
            raw = (folder / frame["image"]).read_bytes()
            frame["image_sha256"] = hashlib.sha256(raw).hexdigest()
            doc = {k: gallery[k] for k in ("width", "height", "schema_version", "source_sha256")}
            doc.update(
                kind="prop_pixel_review",
                frame_idx=frame["frame_idx"],
                frame_png_sha256=frame["image_sha256"],
                source_pts_s=frame["source_pts_s"],
                focal_id="fixture",
                review_method="synthetic",
                visibility="uncertain",
                polygons=[],
            )
            path = tmp_path / f"{label}-{frame['frame_idx']}.json"
            path.write_text(json.dumps(doc))
            reviews.append(str(path))
        manifest.write_text(json.dumps(gallery))
        bound = tmp_path / f"{label}-mask.json"
        pack = cli.invoke(
            app,
            [
                "bind-prop-mask",
                str(manifest),
                str(prediction_png),
                "--frame",
                "1",
                "--focal-id",
                "fixture",
                "--method",
                "empty",
                "--inputs",
                "none",
                "--out",
                str(bound),
            ],
        )
        assert pack.exit_code == 0, pack.output
        for command, evidence in [
            ("prop-flow-eval", reviews),
            ("prop-mask-eval", [reviews[0], str(bound)]),
        ]:
            out = tmp_path / f"{label}-{command}.json"
            result = cli.invoke(
                app, [command, str(manifest), *evidence, "--video", str(video), "--out", str(out)]
            )
            if expected_ok:
                assert result.exit_code == 0, result.output
                assert json.loads(out.read_text())["original_video_verified"] is True
            else:
                assert result.exit_code != 0 and not out.exists()
                assert "pixel" in result.output.lower()

    run_both("verified", True)
    first, second = [folder / frame["image"] for frame in gallery["frames"]]
    assert first.read_bytes() != second.read_bytes()
    first.write_bytes(second.read_bytes())
    run_both("off-by-one", False)


def test_real_score_joint_and_no_joint_support_views(pair, tmp_path):
    from juggletrack.data.prop_flow_view import write_prop_flow_view

    gallery, before, after = pair
    supported = score_prop_flow(gallery, before, after)
    assert supported["target_minus_hand"] is not None
    write_prop_flow_view(tmp_path / "supported.html", gallery, supported)
    assert "Target movement relative to the hand was" in (tmp_path / "supported.html").read_text()

    end = json.loads(after.read_text())
    end["visibility"] = "absent"
    end["polygons"] = [p for p in end["polygons"] if p["label"] != "target"]
    after.write_text(json.dumps(end))
    unsupported = score_prop_flow(gallery, before, after)
    assert unsupported["target_minus_hand"] is None
    write_prop_flow_view(tmp_path / "unsupported.html", gallery, unsupported)
    assert (
        "Too few endpoints landed on both reviewed regions"
        in (tmp_path / "unsupported.html").read_text()
    )
