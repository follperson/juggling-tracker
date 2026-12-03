import hashlib
import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.eval.prop_masks import bind_prop_mask, score_prop_masks


@pytest.fixture
def case(tmp_path):
    width, height = 10, 8
    image = tmp_path / "frame_00000004.png"
    assert cv2.imwrite(str(image), np.zeros((height, width, 3), np.uint8))
    png_sha = hashlib.sha256(image.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.json"
    meta = dict(schema_version=1, width=width, height=height, source_sha256="a" * 64)
    row = dict(
        frame_idx=4, t=0.25, offset_s=0, source_pts_s=123.25, image=image.name, image_sha256=png_sha
    )
    manifest.write_text(
        json.dumps(
            dict(
                **meta,
                source_pts_offset_s=123.0,
                target_t=0.25,
                clock="session_seconds_zero_at_first_source_pts",
                timestamp_mode="ffprobe_frame_pts_no_fallback",
                frames=[row],
            )
        )
    )
    review = tmp_path / "review.json"
    review.write_text(
        json.dumps(
            dict(
                **meta,
                kind="prop_pixel_review",
                frame_idx=4,
                frame_png_sha256=png_sha,
                source_pts_s=123.25,
                focal_id="left ball",
                review_method="synthetic",
                visibility="visible",
                polygons=[
                    dict(label="target", points=[[1, 1], [3, 1], [3, 3], [1, 3]]),
                    dict(label="hand", points=[[4, 1], [5, 1], [5, 3], [4, 3]]),
                ],
            )
        )
    )
    pixels = np.zeros((height, width), np.uint8)
    pixels[1:3, 2:6] = 255
    pixels[0, 0] = 255
    binary = tmp_path / "selected.png"
    assert cv2.imwrite(str(binary), pixels)
    report = bind_prop_mask(
        manifest,
        binary,
        frame_idx=4,
        focal_id="left ball",
        method="synthetic segmentation",
        inputs="preceding seed box",
    )
    pred = tmp_path / "prediction.json"
    pred.write_text(json.dumps(report))
    return manifest, review, pred, binary


def test_score_marked_pixels_and_count_unknown_separately(case, tmp_path):
    manifest, review, pred, binary = case
    other = tmp_path / "stopped.json"
    assert cv2.imwrite(str(binary), np.zeros((8, 10), np.uint8))
    cli = CliRunner()
    command = cli.invoke(
        app,
        [
            "bind-prop-mask",
            str(manifest),
            str(binary),
            "--frame",
            "4",
            "--focal-id",
            "left ball",
            "--method",
            "stopped",
            "--inputs",
            "seed",
            "--out",
            str(other),
        ],
    )
    assert command.exit_code == 0, command.output
    out = tmp_path / "score.json"
    argv = [
        "prop-mask-eval",
        str(manifest),
        str(review),
        str(pred),
        "--compare",
        str(other),
        "--out",
        str(out),
    ]
    command = cli.invoke(app, argv)
    assert command.exit_code == 0, command.output
    data = json.loads(out.read_text())
    primary, comparison = data["predictions"]["primary"], data["predictions"]["comparison"]
    assert data["marked_px"] == dict(target=9, hand=6, background=0, other_prop=0)
    assert primary["covered_px"] == dict(target=4, hand=4, background=0, other_prop=0)
    assert primary["predicted_px"] == 9 and primary["unmarked_predicted_px"] == 1
    assert primary["fraction_of_marked"] == dict(
        target=4 / 9, hand=4 / 6, background=None, other_prop=None
    )
    assert (
        primary["inputs"] == "preceding seed box"
        and primary["false_pixels_on_absent_frame"] is None
    )
    assert comparison["predicted_px"] == 0 and comparison["fraction_of_marked"]["target"] == 0
    assert cli.invoke(app, argv).exit_code != 0
    assert json.loads(out.read_text()) == data


@pytest.mark.parametrize(("visibility", "expected"), [("absent", 9), ("uncertain", None)])
def test_only_explicit_absence_is_scored_as_a_false_mask(case, visibility, expected):
    manifest, review, pred, _ = case
    data = json.loads(review.read_text())
    review.write_text(json.dumps(dict(data, visibility=visibility, polygons=[])))
    score = score_prop_masks(manifest, review, pred)["predictions"]["primary"]
    assert score["false_pixels_on_absent_frame"] == expected
    assert score["fraction_of_marked"]["target"] is None


@pytest.mark.parametrize(
    ("source", "field", "wrong"),
    [
        ("prediction", "frame_idx", 2),
        ("prediction", "focal_id", "other ball"),
        ("prediction", "source_pts_s", 124),
        ("prediction", "source_sha256", "b" * 64),
        ("review", "frame_png_sha256", "f" * 64),
        ("prediction", "mask_sha256", "0" * 64),
        ("prediction", "mask_png_base64", "bad*data"),
        ("review", "visibility", "absent"),
        ("review", "polygons", []),
        ("review", "polygons", [dict(label="target", points=[[0, 0], [0, 1], [10, 1]])]),
        ("review", "polygons", [dict(label="target", points=[[0, 0], [1, 1], [2, 2]])]),
    ],
)
def test_wrong_binding_and_invalid_review_fail(case, source, field, wrong):
    manifest, review, pred, _ = case
    path = pred if source == "prediction" else review
    path.write_text(json.dumps(dict(json.loads(path.read_text()), **{field: wrong})))
    with pytest.raises(ValueError):
        score_prop_masks(manifest, review, pred)


def test_conflicting_label_edges_and_changed_original_fail(case):
    manifest, review, pred, _ = case
    data = json.loads(review.read_text())
    data["polygons"].append(dict(label="target", points=[[4, 3], [6, 4], [4, 5]]))
    review.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="conflicting"):
        score_prop_masks(manifest, review, pred)
    assert cv2.imwrite(str(manifest.parent / "frame_00000004.png"), np.ones((8, 10, 3), np.uint8))
    with pytest.raises(ValueError, match="PNG differs"):
        score_prop_masks(manifest, review, pred)


@pytest.mark.parametrize(
    "pixels",
    [
        np.zeros((4, 5), np.uint8),
        np.ones((8, 10), np.uint8),
        np.zeros((8, 10, 3), np.uint8),
        np.zeros((8, 10), np.uint16),
    ],
)
def test_binary_image_must_be_native_single_channel_black_white(case, pixels):
    manifest, _, _, binary = case
    assert cv2.imwrite(str(binary), pixels)
    with pytest.raises(ValueError):
        bind_prop_mask(
            manifest, binary, frame_idx=4, focal_id="left ball", method="fixture", inputs="seed"
        )
