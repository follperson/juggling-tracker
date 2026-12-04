"""Exercise review seeds through public CLIs and actual lossless source pixels."""

import hashlib
import json
import math

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.review import _source_frame_pts


@pytest.fixture
def source(tmp_path):
    video = tmp_path / "two-comoving-pairs.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 30, (540, 540))
    assert writer.isOpened()
    originals = []
    for index in range(31):
        image = np.full((540, 540, 3), 220, np.uint8)
        for y in (180, 360):
            for dx in (-12, 12):
                cv2.circle(image, (70 + 8 * index + dx, y), 10, (35, 35, 35), -1)
        originals.append(image)
        writer.write(image)
    writer.release()
    return video, originals


def invoke(*args):
    return CliRunner().invoke(app, list(map(str, args)))


def bank(video, out, *, pairs=False):
    args = ["balls", "propose-temporal", video, "--out", out]
    if pairs:
        args.append("--pair-fragments")
    result = invoke(*args)
    assert result.exit_code == 0, result.output
    return json.loads(out.read_text())


def inspect(video, out, *, frame=15, rank=1, kind="pair", extra=()):
    return invoke("balls", "inspect-motion-seed", video, "--frame", frame,
                  "--rank", rank, "--kind", kind, "--max-frames", 8, "--out", out, *extra)


def test_pair_flag_preserves_default_bank_and_true_rank_ties(source, tmp_path):
    video, _ = source
    plain = bank(video, tmp_path / "plain.json")
    enriched = bank(video, tmp_path / "pairs.json", pairs=True)
    for key in plain:
        if key != "frames":
            assert enriched[key] == plain[key]
    assert len(plain["frames"]) == len(enriched["frames"])
    for before, after in zip(plain["frames"], enriched["frames"], strict=True):
        assert "fragment_pairs" not in before and "moving_singles" not in before
        assert {k: v for k, v in after.items()
                if k not in {"fragment_pairs", "moving_singles"}} == before
        assert {"fragment_pairs", "moving_singles"} <= after.keys()
    row = enriched["frames"][15]
    pairs = row["fragment_pairs"]
    assert len(pairs) == 2
    assert [p["rank"] for p in pairs] == [1, 2]
    assert pairs[0]["score"] == pytest.approx(pairs[1]["score"])
    assert pairs[0]["weighted_darkening"] == pytest.approx(pairs[1]["weighted_darkening"])
    assert [p["y_px"] for p in pairs] == [180, 360]
    assert len(row["moving_singles"]) == 4
    assert {tuple(p["component_indices"]) for p in pairs} == {(0, 1), (2, 3)}


@pytest.mark.parametrize("kind,rank", [("pair", 1), ("pair", 2), ("single", 1)])
def test_inspection_binds_selected_geometry_original_rgb_and_availability(
    source, tmp_path, kind, rank,
):
    video, originals = source
    enriched = bank(video, tmp_path / "bank.json", pairs=True)
    out = tmp_path / f"inspect-{kind}-{rank}"
    result = inspect(video, out, kind=kind, rank=rank)
    assert result.exit_code == 0, result.output
    report = json.loads((out / "report.json").read_text())
    assert report["source_sha256"] == hashlib.sha256(video.read_bytes()).hexdigest()
    assert (report["width"], report["height"]) == (540, 540)
    assert report["observed_frame"] == 15 and report["available_frame"] == 20
    pts = _source_frame_pts(video)
    assert report["observed_t"] == pytest.approx(pts[15] - pts[0])
    assert report["available_t"] == pytest.approx(pts[20] - pts[0])
    selected = report["selection"]
    assert (selected["kind"], selected["rank"]) == (kind, rank)
    candidate = enriched["frames"][15]["fragment_pairs" if kind == "pair" else "moving_singles"][rank-1]
    x, y, w, h = candidate["bbox_px"]
    assert selected["box_px"] == [math.floor(x), math.floor(y), math.ceil(x+w), math.ceil(y+h)]
    assert selected["center_px"] == pytest.approx([candidate["x_px"], candidate["y_px"]])
    assert len(selected["components"]) == len(selected["previous_components"]) == (2 if kind == "pair" else 1)
    for field, index_field, source_index in (
        ("components", "component_indices", 15),
        ("previous_components", "previous_component_indices", 14),
    ):
        assert [piece["index"] for piece in selected[field]] == candidate[index_field]
        for piece, component_index in zip(selected[field], candidate[index_field], strict=True):
            component = enriched["frames"][source_index]["candidates"][component_index]
            left, top, width, height = component["bbox_px"]
            assert piece["box_px"] == [math.floor(left), math.floor(top),
                                       math.ceil(left+width), math.ceil(top+height)]
            assert piece["center_px"] == pytest.approx([component["x_px"], component["y_px"]])
    assert (out / "index.html").is_file()
    assert report["max_frames"] == 8
    assert report["frames"]
    for row in report["frames"]:
        index = row["frame_idx"]
        assert 0 <= index < len(originals)
        image = cv2.imread(str(out / row["image"]))
        assert image is not None
        assert np.array_equal(image, originals[index])
        assert hashlib.sha256(image[:, :, ::-1].tobytes()).hexdigest() == row["frame_rgb_sha256"]
        assert row["source_pts_s"] == pytest.approx(pts[index])
        assert row["t"] == pytest.approx(pts[index] - pts[0])
        assert "detections" not in row
        if "track" in row or "foreground" in row:
            assert row["estimate_available_t"] >= max(report["available_t"], row["t"])
    assert list((out / "source").glob("*.png"))
    raw = (out / "report.json").read_bytes()
    assert inspect(video, out, kind=kind, rank=rank).exit_code != 0
    assert (out / "report.json").read_bytes() == raw


@pytest.mark.parametrize("frame,rank,kind", [(0, 1, "pair"), (5, 1, "pair"), (15, 99, "pair"),
                                          (30, 1, "pair"), (31, 1, "single")])
def test_missing_selection_leaves_no_partial_output(source, tmp_path, frame, rank, kind):
    out = tmp_path / "missing"
    result = inspect(source[0], out, frame=frame, rank=rank, kind=kind)
    assert result.exit_code != 0
    assert not out.exists()


def test_blank_source_has_no_motion_seed(tmp_path):
    video = tmp_path / "blank.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 30, (540, 540))
    assert writer.isOpened()
    for _ in range(31):
        writer.write(np.full((540, 540, 3), 220, np.uint8))
    writer.release()
    for kind in ("pair", "single"):
        out = tmp_path / kind
        assert inspect(video, out, kind=kind).exit_code != 0
        assert not out.exists()


def test_late_selection_eof_is_bounded_and_preview_remains_conditional(source, tmp_path):
    video, originals = source
    out = tmp_path / "eof"
    result = inspect(video, out, frame=25, extra=("--preview-merged-seed",))
    assert result.exit_code == 0, result.output
    report = json.loads((out / "report.json").read_text())
    assert report["available_frame"] == 30
    assert all(row["frame_idx"] < len(originals) for row in report["frames"])
    for row in report["frames"]:
        assert "detections" not in row
        if "foreground" in row:
            assert row["foreground"]["status"] in {"proposed", "stopped"}
            assert row["estimate_available_t"] >= report["available_t"]


def test_occupancy_bank_and_gallery_share_rank_source_pixels_and_background(source, tmp_path):
    video, originals = source
    path = tmp_path / 'occupancy.json'
    result = invoke('balls', 'propose-temporal', video, '--occupancy-context', '--out', path)
    assert result.exit_code == 0, result.output
    proposals = json.loads(path.read_text())
    index, rank = 5, 2  # First usable frame has no usable preceding candidate bank.
    out = tmp_path / 'occupancy'
    result = inspect(video, out, frame=index, kind='occupancy', rank=rank)
    assert result.exit_code == 0, result.output
    report = json.loads((out/'report.json').read_text())
    candidate = next(c for c in proposals['frames'][index]['candidates'] if c['evidence_rank'] == rank)
    selection = report['selection']
    assert selection['components'][0]['index'] == candidate['component_index']
    assert selection['occupancy'] == candidate['occupancy']
    assert selection['polarity'] == candidate['polarity']
    assert report['occupancy_recipe'] == proposals['recipe']
    assert report['occupancy_recipe_sha256'] == proposals['recipe_sha256']
    assert report['source_sha256'] == proposals['source']['sha256']
    assert report['temporal_implementation_sha256'] == proposals['implementation_sha256']
    assert report['available_t'] == pytest.approx(proposals['frames'][index]['available_t'])
    assert report['available_frame'] == 10 and report['frames'][0]['frame_idx'] == 0
    crops = report['contrast_crops']
    assert crops['background_frames'] == [0, 2, 8, 10]
    x, y, width, height = candidate['bbox_working_px']
    def patch(frame_idx):
        return originals[frame_idx][y-3:y+height+3, x-3:x+width+3, 0]
    reference = np.median([patch(i) for i in crops['background_frames']], axis=0)
    expected_images = dict(previous=patch(4), current=patch(5), next=patch(6),
                           background=np.rint(reference).astype(np.uint8))
    for name, expected in expected_images.items():
        assert np.array_equal(cv2.imread(str(out/crops['images'][name]), cv2.IMREAD_GRAYSCALE), expected)
    assert selection['previous_components'] == []
    assert crops['box_in_crop_xywh'] == [3, 3, width, height]
    assert all(row['estimate_available_t'] >= report['available_t']
               for row in report['frames'] if 'track' in row)


def test_occupancy_small_box_remains_reviewable_without_tracker(tmp_path):
    video = tmp_path/'small.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'FFV1'), 30, (180, 180))
    assert writer.isOpened()
    for i in range(12):
        image = np.full((180, 180, 3), 190, np.uint8)
        image[50:54, 6*i:6*i+4] = 25
        writer.write(image)
    writer.release()
    out = tmp_path/'small-review'
    result = inspect(video, out, frame=5, kind='occupancy')
    assert result.exit_code == 0, result.output
    report = json.loads((out/'report.json').read_text())
    assert 'eight native pixels' in report['selection']['tracking_unavailable']
    assert len(report['contrast_crops']['images']) == 4
    assert all('track' not in frame and 'frame_rgb_sha256' in frame for frame in report['frames'])


def test_incompatible_bank_recipes_leave_destination_available(source, tmp_path):
    out = tmp_path/'unused.json'
    result = invoke('balls', 'propose-temporal', source[0], '--occupancy-context',
                    '--pair-fragments', '--out', out)
    assert result.exit_code != 0 and 'choose one proposal recipe' in result.output
    assert not out.exists()
