"""A prior source mark may reorder first-step candidates for explicit review."""

import hashlib
import json

import cv2
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data import review
from juggletrack.data.seed_motion import export_seed_motion_review
from juggletrack.detect.seed_track import _read_source_region, inspect_seed_track
from juggletrack.video import reader
from tests.test_seed_track import frame
from tests.test_source_region_track import fixture


def scene(tmp_path, monkeypatch, *, points=None):
    if points is None:
        points = [[68], [100], [101, 140], [150]]
    frames = [(i, i / 25, frame(xs)) for i, xs in enumerate(points)]
    video, seed, data = fixture(tmp_path, monkeypatch, decoded=frames)
    monkeypatch.setattr(review, "VideoReader", reader.VideoReader)
    prior = tmp_path / "previous.json"
    prior.write_text(
        json.dumps(dict(data, frame_idx=0, source_pts_s=4.25, box_px=[56, 88, 80, 112]))
    )
    return video, prior, seed


def test_review_and_restart_on_alternative_component(tmp_path, monkeypatch):
    video, prior, seed = scene(tmp_path, monkeypatch)
    out = tmp_path / "gallery"
    args = ["review-seed-motion", str(video), str(prior), str(seed), "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    raw = (out / "review.json").read_bytes()
    report = json.loads(raw)
    # 32 native pixels over .04s projects 40 pixels over the next .05s.
    assert report["projected_center_px"] == pytest.approx([140, 100])
    assert [row["source_pts_s"] for row in report["frames"]] == [4.25, 4.29, 4.34]
    assert report["tracker_status"] == "observed"
    target, decoy = report["candidates"]
    assert [target["ordinary_rank"], decoy["ordinary_rank"]] == [2, 1]
    assert not target["ordinary_selected"] and decoy["ordinary_selected"]
    assert target["center_px"] == pytest.approx([140, 100])
    assert target["distance_to_projection_px"] < 1e-9
    assert report["previous_region_sha256"] == hashlib.sha256(prior.read_bytes()).hexdigest()
    assert report["seed_region_sha256"] == hashlib.sha256(seed.read_bytes()).hexdigest()
    for row in report["frames"]:
        image = cv2.imread(str(out / row["image"]))
        assert hashlib.sha256(image[:, :, ::-1].tobytes()).hexdigest() == row["frame_rgb_sha256"]
    page = (out / "index.html").read_text()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest in page and (out / "source/index.html").is_file()
    assert "MOTION-REVIEW" not in page and "REVIEW-SHA" not in page
    assert CliRunner().invoke(app, args).exit_code != 0
    assert (out / "review.json").read_bytes() == raw

    region = dict(
        json.loads(seed.read_bytes()),
        schema_version=2,
        frame_idx=2,
        source_pts_s=4.34,
        box_px=target["box_px"],
        candidate_rank=2,
        motion_review_sha256=digest,
    )
    chosen = tmp_path / "chosen.json"
    chosen.write_text(json.dumps(region))
    track = inspect_seed_track(video, region=chosen, max_frames=2)
    assert track["seed_box_px"] == [129, 89, 152, 112]
    assert track["seed_selection"] == dict(
        method="reviewed_motion_candidate", motion_review_sha256=digest, candidate_rank=2
    )
    assert track["frames"][0]["frame_rgb_sha256"] == report["frames"][2]["frame_rgb_sha256"]
    assert track["frames"][1]["center_px"] == pytest.approx([150, 100])


@pytest.mark.parametrize(
    "target,changes",
    [
        ("prior", {"frame_idx": 2}),
        ("seed", {"frame_idx": 3}),
        ("prior", {"source_sha256": "b" * 64}),
        ("seed", {"width": 299}),
        ("prior", {"source_pts_s": 4.249}),
        ("seed", {"source_pts_offset_s": 4.251}),
    ],
)
def test_mismatched_regions_leave_no_output(tmp_path, monkeypatch, target, changes):
    video, prior, seed = scene(tmp_path, monkeypatch)
    path = prior if target == "prior" else seed
    path.write_text(json.dumps(dict(json.loads(path.read_bytes()), **changes)))
    with pytest.raises(ValueError):
        export_seed_motion_review(video, prior, seed, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    assert not list(tmp_path.glob(".seed-motion-*"))


def test_lost_components_and_gaps(tmp_path, monkeypatch):
    video, prior, seed = scene(tmp_path, monkeypatch, points=[[68], [100], [], []])
    report = export_seed_motion_review(video, prior, seed, tmp_path / "empty")
    assert report["candidates"] == []
    assert report["tracker_status"] == "abstained_no_pixel_component"
    monkeypatch.setattr(review, "_source_frame_pts", lambda _: [4.25, 4.29, 4.49, 4.53])
    report = export_seed_motion_review(video, prior, seed, tmp_path / "gap")
    assert report["projected_center_px"] is None and report["candidates"] == []
    assert report["tracker_status"] == "abstained_clock_gap"
    monkeypatch.setattr(review, "_source_frame_pts", lambda _: [4.25, 4.39, 4.43, 4.47])
    seed.write_text(json.dumps(dict(json.loads(seed.read_bytes()), source_pts_s=4.39)))
    with pytest.raises(ValueError, match="preceding"):
        export_seed_motion_review(video, prior, seed, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_missing_successor_and_changing_input(tmp_path, monkeypatch):
    video, prior, seed = scene(tmp_path, monkeypatch)
    for path, i in [(prior, 2), (seed, 3)]:
        path.write_text(json.dumps(dict(json.loads(path.read_bytes()), frame_idx=i)))
    with pytest.raises(ValueError, match="frame range"):
        export_seed_motion_review(video, prior, seed, tmp_path / "end")
    assert not (tmp_path / "end").exists()

    video, prior, seed = scene(tmp_path, monkeypatch)
    from juggletrack.data import seed_motion

    original = seed_motion._motion_report

    def change_after_export(*args):
        report = original(*args)
        prior.write_bytes(prior.read_bytes() + b" ")
        return report

    monkeypatch.setattr(seed_motion, "_motion_report", change_after_export)
    with pytest.raises(ValueError, match="changed"):
        export_seed_motion_review(video, prior, seed, tmp_path / "changed")
    assert not (tmp_path / "changed").exists()


@pytest.mark.parametrize(
    "change",
    [
        dict(candidate_rank=True),
        dict(candidate_rank=0),
        dict(candidate_rank=1.5),
        dict(motion_review_sha256="A" * 64),
        dict(schema_version=1),
        dict(unknown=None),
    ],
)
def test_motion_candidate_metadata_is_strict(tmp_path, monkeypatch, change):
    _, _, seed = scene(tmp_path, monkeypatch)
    data = dict(
        json.loads(seed.read_bytes()),
        schema_version=2,
        candidate_rank=1,
        motion_review_sha256="c" * 64,
    )
    with pytest.raises(ValueError):
        _read_source_region(json.dumps(dict(data, **change)).encode())
