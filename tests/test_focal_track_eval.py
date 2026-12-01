import json

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.eval.focal_track import score_focal_track


def files(tmp_path, seed_points=(4,)):
    """Native pixels are twice as wide across x as y at this aspect ratio."""
    common = dict(
        schema_version=1,
        source_sha256="a" * 64,
        width=200,
        height=100,
        clock="session_seconds_zero_at_first_source_pts",
        timestamp_mode="ffprobe_frame_pts_no_fallback",
        source_pts_offset_s=5.0,
        target_t=0.15,
    )
    frames = [
        dict(
            frame_idx=i + 10,
            t=i * 0.05,
            source_pts_s=5 + i * 0.05,
            offset_s=i * 0.05 - 0.15,
            image=f"{i}.png",
        )
        for i in range(6)
    ]
    manifest, review, tracks = [
        tmp_path / name for name in ("manifest.json", "review.json", "tracks.json")
    ]
    manifest.write_text(json.dumps({**common, "frames": frames}))
    marks = [
        dict(**f, state=state, center=center)
        for f, state, center in zip(
            frames,
            [None, "airborne", "airborne", "occluded", "held", "falling"],
            [
                None,
                {"x": 0.5, "y": 0.5},
                {"x": 0.5, "y": 0.5},
                None,
                {"x": 0.5, "y": 0.5},
                {"x": 0.5, "y": 0.5},
            ],
        )
    ]
    review.write_text(
        json.dumps(
            dict(
                **common,
                kind="focal_flight_review",
                focal_id="ball",
                review_method="synthetic",
                frames=marks,
            )
        )
    )

    def point(i, track_id, x, y):
        return dict(frame_idx=i + 10, t=i * 0.05, track_id=track_id, x=x, y=y)

    points = [point(1, i, 0.5, 0.5) for i in seed_points] + [
        point(2, 4, 0.5, 0.57),
        point(3, 4, 0.5, 0.5),
        point(4, 4, 0.57, 0.5),
        point(4, 8, 0.5, 0.5),
        point(5, 8, 0.5, 0.5),
    ]
    tracks.write_text(
        json.dumps(
            dict(schema_version=1, purpose="review_identities_not_catch_events", points=points)
        )
    )
    return manifest, review, tracks


def test_cli_freezes_one_identity_and_keeps_unknowns_unscored(tmp_path):
    paths = files(tmp_path)
    out = tmp_path / "report.json"
    result = CliRunner().invoke(
        app, ["focal-track-eval", *map(str, paths), "--out", str(out), "--radius-px", "10"]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    assert report["seed"] == dict(frame_idx=11, status="matched", track_id=4)
    assert report["counts"] == dict(
        visible=4,
        any_center_matches=4,
        post_seed_visible=3,
        post_seed_any_center_matches=3,
        matched=1,
        outside_radius=1,
        missing=1,
        unseeded=0,
    )
    assert "fixed_id_status" not in report["frames"][3]
    assert report["frames"][3]["reviewed_center"] is None
    assert report["frames"][3]["fixed_id_center"] == {"x": 0.5, "y": 0.5}
    assert report["frames"][4]["nearest_track_ids"] == [8]
    assert report["post_seed_by_state"]["held"] == {"outside_radius": 1}
    assert report["post_seed_by_state"]["falling"] == {"missing": 1}
    assert len(report["tracks_sha256"]) == 64


@pytest.mark.parametrize("seed_points,expected", [((), "no_match"), ((3, 4), "ambiguous")])
def test_failed_or_ambiguous_seed_never_reacquires(tmp_path, seed_points, expected):
    report = score_focal_track(*files(tmp_path, seed_points), radius_px=10)
    assert report["seed"]["status"] == expected
    assert report["counts"]["matched"] == 0 and report["counts"]["unseeded"] == 3
    assert report["fixed_id_coverage"] is None
    assert report["counts"]["post_seed_any_center_matches"] == 3


def test_declared_seed_restricts_evaluation_to_future_observations(tmp_path):
    paths = files(tmp_path)
    report = score_focal_track(*paths, radius_px=10, seed_frame=14)
    assert report["seed"]["track_id"] == 8
    assert report["counts"]["post_seed_visible"] == report["counts"]["matched"] == 1
    with pytest.raises(ValueError, match="definite reviewed center"):
        score_focal_track(*paths, radius_px=10, seed_frame=13)


def test_unreviewed_or_uncertain_window_has_no_seed(tmp_path):
    m, r, t = files(tmp_path)
    data = json.loads(r.read_text())
    for mark in data["frames"]:
        mark.update(state="uncertain")
    r.write_text(json.dumps(data))
    report = score_focal_track(m, r, t, radius_px=10)
    assert report["seed"]["status"] == "no_visible_center" and report["counts"]["visible"] == 0


@pytest.mark.parametrize(
    "mismatch", ["source", "order", "timestamp", "duplicate_id", "point_clock", "null_visible"]
)
def test_reject_invalid_inputs_before_writing(tmp_path, mismatch):
    m, r, t = files(tmp_path)
    gallery, review, tracks = [json.loads(p.read_text()) for p in (m, r, t)]
    if mismatch == "source":
        review["source_sha256"] = "f" * 64
    elif mismatch == "order":
        for data in (gallery, review):
            data["frames"].reverse()
    elif mismatch == "timestamp":
        for data in (gallery, review):
            data["frames"][0]["source_pts_s"] += 1
    elif mismatch == "duplicate_id":
        tracks["points"].append(tracks["points"][0])
    elif mismatch == "point_clock":
        tracks["points"][1]["t"] += 0.01
    else:
        review["frames"][1]["center"] = None
    for p, data in zip((m, r, t), (gallery, review, tracks)):
        p.write_text(json.dumps(data))
    out = tmp_path / "report.json"
    out.write_text("previous")
    result = CliRunner().invoke(
        app, ["focal-track-eval", str(m), str(r), str(t), "--out", str(out), "--radius-px", "10"]
    )
    assert result.exit_code == 2
    assert out.read_text() == "previous"


def test_bound_export_checks_native_source_clock_and_refuses_other_video(tmp_path):
    from juggletrack.eval.benchmark import _sha256
    from juggletrack.pipeline.offline import save_detections_jsonl
    from juggletrack.types import Detection
    from tests.helpers import write_test_video

    m, r, _ = files(tmp_path)
    video, detections, tracks = (
        tmp_path / name for name in ("balls.mp4", "dets.jsonl", "bound.json")
    )
    write_test_video(video, n_frames=20, fps=20.0, size=(200, 100))
    rows = [Detection(frame_idx=i, t=i / 20.0, x=0.5, y=0.5) for i in range(10, 16)]
    save_detections_jsonl(rows, detections)
    args = ["tracks", str(detections), "--video", str(video), "--out", str(tracks)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    with pytest.raises(ValueError, match="different source"):
        score_focal_track(m, r, tracks, radius_px=10)
    for p in (m, r):
        data = json.loads(p.read_text())
        data["source_sha256"] = _sha256(video)
        for f in data["frames"]:
            f["t"] += 0.5
            f["source_pts_s"] += 0.5
            f["offset_s"] += 0.5
        p.write_text(json.dumps(data))
    assert (
        score_focal_track(m, r, tracks, radius_px=10)["source_binding"] == "video_and_clock_checked"
    )
    tracks.unlink()
    rows[-1].t = 2.0
    save_detections_jsonl(rows, detections)
    invalid = CliRunner().invoke(app, args)
    assert invalid.exit_code == 2 and "timestamp disagrees" in invalid.output
    assert not tracks.exists()
    rows[-1].frame_idx = 35
    save_detections_jsonl(rows, detections)
    invalid = CliRunner().invoke(app, args)
    assert invalid.exit_code == 2 and "outside decoded source" in invalid.output
    assert not tracks.exists()
