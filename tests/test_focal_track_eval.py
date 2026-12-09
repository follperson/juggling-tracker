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
    assert "within_radius_track_ids" not in report["frames"][0]
    assert report["frames"][1]["within_radius_track_ids"] == [4]
    assert report["frames"][2]["within_radius_track_ids"] == [4]
    assert report["frames"][3]["reviewed_center"] is None
    assert report["frames"][3]["fixed_id_center"] == {"x": 0.5, "y": 0.5}
    assert "within_radius_track_ids" not in report["frames"][3]
    assert report["frames"][4]["nearest_track_ids"] == [8]
    assert report["frames"][2]["within_radius_track_ids"] == [4]
    assert report["frames"][4]["within_radius_track_ids"] == [8]
    assert report["frames"][5]["within_radius_track_ids"] == [8]
    assert report["post_seed_candidate_counts"] == dict(none=0, one=3, multiple=0)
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
    assert report["frames"][1]["within_radius_track_ids"] == [4]
    assert report["frames"][2]["within_radius_track_ids"] == [4]
    assert report["frames"][4]["within_radius_track_ids"] == [8]
    assert report["frames"][5]["within_radius_track_ids"] == [8]
    assert report["post_seed_candidate_counts"] == dict(none=0, one=1, multiple=0)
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


def test_seed_sensitivity_scores_all_candidates_without_changing_nearest_primary(tmp_path):
    m, r, t = files(tmp_path)
    tracks = json.loads(t.read_text())
    # A farther seed candidate wins more later frames; it must never become primary.
    tracks['points'].append(dict(frame_idx=11, t=.05, track_id=8, x=.52, y=.5))
    # Outside the inclusive seed radius is not a candidate, even if it matches later.
    tracks['points'].append(dict(frame_idx=11, t=.05, track_id=9, x=.56, y=.5))
    t.write_text(json.dumps(tracks))
    report = score_focal_track(m, r, t, radius_px=10)
    sensitivity = report['seed_sensitivity']
    assert report['seed']['track_id'] == 4
    assert report['fixed_id_coverage'] == 1 / 3
    assert sensitivity['status'] == 'multiple_candidates'
    assert sensitivity['radius_px'] == 10
    assert sensitivity['post_seed_visible'] == 3
    a, b = sensitivity['candidates']
    assert a['track_id'] == 4 and a['distance_px'] == 0
    assert b['track_id'] == 8 and b['distance_px'] == pytest.approx(4)
    assert a['counts'] == dict(matched=1, outside_radius=1, missing=1)
    assert b['counts'] == dict(matched=2, outside_radius=0, missing=1)
    assert a['fixed_id_coverage'] == 1 / 3 and b['fixed_id_coverage'] == 2 / 3
    assert (sensitivity['coverage_min'], sensitivity['coverage_max']) == (1 / 3, 2 / 3)
    result = CliRunner().invoke(app, [
        'focal-track-eval', *map(str, (m, r, t)), '--radius-px', '10',
        '--out', str(tmp_path / 'out.json'),
    ])
    assert result.exit_code == 0, result.output
    assert 'Conditional nearest-seed primary' in result.output
    assert 'Seed identity ambiguous: 2 IDs' in result.output
    assert '33.3% to 66.7%' in result.output


def test_post_seed_candidates_sort_by_native_distance_then_id_and_include_radius_edge(tmp_path):
    m, r, t = files(tmp_path)
    tracks = json.loads(t.read_text())
    # At frame 14, ID 8 is centered, IDs 2 and 10 tie at 4px, and ID 12 is
    # exactly on the inclusive 10px edge. The lower ID wins an exact tie.
    tracks['points'].extend([
        dict(frame_idx=14, t=.2, track_id=10, x=.52, y=.5),
        dict(frame_idx=14, t=.2, track_id=2, x=.52, y=.5),
        dict(frame_idx=14, t=.2, track_id=12, x=.5, y=.6),
    ])
    t.write_text(json.dumps(tracks))
    report = score_focal_track(m, r, t, radius_px=10)
    row = report['frames'][4]
    assert row['within_radius_track_ids'] == [8, 2, 10, 12]
    assert report['post_seed_candidate_counts'] == dict(none=0, one=2, multiple=1)
    assert sum(report['post_seed_candidate_counts'].values()) == report['counts']['post_seed_visible']


def test_post_seed_empty_candidate_rows_and_failed_seed_are_counted(tmp_path):
    m, r, t = files(tmp_path, seed_points=())
    tracks = json.loads(t.read_text())
    tracks['points'] = [p for p in tracks['points'] if p['frame_idx'] <= 11]
    t.write_text(json.dumps(tracks))
    report = score_focal_track(m, r, t, radius_px=10)
    assert report['seed']['status'] == 'no_match'
    assert [report['frames'][i]['within_radius_track_ids'] for i in (2, 4, 5)] == [
        [], [], [],
    ]
    assert report['post_seed_candidate_counts'] == dict(none=3, one=0, multiple=0)
    assert sum(report['post_seed_candidate_counts'].values()) == report['counts']['post_seed_visible']


def test_post_seed_candidate_counts_include_unseeded_frames_but_no_seed_has_no_rows(tmp_path):
    m, r, t = files(tmp_path, seed_points=())
    report = score_focal_track(m, r, t, radius_px=10)
    assert report['seed']['status'] == 'no_match'
    assert report['post_seed_candidate_counts'] == dict(none=0, one=3, multiple=0)
    m, r, t = files(tmp_path)
    review = json.loads(r.read_text())
    for mark in review['frames']:
        mark.update(state='uncertain')
    r.write_text(json.dumps(review))
    report = score_focal_track(m, r, t, radius_px=10)
    assert report['post_seed_candidate_counts'] == dict(none=0, one=0, multiple=0)
    assert all('within_radius_track_ids' not in row for row in report['frames'])


@pytest.mark.parametrize('seed_points,status', [
    ((3, 4), 'multiple_candidates'), ((), 'no_candidates'), ((4,), 'unique_candidate'),
])
def test_seed_sensitivity_preserves_exact_tie_and_no_match(tmp_path, seed_points, status):
    report = score_focal_track(*files(tmp_path, seed_points), radius_px=10)
    sensitivity = report['seed_sensitivity']
    assert sensitivity['status'] == status
    assert len(sensitivity['candidates']) == len(seed_points)
    assert sensitivity['post_seed_visible'] == 3
    if seed_points == (3, 4):
        assert report['seed'] == dict(frame_idx=11, track_id=None, status='ambiguous')
        assert report['fixed_id_coverage'] is None
        assert sensitivity['coverage_min'] == 0 and sensitivity['coverage_max'] == 1 / 3
    elif not seed_points:
        assert sensitivity['coverage_min'] is sensitivity['coverage_max'] is None
    else:
        assert sensitivity['coverage_min'] == sensitivity['coverage_max'] == 1 / 3


@pytest.mark.parametrize('multiple', [False, True])
def test_seed_sensitivity_zero_post_seed_frames_is_unavailable(tmp_path, multiple):
    paths = files(tmp_path)
    m, r, t = paths
    if multiple:
        tracks = json.loads(t.read_text())
        tracks['points'].append(dict(frame_idx=15, t=.25, track_id=9, x=.5, y=.51))
        t.write_text(json.dumps(tracks))
    out = tmp_path / 'out.json'
    result = CliRunner().invoke(app, [
        'focal-track-eval', *map(str, paths), '--radius-px', '10', '--seed-frame', '15',
        '--out', str(out),
    ])
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    assert report['fixed_id_coverage'] is None
    sensitivity = report['seed_sensitivity']
    assert sensitivity['post_seed_visible'] == 0
    assert sensitivity['coverage_min'] is sensitivity['coverage_max'] is None
    for candidate in sensitivity['candidates']:
        assert candidate['counts'] == dict(matched=0, outside_radius=0, missing=0)
        assert candidate['fixed_id_coverage'] is None
    assert 'coverage unavailable' in result.output
    if multiple:
        assert 'Conditional nearest-seed primary' in result.output
        assert 'Seed sensitivity coverage unavailable' in result.output


def test_sensitivity_uses_declared_seed_and_excludes_preseed_and_hidden_frames(tmp_path):
    paths = files(tmp_path)
    report = score_focal_track(*paths, radius_px=10, seed_frame=14)
    sensitivity = report['seed_sensitivity']
    assert sensitivity['status'] == 'unique_candidate'
    assert sensitivity['post_seed_visible'] == 1
    candidate, = sensitivity['candidates']
    assert candidate['track_id'] == 8
    assert candidate['counts'] == dict(matched=1, outside_radius=0, missing=0)
    assert candidate['fixed_id_coverage'] == 1


def test_sensitivity_no_definite_seed_has_no_candidates_or_range(tmp_path):
    m, r, t = files(tmp_path)
    review = json.loads(r.read_text())
    for mark in review['frames']:
        mark.update(state='uncertain')
    r.write_text(json.dumps(review))
    report = score_focal_track(m, r, t, radius_px=10)
    assert report['seed_sensitivity'] == dict(
        status='no_visible_center', radius_px=10, post_seed_visible=0,
        candidates=[], coverage_min=None, coverage_max=None,
    )


@pytest.mark.parametrize('distance,radius,expected_ids', [
    (8., 8., [8, 4]), (8., 7., [8]),
])
def test_declared_seed_candidate_radius_is_inclusive_and_ignores_preseed(
    tmp_path, distance, radius, expected_ids,
):
    m, r, t = files(tmp_path)
    tracks = json.loads(t.read_text())
    # Exact binary coordinates: 0.125 * 64 = 8 pixels on y.
    for p in (m, r):
        data = json.loads(p.read_text())
        data['height'] = 64
        p.write_text(json.dumps(data))
    for point in tracks['points']:
        if point['frame_idx'] == 14 and point['track_id'] == 4:
            point.update(x=.5, y=.625)
    t.write_text(json.dumps(tracks))
    report = score_focal_track(m, r, t, radius_px=radius, seed_frame=14)
    candidates = report['seed_sensitivity']['candidates']
    assert [c['track_id'] for c in candidates] == expected_ids
    assert report['seed']['track_id'] == 8
    assert report['seed_sensitivity']['post_seed_visible'] == 1
    for candidate in candidates:
        assert sum(candidate['counts'].values()) == 1
    if len(candidates) == 2:
        assert candidates[1]['distance_px'] == distance
        assert candidates[1]['counts'] == dict(matched=0, outside_radius=0, missing=1)
