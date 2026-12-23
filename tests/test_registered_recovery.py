"""Explicitly synthetic source-pixel diagrams; never real-footage accuracy claims."""
import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.analyze import AnalyzeConfig
from juggletrack.cli import app
from juggletrack.detect.registered import BallProfile
from juggletrack.pipeline.color_recovery import add_color_runs, supplement_registered_runs
from juggletrack.pipeline.offline import run_offline
from juggletrack.types import SessionResult
from juggletrack.video.reader import VideoReader
from tests.test_local_cascade import flights


def diagram(tmp_path, *, count=6, falling=False, background=(0, 0, 0)):
    """Render every observed physics point; the public CLI must read these pixels."""
    video = tmp_path / 'synthetic-flights.mp4'
    detections = flights(count, falling=falling)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 30., (640, 480))
    assert writer.isOpened()
    try:
        for idx in range(75):
            frame = np.full((480, 640, 3), background, np.uint8)
            for d in detections:
                if d.frame_idx == idx:
                    cv2.circle(frame, (round(d.x*640), round(d.y*480)), 7, (0, 0, 220), -1)
            writer.write(frame)
    finally:
        writer.release()
    profile = BallProfile(hue=0., saturation_min=100., value_min=100., radius_fraction=7/480)
    path = tmp_path / 'red.json'
    path.write_text(profile.model_dump_json())
    empty = tmp_path / 'empty.jsonl'
    empty.write_text('')
    return video, path, empty


def test_public_cli_recovers_from_zero_seeds_in_actual_source_pixels(tmp_path):
    video, profile, empty = diagram(tmp_path)
    args = ['analyze', str(video), '--detections', str(empty), '--no-overlay']
    plain = CliRunner().invoke(app, [*args, '--out', str(tmp_path/'plain')])
    assert plain.exit_code == 0, plain.output
    assert not SessionResult.model_validate_json((tmp_path/'plain/analysis.json').read_text()).runs
    result = CliRunner().invoke(app, [*args, '--recovery-profile', str(profile),
                                     '--recovery-profile', str(profile),
                                     '--out', str(tmp_path/'registered')])
    assert result.exit_code == 0, result.output
    session = SessionResult.model_validate_json((tmp_path/'registered/analysis.json').read_text())
    assert len(session.runs) == 1
    assert session.runs[0].catches >= 4
    assert session.meta['registered_recovery_profiles'] == 2
    assert len({a.id for a in session.arcs}) == len(session.arcs)
    assert not session.drops


@pytest.mark.parametrize('count,falling', [(3, False), (6, True)])
def test_source_diagrams_need_quorum_and_rising_witness(tmp_path, count, falling):
    video, profile, empty = diagram(tmp_path, count=count, falling=falling)
    profiles = [BallProfile.model_validate_json(profile.read_bytes())]
    result = run_offline(video, [], recovery_profiles=profiles)
    assert not result.session.runs


def test_registered_path_preserves_existing_runs_and_no_duplicate(tmp_path):
    video, path, _ = diagram(tmp_path)
    profile = BallProfile.model_validate_json(path.read_bytes())
    with VideoReader(video) as reader:
        info = reader.info
    base = add_color_runs(SessionResult(), flights(), [(0, 3)], AnalyzeConfig())
    assert base.runs
    assert supplement_registered_runs(video, info, base, [profile], AnalyzeConfig()) is base


def test_profile_cli_validation_preserves_prior_analysis(tmp_path):
    video, profile, empty = diagram(tmp_path)
    out = tmp_path/'out'
    out.mkdir()
    original = out/'analysis.json'
    original.write_text('previous')
    profile.write_text(json.dumps({'hue': 999}))
    result = CliRunner().invoke(app, ['analyze', str(video), '--detections', str(empty),
        '--recovery-profile', str(profile), '--out', str(out), '--no-overlay'])
    assert result.exit_code == 2
    assert original.read_text() == 'previous'


def test_only_explicit_subgroups_retry_failed_cohorts():
    from juggletrack.arcs.local_cascade import recover_local_flights

    points = []
    for k, sign in enumerate([1, -1, 1, -1, -1, -1, -1, -1, 1, -1, 1, -1]):
        for d in flights(1):
            points.append(d.model_copy(update={
                't': d.t + k*.3, 'frame_idx': d.frame_idx + k*9,
                'x': d.x if sign > 0 else 1-d.x,
            }))
    assert recover_local_flights(points) == []
    subgroups = recover_local_flights(points, alternating_subgroups=True)
    assert [len(g.arcs) for g in subgroups] == [4, 5]
    for group in subgroups:
        directions = [a.bx > 0 for a in group.arcs]
        assert all(a != b for a, b in zip(directions, directions[1:]))
    # Successful original cohorts always win, with no duplicate subgroup pass.
    original = recover_local_flights(flights())
    assert recover_local_flights(flights(), alternating_subgroups=True) == original
    assert not recover_local_flights(flights(2, duplicate=True), alternating_subgroups=True)
    assert not recover_local_flights(flights(falling=True), alternating_subgroups=True)


def test_registered_runs_follow_automatic_recovery_and_errors_propagate(tmp_path, monkeypatch):
    from juggletrack.pipeline import color_recovery

    video, path, _ = diagram(tmp_path)
    profiles = [BallProfile.model_validate_json(path.read_bytes())]
    recovered = add_color_runs(SessionResult(), flights(), [(0, 3)], AnalyzeConfig())
    monkeypatch.setattr(color_recovery, 'supplement_color_runs', lambda *args: recovered)

    def forbidden(*args, **kwargs):
        pytest.fail('existing automatic run must skip explicit recovery')
    monkeypatch.setattr(color_recovery, 'supplement_registered_runs', forbidden)
    result = run_offline(video, [], recovery_profiles=profiles, recover_color_runs=True)
    assert result.session.runs == recovered.runs

    def unexpected(*args, **kwargs):
        raise RuntimeError('processing failure')
    monkeypatch.setattr(color_recovery, 'supplement_registered_runs', unexpected)
    with pytest.raises(RuntimeError, match='processing failure'):
        run_offline(video, [], recovery_profiles=profiles, recover_color_runs=False)


@pytest.mark.parametrize(("filename", "flags"), [
    ("analysis.json", []), ("patterns.json", ["--patterns"]),
    ("overlay.mp4", ["--overlay"]), ("detections.jsonl", ["--save-intermediates"]),
])
def test_output_cannot_replace_an_enrolled_profile(tmp_path, filename, flags):
    video, profile, empty = diagram(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    protected = out / filename
    original = profile.read_bytes()
    protected.write_bytes(original)
    result = CliRunner().invoke(app, [
        "analyze", str(video), "--detections", str(empty), "--no-overlay",
        "--out", str(out), "--recovery-profile", str(protected), *flags,
    ])
    assert result.exit_code == 2 and "overwrite" in result.output
    assert protected.read_bytes() == original


@pytest.mark.parametrize("motion", [False, True])
def test_enrolled_colors_cannot_restore_setup_runs(tmp_path, motion):
    video, profile, _ = diagram(tmp_path)
    profiles = [BallProfile.model_validate_json(profile.read_bytes())]
    selected = run_offline(video, [], recovery_profiles=profiles,
                           profile_motion_recovery=motion, from_s=2.)
    assert not selected.session.runs
    assert selected.session.meta["analysis_from_s"] == 2.


@pytest.mark.parametrize("motion", [False, True])
def test_enrolled_colors_cannot_restore_excluded_tail(tmp_path, motion):
    video, profile, _ = diagram(tmp_path)
    profiles = [BallProfile.model_validate_json(profile.read_bytes())]
    full = run_offline(video, [], recovery_profiles=profiles, profile_motion_recovery=motion)
    assert full.session.runs
    selected = run_offline(video, [], recovery_profiles=profiles,
                           profile_motion_recovery=motion, to_s=.5)
    assert not selected.session.runs
