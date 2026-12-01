"""Controlled pixel-motion witnesses, including touching backgrounds and abstentions."""
import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.detect.profile_motion import profile_motion_proposals
from juggletrack.detect.registered import BallProfile
from tests.helpers import cli_words


def frames(*, moving=True, falling=False, scale=1, discontinuity=False):
    # Same-hue backdrop touches the ball; differencing must isolate the moving disk.
    for i in range(15):
        image = np.zeros((120*scale, 160*scale, 3), np.uint8)
        cv2.rectangle(image, (20*scale, 20*scale), (140*scale, 100*scale), (0, 0, 90), -1)
        x, y = (35+5*i if moving else 70), (35+i if falling else 60)
        cv2.circle(image, (x*scale, y*scale), 7*scale, (0, 0, 220), -1)
        yield i+(100 if discontinuity else 0)*int(i >= 7), i/30, image


def profile():
    return BallProfile(hue=0., saturation_min=100., value_min=40., radius_fraction=7/120)


@pytest.mark.parametrize('scale', [1, 2])
def test_touching_background_keeps_observed_centers_and_source_pts(scale):
    points = list(profile_motion_proposals(frames(scale=scale), [profile()]))
    assert len(points) >= 8
    for point in points:
        assert point.t == pytest.approx(point.frame_idx/30)
        assert point.x*160 == pytest.approx(35+5*point.frame_idx, abs=1)
        assert point.y*120 == pytest.approx(60, abs=1)


def test_repeated_source_frames_have_no_motion_observations():
    assert not list(profile_motion_proposals(frames(moving=False), [profile()]))


def test_no_witness_crosses_decoded_index_discontinuity():
    points = list(profile_motion_proposals(frames(discontinuity=True), [profile()]))
    assert all(point.frame_idx not in [107, 108] for point in points)
    assert {4}.issubset({point.frame_idx for point in points})


def test_invalid_clock_rejected():
    data = list(frames())
    data[5] = (5, data[4][1], data[5][2])
    with pytest.raises(ValueError, match='PTS'):
        list(profile_motion_proposals(data, [profile()]))


def test_public_option_requires_explicit_enrollment(tmp_path):
    from tests.test_registered_recovery import diagram
    video, _, empty = diagram(tmp_path)
    result = CliRunner().invoke(app, ['analyze', str(video), '--detections', str(empty),
        '--no-overlay', '--profile-motion-recovery', '--out', str(tmp_path/'out')])
    assert result.exit_code == 2
    assert 'requires --recovery-profile' in cli_words(result.output)


def test_public_option_recovers_flights_against_an_enrolled_color_backdrop(tmp_path):
    from juggletrack.events.catches import reported_catches
    from juggletrack.types import SessionResult
    from tests.test_registered_recovery import diagram

    video, path, empty = diagram(tmp_path, background=(0, 0, 120))
    args = ['analyze', str(video), '--detections', str(empty), '--no-overlay',
            '--recovery-profile', str(path)]
    for label, extra in [('color', []), ('motion', ['--profile-motion-recovery'])]:
        result = CliRunner().invoke(app, [*args, *extra, '--out', str(tmp_path/label)])
        assert result.exit_code == 0, result.output

    def catches(label):
        session = SessionResult.model_validate_json((tmp_path/label/'analysis.json').read_bytes())
        return reported_catches(session)

    assert catches('color') == []
    events = catches('motion')
    # The fixture alternates six flights, starting every 300 ms and lasting 500 ms.
    assert [event.t for event in events] == pytest.approx([.5 + .3*i for i in range(6)], abs=.08)
    assert [event.x for event in events] == pytest.approx([.60, .40]*3, abs=.04)


@pytest.mark.parametrize('falling', [False, True])
def test_public_option_retains_valid_runs_and_rejects_falling_only(tmp_path, falling):
    import json
    from tests.test_registered_recovery import diagram
    video, path, empty = diagram(tmp_path, falling=falling)
    result = CliRunner().invoke(app, ['analyze', str(video), '--detections', str(empty),
        '--no-overlay', '--recovery-profile', str(path), '--profile-motion-recovery',
        '--out', str(tmp_path/'out')])
    assert result.exit_code == 0, result.output
    session = json.loads((tmp_path/'out/analysis.json').read_text())
    assert session['meta']['profile_motion_recovery'] == 1.
    assert bool(session['runs']) is not falling
    assert not session['drops']


def test_invalid_programmatic_option_rejected_before_source_access(tmp_path):
    from juggletrack.pipeline.offline import run_offline
    with pytest.raises(ValueError, match='requires explicit recovery profiles'):
        run_offline(tmp_path/'does-not-exist.mp4', [], profile_motion_recovery=True)
    with pytest.raises(ValueError, match='list of BallProfile'):
        run_offline(tmp_path/'does-not-exist.mp4', [], recovery_profiles=[object()])
    with pytest.raises(ValueError, match='must be a boolean'):
        run_offline(tmp_path/'does-not-exist.mp4', [], profile_motion_recovery=1)


def test_two_recovery_passes_accumulate_metadata():
    from juggletrack.analyze import AnalyzeConfig
    from juggletrack.pipeline.color_recovery import add_color_runs
    from juggletrack.types import SessionResult
    from tests.test_local_cascade import flights
    first = add_color_runs(SessionResult(), flights(), [(0, 3)], AnalyzeConfig())
    later = [p.model_copy(update={'t': p.t+5, 'frame_idx': p.frame_idx+150}) for p in flights()]
    both = add_color_runs(first, later, [(5, 8)], AnalyzeConfig())
    assert len(both.runs) == 2
    assert both.meta['color_recovered_runs'] == 2
    assert both.meta['color_recovered_catches'] == sum(run.catches for run in both.runs)
    assert all(arc in both.arcs for arc in first.arcs)


def test_temporal_merge_resolves_repeated_echo_without_collapsing_two_balls():
    from juggletrack.detect.profile_motion import merge_profile_motion, merge_profile_motion_temporal
    from juggletrack.types import Detection

    enrolled = BallProfile(hue=0., saturation_min=100., value_min=40., radius_fraction=.1)

    def point(frame, x):
        return Detection(frame_idx=frame, t=frame/30, x=x/100, y=.5,
                         w=.2, h=.2, confidence=1.)

    colors = [point(f, x+f) for f in range(3) for x in [30, 60]]
    motion = [point(f, x+f+6) for f in range(3) for x in [30, 60]]
    # Six-pixel echoes exceed the unchanged five-pixel legacy bound. Repeated
    # unique identities leave two genuine balls per frame, with original centers.
    assert len(merge_profile_motion(colors, motion, [enrolled], 100, 100)) == 12
    assert merge_profile_motion_temporal(colors, motion, [enrolled], 100, 100) == colors
    # Two nearby registered balls both explain one motion center. Never choose
    # one to suppress solely because it is first in the list or nearest.
    close = [point(f, x+f) for f in range(3) for x in [30, 42]]
    ambiguous = [point(f, 36+f) for f in range(3)]
    assert len(merge_profile_motion_temporal(close, ambiguous, [enrolled], 100, 100)) == 9


def test_temporal_merge_requires_contiguous_three_frame_identity():
    from juggletrack.detect.profile_motion import merge_profile_motion_temporal
    from juggletrack.types import Detection

    enrolled = BallProfile(hue=0., saturation_min=100., value_min=40., radius_fraction=.1)

    def point(frame, x):
        return Detection(frame_idx=frame, t=frame/30, x=x/100, y=.5,
                         w=.2, h=.2, confidence=1.)

    for indices in [[0, 1], [0, 1, 3]]:
        colors = [point(f, 30+f) for f in indices]
        motion = [point(f, 36+f) for f in indices]
        assert len(merge_profile_motion_temporal(colors, motion, [enrolled], 100, 100)) == 2*len(indices)
