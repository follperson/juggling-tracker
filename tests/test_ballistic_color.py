"""Independent pixel controls for the optional low-rate apex witness."""
import cv2
import numpy as np
import pytest

from juggletrack.detect.ballistic_color import ballistic_color_proposals
from juggletrack.detect.registered import BallProfile, registered_proposals


def profile():
    return BallProfile(hue=60., saturation_min=100., value_min=25., radius_fraction=5/120)


def frames(kind='released', pair=False):
    for i in range(11):
        image = np.full((120, 200, 3), (0, 70, 0), np.uint8)
        y = 15+3*(i-5)**2 if kind == 'released' else 55+(i if kind == 'carried' else 0)
        cv2.circle(image, (40+i, y), 5, (0, 180, 0), -1)
        if pair:
            cv2.circle(image, (150-i, y), 5, (0, 180, 0), -1)
        yield i, i/15, image


def test_native_15fps_ballistic_apex_on_same_hue_background():
    source = list(frames())
    assert not list(registered_proposals(iter(source), [profile()]))
    points = list(ballistic_color_proposals(iter(source), [profile()]))
    assert len(points) >= 5
    assert {4, 5, 6} <= {d.frame_idx for d in points}
    for d in points:
        assert d.t == pytest.approx(d.frame_idx/15)
        assert d.x*200 == pytest.approx(40+d.frame_idx, abs=1)
        # Symmetric differencing can retain a neighboring exposure crescent at
        # a slow apex; this proposal path is not a sub-radius localizer.
        assert d.y*120 == pytest.approx(15+3*(d.frame_idx-5)**2, abs=7)


def test_simultaneously_released_pair_retains_both_identities():
    points = list(ballistic_color_proposals(frames(pair=True), [profile()]))
    for index in [4, 5, 6]:
        assert len([d for d in points if d.frame_idx == index]) == 2


@pytest.mark.parametrize('kind', ['held', 'carried'])
def test_held_green_and_linear_carried_prop_do_not_establish_apex(kind):
    assert not list(ballistic_color_proposals(frames(kind), [profile()]))


def test_repeated_pixels_and_static_background_abstain():
    source = list(frames())
    still = source[5][2]
    assert not list(ballistic_color_proposals(((i, i/15, still) for i in range(20)), [profile()]))


@pytest.mark.parametrize('discontinuity', ['index', 'pts'])
def test_apex_witness_does_not_cross_source_discontinuity(discontinuity):
    source = list(frames())
    source = [(i+(100 if i >= 5 and discontinuity == 'index' else 0),
               t+(1 if i >= 5 and discontinuity == 'pts' else 0), image)
              for i, t, image in source]
    assert not list(ballistic_color_proposals(iter(source), [profile()]))


def test_rejects_nonincreasing_source_clock():
    source = list(frames())
    source[5] = (5, source[4][1], source[5][2])
    with pytest.raises(ValueError, match='PTS'):
        list(ballistic_color_proposals(iter(source), [profile()]))


def test_cli_opt_in_matches_api_and_preserves_default(tmp_path):
    from typer.testing import CliRunner
    from juggletrack.cli import app
    from juggletrack.pipeline.offline import load_detections_jsonl
    from juggletrack.video.reader import VideoReader

    source = tmp_path/'source.mp4'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 15., (200, 120))
    assert writer.isOpened()
    for _, _, image in frames():
        writer.write(image)
    writer.release()
    saved_profile = tmp_path/'green.json'
    saved_profile.write_text(profile().model_dump_json())
    for name, options, method in [('default', [], registered_proposals),
                                  ('apex', ['--ballistic-apex'], ballistic_color_proposals)]:
        output = tmp_path/f'{name}.jsonl'
        result = CliRunner().invoke(app, ['balls', 'propose', str(source), '--profile',
                                        str(saved_profile), '--out', str(output), *options])
        assert result.exit_code == 0, result.output
        with VideoReader(source) as reader:
            expected = list(method(reader.frames(), [profile()]))
        assert load_detections_jsonl(output) == expected
        if name == 'apex':
            assert len(expected) >= 5


def test_cli_rejects_incompatible_merge_before_writing(tmp_path):
    from typer.testing import CliRunner
    from juggletrack.cli import app

    source, saved_profile, output = [tmp_path/n for n in ['source.mp4', 'green.json', 'out']]
    source.touch()
    saved_profile.write_text(profile().model_dump_json())
    output.write_text('previous')
    result = CliRunner().invoke(app, ['balls', 'propose', str(source), '--profile',
                                    str(saved_profile), '--out', str(output),
                                    '--ballistic-apex', '--merge-overlapping-profiles'])
    assert result.exit_code == 2
    assert 'cannot combine' in result.output
    assert output.read_text() == 'previous'


@pytest.mark.parametrize('source_name', ['video', 'profile', 'marks'])
@pytest.mark.parametrize('alias', ['direct', 'symlink', 'hardlink'])
def test_audit_refuses_to_overwrite_any_input(tmp_path, monkeypatch, source_name, alias):
    import importlib.util
    from pathlib import Path
    import sys

    path = Path(__file__).resolve().parents[1]/'scripts/audit_ballistic_color.py'
    spec = importlib.util.spec_from_file_location('audit_ballistic_color', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    inputs = {name: tmp_path/name for name in ['video', 'profile', 'marks']}
    for source in inputs.values():
        source.write_text('original input')
    target = inputs[source_name]
    output = target if alias == 'direct' else tmp_path/'alias'
    if alias == 'symlink':
        output.symlink_to(target)
    elif alias == 'hardlink':
        import os
        os.link(target, output)
    monkeypatch.setattr(sys, 'argv', ['audit', str(inputs['video']), '--profile',
                                    str(inputs['profile']), '--marks', str(inputs['marks']),
                                    '--out', str(output)])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
    assert all(source.read_text() == 'original input' for source in inputs.values())


def test_shared_identity_in_two_accepted_paths_abstains():
    from juggletrack.detect.ballistic_color import _witnesses
    from juggletrack.detect.registered import _Candidate
    from juggletrack.types import Detection

    def candidate(i, offset=0.):
        return _Candidate(Detection(frame_idx=i, t=i/15, x=(30+i)/200,
                                    y=(15+3*(i-2)**2+offset)/120,
                                    w=10/200, h=10/120, confidence=1.),
                          radius=5., moving=True, profile_id=0)
    window = [[candidate(i)] for i in range(5)]
    assert len(_witnesses(window, 200, 120)) == 1
    window[2].append(candidate(2, .1))
    assert _witnesses(window, 200, 120) == []
