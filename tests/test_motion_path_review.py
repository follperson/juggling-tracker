"""Exercise the public review against original pixels and complete-file proposal rows."""
import hashlib
import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.detect.temporal import temporal_report


@pytest.fixture
def scene(tmp_path):
    path = tmp_path/'flight.avi'
    rng = np.random.default_rng(42)
    gray = rng.integers(80, 150, size=(240, 320), dtype=np.uint8)
    bg = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'FFV1'), 25, (320, 240))
    assert writer.isOpened()
    for i in range(24):
        img = bg.copy()
        cv2.circle(img, (40+7*i, 110+(i-10)**2//9), 5, (240, 240, 240), -1)
        writer.write(img)
    writer.release()
    return path


def inspect(video, out, *options, first=7):
    return CliRunner().invoke(app, list(map(str, [
        'balls', 'inspect-motion-paths', video, '--first-frame', first, '--out', out, *options])))


def test_five_native_rows_clocks_indices_camera_comparison_and_through(scene, tmp_path):
    out = tmp_path/'free'
    result = inspect(scene, out)
    assert result.exit_code == 0, result.output
    report = json.loads((out/'report.json').read_text())
    bank = temporal_report(scene, occupancy_context=True)
    assert report['source_sha256'] == bank['source']['sha256'] == hashlib.sha256(scene.read_bytes()).hexdigest()
    assert report['occupancy_recipe_sha256'] == bank['recipe_sha256']
    assert report['temporal_implementation_sha256'] == bank['implementation_sha256']
    assert (report['first_frame'], report['last_frame'], report['available_frame']) == (7, 11, 16)
    assert report['delay_from_start_s'] == pytest.approx(9/25)
    assert report['delay_from_end_s'] == pytest.approx(5/25)
    source = json.loads((out/report['source_manifest']).read_text())
    assert [f['frame_idx'] for f in source['frames']] == list(range(2,17))
    for row, expected in zip(report['frames'], bank['frames'][7:12], strict=True):
        assert row['candidates'] == expected['candidates']
        assert row['observed_t'] == pytest.approx(expected['observed_t'])
        assert row['available_t'] == pytest.approx(expected['available_t'])
        assert hashlib.sha256((out/row['image']).read_bytes()).hexdigest() == row['image_sha256']
    for search in (report['search'], report['fixed_camera_search']):
        assert search['status'] == 'REVIEW_ONLY' and search['anchor'] is None
        assert search['available_t'] == report['available_t']
        for row, index, point in zip(report['frames'], search['paths'][0]['component_indices'],
                                     search['paths'][0]['raw_points_px'], strict=True):
            c = row['candidates'][index]
            assert point == [c['x_px'], c['y_px']]
    assert len(report['search']['camera_steps']) == 4
    assert report['fixed_camera_search']['camera_steps'] == []
    component = report['fixed_camera_search']['paths'][0]['component_indices'][2]
    pin_dir = tmp_path/'pin'
    assert inspect(scene, pin_dir, '--fixed-camera', '--through', 9, component).exit_code == 0
    pinned = json.loads((pin_dir/'report.json').read_text())
    assert pinned['through_source_component'] == [9, component]
    assert 'fixed_camera_search' not in pinned
    assert pinned['search']['anchor']['row_offset'] == 2
    assert pinned['search']['paths'] and all(path['component_indices'][2] == component
                                             for path in pinned['search']['paths'])
    previous_bytes = (out/'report.json').read_bytes()
    assert inspect(scene, out).exit_code != 0
    assert (out/'report.json').read_bytes() == previous_bytes


@pytest.mark.parametrize('first,options', [(4, []), (15, []), (7, ['--through', 6, 0]),
                                          (7, ['--through', 7, 9999]), (7, ['--through', 7, -1])])
def test_incomplete_context_or_invalid_anchor_leaves_no_output(scene, tmp_path, first, options):
    out = tmp_path/'invalid'
    assert inspect(scene, out, *options, first=first).exit_code != 0
    assert not out.exists()


def test_camera_abstention_keeps_source_and_explicit_independent_fixed_mode(tmp_path):
    path = tmp_path/'blank.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'FFV1'), 24, (200,160))
    for _ in range(16):
        writer.write(np.full((160,200,3), 127, np.uint8))
    writer.release()
    out = tmp_path/'blank'
    assert inspect(path, out, first=5).exit_code == 0
    r = json.loads((out/'report.json').read_text())
    assert r['search']['status'] == 'ABSTAIN_UNRELIABLE_CAMERA'
    assert r['fixed_camera_search']['status'] == 'NO_COMPLETE_PATHS'
    assert len(r['frames']) == 5 and all((out/f['image']).exists() for f in r['frames'])
