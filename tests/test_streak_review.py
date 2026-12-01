import hashlib
import json

import cv2
import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.streak_review import StreakLabels


def test_real_entry_point_exports_native_pixels_and_validates_labels(tmp_path):
    video = tmp_path / 'tiny.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (48, 32))
    for value in (20, 80, 160):
        writer.write(np.full((32, 48, 3), value, dtype=np.uint8))
    writer.release()
    out = tmp_path / 'review'
    result = CliRunner().invoke(app, ['streak-review', str(video), '--out', str(out),
                                    '--frames', '1', '2', '--use', 'holdout'])
    assert result.exit_code == 0, result.output
    data = json.loads((out / 'manifest.json').read_text())
    assert data['source']['sha256'] == hashlib.sha256(video.read_bytes()).hexdigest()
    assert data['source']['width'] == 48 and data['source']['height'] == 32
    cap = cv2.VideoCapture(str(video))
    cap.read()
    _, native = cap.read()
    cap.release()
    np.testing.assert_array_equal(cv2.imread(str(out / data['frames'][0]['image'])), native)
    assert data['observations'] == []
    data.update(reviewer='test', review_method='synthetic', observations=[dict(
        frame_idx=1, state='airborne', extent_xyxy=[1, 2, 20, 25],
        support_endpoints_xy=[[5, 3], [10, 24]], uncertainty_px=3,
        confidence='approximate', note='Synthetic visible support, unordered')])
    assert StreakLabels.model_validate(data).use == 'holdout'
    data['observations'][0]['support_endpoints_xy'][0] = [47, 31]
    with pytest.raises(ValidationError, match='endpoint outside'):
        StreakLabels.model_validate(data)
    repeat = CliRunner().invoke(app, ['streak-review', str(video), '--out', str(out),
                                    '--frames', '1', '2'])
    assert repeat.exit_code != 0
    assert 'directory must be new' in repeat.output
    html = (out / 'index.html').read_text()
    assert '__MANIFEST__' not in html
    assert 'not_exposure_or_direction' in html
    assert 'naturalWidth' in html


def test_bad_ranges_do_not_create_package(tmp_path):
    from juggletrack.data.streak_review import export_streak_review
    for frames in [(-1, 2), (2, 1), (0, 200)]:
        with pytest.raises(ValueError):
            export_streak_review(tmp_path / 'missing.mp4', tmp_path / 'out', frames=frames)
    assert not (tmp_path / 'out').exists()


def test_samples_preserve_held_distractor_and_holdout_and_reject_changed_pixels(tmp_path):
    video = tmp_path / 'practice.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (48, 32))
    for value in (30, 160):
        writer.write(np.full((32, 48, 3), value, dtype=np.uint8))
    writer.release()
    runner = CliRunner()
    gallery = tmp_path/'gallery'
    assert runner.invoke(app, ['streak-review', str(video), '--out', str(gallery),
                               '--frames', '0', '1', '--use', 'holdout']).exit_code == 0
    labels = json.loads((gallery/'manifest.json').read_text())
    mark = dict(frame_idx=1, state='held', extent_xyxy=[1.5, 4, 6.2, 14],
                support_endpoints_xy=None, confidence='clear', note='visible ball', uncertainty_px=1)
    labels.update(reviewer='tester', review_method='synthetic', observations=[
        mark, dict(mark, state='distractor', extent_xyxy=[10, 5, 14, 10], note='sleeve')])
    saved = tmp_path/'marks.json'
    saved.write_text(json.dumps(labels))
    out = tmp_path/'samples'
    args = ['streak-samples', str(video), str(saved), '--out', str(out)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    report = json.loads((out/'manifest.json').read_text())
    assert report['use'] == 'holdout'
    assert [r['state'] for r in report['samples']] == ['held', 'distractor']
    r = report['samples'][0]
    assert r['crop_xyxy'] == [1, 4, 7, 14] and r['source_pts_s'] == pytest.approx(.1)
    native = cv2.imread(str(gallery/labels['frames'][1]['image']))
    np.testing.assert_array_equal(cv2.imread(str(out/r['image'])), native[4:14, 1:7])
    labels['frames'][0]['image_sha256'] = '0' * 64
    saved.write_text(json.dumps(labels))
    failed = tmp_path/'bad'
    result = runner.invoke(app, args[:-1]+[str(failed)])
    assert result.exit_code == 2 and 'frame pixels differ' in result.output
    assert not failed.exists()
