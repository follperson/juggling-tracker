import hashlib
import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.live_catch_review import export_live_catch_review
from juggletrack.video.reader import VideoReader
from tests.helpers import write_test_video
from tests.test_source_review import known_pts


def inputs(tmp_path, monkeypatch):
    video = tmp_path / 'raw.mp4'
    write_test_video(video, n_frames=6, fps=10, size=(80, 60))
    known_pts(monkeypatch, [2, 2.04, 2.09, 2.17, 2.21, 2.32])
    event = dict(estimated_event_t=.09, x=.5, hand_line_y=.6,
                 fit=dict(id=8, t_start=.04, t_end=.17, ay=1, by=0, cy=.4,
                          bx=0, cx=.5, n_points=3, rmse=.01),
                 frame_idx=4, state_t=.21, source_pts_s=2.21,
                 phase='feed', clock_mode='file_pts')
    data = dict(catch_events=dict(schema_version=1, source=str(video),
                 source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                 config={'cadence_frames': 3}, confirmations=[event]))
    ledger = tmp_path / 'live_session.json'
    ledger.write_text(json.dumps(data))
    return video, ledger, data, event


def test_native_vfr_window_plus_actual_issue_preserves_pixels(tmp_path, monkeypatch):
    video, ledger, _, _ = inputs(tmp_path, monkeypatch)
    report = export_live_catch_review(video, ledger, tmp_path/'review', catch_index=1,
                                      before=.01, after=.01)
    assert [r['frame_idx'] for r in report['frames']] == [2, 4]
    assert report['issue_source_t'] == pytest.approx(.21)
    assert report['confirmation_delay_s'] == pytest.approx(.12)
    assert report['frames'][0]['selected_arc_center'] == dict(x=.5, y=.4025)
    assert report['frames'][1]['selected_arc_center'] is None
    assert report['frames'][1]['is_issue_frame']
    with VideoReader(video) as reader:
        originals = {idx: frame for idx, _, frame in reader.frames()}
    for row in report['frames']:
        assert np.array_equal(cv2.imread(str(tmp_path/'review'/row['image'])),
                              originals[row['frame_idx']])
    assert report['ledger_sha256'] == hashlib.sha256(ledger.read_bytes()).hexdigest()
    page = (tmp_path/'review/index.html').read_text()
    assert 'ACTUAL ISSUE FRAME' in page and 'never extrapolated' in page
    assert (tmp_path/'review/source-review.html').is_file()


def test_finalize_early_stop_uses_processed_frame_not_eof_or_future(tmp_path, monkeypatch):
    video, ledger, data, event = inputs(tmp_path, monkeypatch)
    event['phase'] = 'finalize'  # Frame4 is legitimate last processed, not source EOF5.
    ledger.write_text(json.dumps(data))
    report = export_live_catch_review(video, ledger, tmp_path/'final', catch_index=1,
                                      around='issue', before=0, after=0)
    assert [r['frame_idx'] for r in report['frames']] == [4]
    assert report['review_target_t'] == pytest.approx(.21)
    page = (tmp_path/'final/index.html').read_text()
    assert 'never issued in the live HUD' in page
    assert 'LAST PROCESSED FRAME' in page
    assert 'last processed source frame' in page
    assert 'ACTUAL ISSUE FRAME' not in page
    assert 'actual issue source frame' not in page
    assert 'estimated contact offset' in page
    event['state_t'] = 8.21
    ledger.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='state time'):
        export_live_catch_review(video, ledger, tmp_path/'bad-final', catch_index=1)


@pytest.mark.parametrize(('field', 'value', 'match'), [
    ('source_pts_s', 2.17, 'source PTS'),
    ('state_t', .17, 'state time'),
    ('frame_idx', 6, 'outside native'),
    ('frame_idx', True, 'native frame'),
    ('clock_mode', 'monotonic', 'file clocks'),
    ('estimated_event_t', float('nan'), 'finite'),
    ('x', 2, 'normalized'),
    ('fit', None, 'fitted arc'),
])
def test_reject_bad_native_positions_before_output(tmp_path, monkeypatch, field, value, match):
    video, ledger, data, event = inputs(tmp_path, monkeypatch)
    event[field] = value
    ledger.write_text(json.dumps(data))
    out = tmp_path/'rejected'
    with pytest.raises(ValueError, match=match):
        export_live_catch_review(video, ledger, out, catch_index=1)
    assert not out.exists()


def test_source_binding_indices_cap_and_existing_output(tmp_path, monkeypatch):
    video, ledger, data, _ = inputs(tmp_path, monkeypatch)
    for index in (0, True, 2):
        with pytest.raises(ValueError):
            export_live_catch_review(video, ledger, tmp_path/'bad-index', catch_index=index)
    with pytest.raises(ValueError, match='max_frames'):
        export_live_catch_review(video, ledger, tmp_path/'cap', catch_index=1,
                                 before=.01, after=.01, max_frames=1)
    assert not (tmp_path/'cap').exists()
    existing = tmp_path/'existing'
    existing.mkdir()
    (existing/'keep').write_text('preserve')
    with pytest.raises(FileExistsError):
        export_live_catch_review(video, ledger, existing, catch_index=1)
    assert (existing/'keep').read_text() == 'preserve'
    data['catch_events']['source_sha256'] = '0' * 64
    ledger.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='source SHA256'):
        export_live_catch_review(video, ledger, tmp_path/'bad-hash', catch_index=1)


def test_cli_uses_one_based_confirmation(tmp_path, monkeypatch):
    video, ledger, _, _ = inputs(tmp_path, monkeypatch)
    result = CliRunner().invoke(app, ['live-catch-review', str(video), str(ledger),
        '--catch-index', '1', '--around', 'issue', '--before', '0', '--after', '0',
        '--out', str(tmp_path/'cli')])
    assert result.exit_code == 0, result.output
    assert '1 native frames for live catch 1' in result.output
