import hashlib
import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.drop_audit import export_drop_audit
from juggletrack.video.reader import VideoReader
from tests.helpers import write_test_video
from tests.test_source_review import known_pts


def inputs(tmp_path, monkeypatch):
    video = tmp_path/'raw.mp4'
    write_test_video(video, n_frames=6, fps=10, size=(80, 60))
    known_pts(monkeypatch, [2, 2.04, 2.09, 2.17, 2.21, 2.32])
    detections = tmp_path/'raw.jsonl'
    detections.write_text(json.dumps(dict(frame_idx=2, t=.09, x=.5, y=.5,
                                          w=.2, h=.2, confidence=.01))+'\n')
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    analysis = tmp_path/'analysis.json'
    analysis.write_text(json.dumps(dict(schema_version='1.0', runs=[], catches=[],
        hand_line_y=.5, drops=[dict(t=.17, x=.5, arc_id=7, signals=['floor_descent'])],
        arcs=[dict(id=7, t_start=.09, t_end=.17, ay=1, by=0, cy=.5,
                   bx=0, cx=.5, n_points=3, rmse=0)],
        meta=dict(width=80, height=60, detector_binding_version=1,
                  detector_source_sha256=sha(video), detector_detections_sha256=sha(detections),
                  detector_detections_filename=detections.name))))
    return video, analysis, detections


def test_vfr_offset_span_no_boxes_and_native_images(tmp_path, monkeypatch):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    out = tmp_path/'audit'
    report = export_drop_audit(video, analysis, raw, out, drop_index=0, frames=(1, 4))
    assert report['source_pts_offset_s'] == 2
    assert [r['source_pts_s'] for r in report['frames']] == pytest.approx([2.04, 2.09, 2.17, 2.21])
    assert [r['raw_box_count'] for r in report['frames']] == [0, 1, 0, 0]
    assert report['frames'][1]['raw_boxes'][0]['confidence'] == .01
    assert [r['selected_arc_center'] is not None for r in report['frames']] == [False, True, True, False]
    with VideoReader(video) as reader:
        originals = dict((idx, f) for idx, _, f in reader.frames())
    for row in report['frames']:
        image = cv2.imread(str(out/row['image']))
        assert np.array_equal(image, originals[row['frame_idx']])
        assert row['frame_rgb_sha256'] == hashlib.sha256(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB).tobytes()).hexdigest()
    page = (out/'index.html').read_text()
    assert 'NO RAW BOXES' in page and 'never extrapolated' in page
    assert 'id="marks"' in page and (out/'source-review.html').exists()
    assert report['analysis_sha256'] == hashlib.sha256(analysis.read_bytes()).hexdigest()
    assert report['detections_sha256'] == hashlib.sha256(raw.read_bytes()).hexdigest()


def test_provisional_episode_uses_first_issue_and_adds_issue_outside_slice(tmp_path, monkeypatch):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    timeline = tmp_path/'timeline.json'
    source_sha = hashlib.sha256(video.read_bytes()).hexdigest()
    detections_sha = hashlib.sha256(raw.read_bytes()).hexdigest()
    timeline.write_text(json.dumps({
        'schema_version': 1, 'source': str(video),
        'event_clock': 'source_seconds_zero_at_first_frame',
        'source_sha256': source_sha, 'detections_sha256': detections_sha,
        'detections_path': str(raw), 'detector_source_binding': 'verified_detector_source',
        'clock_segments': [dict(clock_mode='file_pts', frame_idx=0, source_pts_s=0)],
        'provisional': {'episodes': [dict(id=9, status='retract', started_t=.17,
            observations=2, first={'estimated_event_t': .1}, latest={'estimated_event_t': .1})],
            'transitions': [
                dict(episode_id=9, action='start', phase='feed', frame_idx=2,
                     source_pts_s=2.09, state_t=.09, clock_mode='file_pts',
                     candidate=dict(local_arc_id=22, support=dict(t_start=.01, t_end=.09,
                         ay=1, by=0, cy=.5, bx=0, cx=.5, n_points=3, rmse=0))),
                dict(episode_id=9, action='retract', phase='feed', frame_idx=4,
                     source_pts_s=2.21, state_t=.21, clock_mode='file_pts')
            ]}}))
    video = video.rename(tmp_path/'relocated.mp4')
    out = tmp_path/'provisional'
    report = export_drop_audit(video, analysis, raw, out, frames=(4, 5),
                               provisional_timeline=timeline, provisional_episode=9)
    assert [r['frame_idx'] for r in report['frames']] == [2, 4, 5]
    issue = next(r for r in report['frames'] if r['frame_idx'] == 2)
    assert issue['source_pts_s'] == pytest.approx(2.09)
    assert report['nearest_frame_idx'] == 5
    assert '3 selected frames' in (out/'source-review.html').read_text()
    assert issue['selected_arc_center'] is not None
    assert report['selected_arc']['id'] == 22
    assert report['lifecycle_status'] == 'retract'
    assert report['closure_time'] == .21
    assert 'no claim of actual retention' in (out/'index.html').read_text()


def test_provisional_episode_rejects_unbound_or_wrong_clock(tmp_path, monkeypatch):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    timeline = tmp_path/'timeline.json'
    timeline.write_text(json.dumps({'schema_version': 1, 'provisional': {},
                                    'source_sha256': hashlib.sha256(video.read_bytes()).hexdigest(),
                                    'detections_sha256': hashlib.sha256(raw.read_bytes()).hexdigest(),
                                    'detections_path': str(raw),
                                    'detector_source_binding': 'verified_detector_source',
                                    'source': str(video),
                                    'event_clock': 'relative_monotonic_seconds_zero_at_first_frame',
                                    'clock_segments': [dict(clock_mode='monotonic')]}))
    out = tmp_path/'bad-provisional'
    with pytest.raises(ValueError, match='source file clock'):
        export_drop_audit(video, analysis, raw, out, frames=(1, 4),
                          provisional_timeline=timeline, provisional_episode=1)
    assert not out.exists()


@pytest.mark.parametrize(('status', 'phase'), [('confirm', 'finalize'), ('expire', 'finalize')])
def test_provisional_episode_accepts_terminal_lifecycle_states(tmp_path, monkeypatch, status, phase):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    timeline = tmp_path/'terminal.json'
    timeline.write_text(json.dumps({
        'schema_version': 1, 'source': str(video),
        'event_clock': 'source_seconds_zero_at_first_frame',
        'source_sha256': hashlib.sha256(video.read_bytes()).hexdigest(),
        'detections_sha256': hashlib.sha256(raw.read_bytes()).hexdigest(),
        'detector_source_binding': 'verified_detector_source',
        'clock_segments': [dict(clock_mode='file_pts')],
        'provisional': {'episodes': [dict(id=2, status=status)], 'transitions': [
            dict(episode_id=2, action='start', phase='feed', frame_idx=2,
                 source_pts_s=2.09, state_t=.09, clock_mode='file_pts',
                 candidate=dict(local_arc_id=5, support=dict(t_start=.01, t_end=.09,
                     ay=1, by=0, cy=.5, bx=0, cx=.5, n_points=3, rmse=0))),
            dict(episode_id=2, action=status, phase=phase, frame_idx=4,
                 source_pts_s=2.21, state_t=.21, clock_mode='file_pts',
                 finalized_only=status == 'confirm')
        ]}}))
    report = export_drop_audit(video, None, raw, tmp_path/status, frames=(1, 4),
                               provisional_timeline=timeline, provisional_episode=2)
    assert report['lifecycle_status'] == status
    assert report['provisional_closure']['phase'] == phase
    if status == 'confirm':
        assert 'finalized-only; never in HUD' in (tmp_path/status/'index.html').read_text()


def test_cli_and_existing_output_input_protection(tmp_path, monkeypatch):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    out = tmp_path/'cli'
    args = ['drop-audit', str(video), str(analysis), str(raw), '--drop-index', '0',
            '--frames', '1', '4', '--out', str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    before = (out/'manifest.json').read_bytes()
    assert CliRunner().invoke(app, args).exit_code != 0
    assert (out/'manifest.json').read_bytes() == before
    saved = analysis.read_bytes()
    with pytest.raises(FileExistsError):
        export_drop_audit(video, analysis, raw, analysis, drop_index=0, frames=(1, 4))
    assert analysis.read_bytes() == saved


@pytest.mark.parametrize('change', ['hash', 'clock', 'dimensions', 'drop'])
def test_mismatches_leave_no_output(tmp_path, monkeypatch, change):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    d = json.loads(analysis.read_text())
    drop_index = 0
    if change == 'hash':
        d['meta']['detector_source_sha256'] = 'a'*64
    elif change == 'clock':
        row = json.loads(raw.read_text())
        row['t'] = .1
        raw.write_text(json.dumps(row)+'\n')
        d['meta']['detector_detections_sha256'] = hashlib.sha256(raw.read_bytes()).hexdigest()
    elif change == 'dimensions':
        d['meta']['width'] = 81
    else:
        drop_index = 1
    analysis.write_text(json.dumps(d))
    out = tmp_path/'bad'
    with pytest.raises(ValueError):
        export_drop_audit(video, analysis, raw, out, drop_index=drop_index, frames=(1, 4))
    assert not out.exists()


def test_source_replacement_before_export_rejected_and_only_new_output_cleaned(tmp_path, monkeypatch):
    from juggletrack.data import drop_audit

    video, analysis, raw = inputs(tmp_path, monkeypatch)
    replacement = tmp_path/'replacement.mp4'
    write_test_video(replacement, n_frames=6, fps=12, size=(80, 60))
    export = drop_audit.export_source_review

    def replace_source(*args, **kwargs):
        video.write_bytes(replacement.read_bytes())
        return export(*args, **kwargs)

    monkeypatch.setattr(drop_audit, 'export_source_review', replace_source)
    out = tmp_path/'changed-source'
    analysis_bytes, raw_bytes = analysis.read_bytes(), raw.read_bytes()
    with pytest.raises(ValueError, match='does not match content binding'):
        export_drop_audit(video, analysis, raw, out, drop_index=0, frames=(1, 4))
    assert not out.exists()
    assert analysis.read_bytes() == analysis_bytes and raw.read_bytes() == raw_bytes


@pytest.mark.parametrize(('field', 'value'), [('confidence', -0.1), ('confidence', 1.1),
                                            ('w', 1.01), ('h', -0.01), ('h', 1.01),
                                            ('confidence', float('inf'))])
def test_raw_normalized_bounds_and_shared_parser(tmp_path, monkeypatch, field, value):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    row = json.loads(raw.read_text())
    row[field] = value
    raw.write_text(json.dumps(row)+'\n')
    d = json.loads(analysis.read_text())
    d['meta']['detector_detections_sha256'] = hashlib.sha256(raw.read_bytes()).hexdigest()
    analysis.write_text(json.dumps(d))
    out = tmp_path/'invalid-raw'
    with pytest.raises(ValueError, match='normalized|not finite'):
        export_drop_audit(video, analysis, raw, out, drop_index=0, frames=(1, 4))
    assert not out.exists()


@pytest.mark.parametrize(('start', 'end'), [(.2, .1), (-.1, .1), (.1, float('nan'))])
def test_arc_span_must_be_finite_ordered_and_nonnegative(tmp_path, monkeypatch, start, end):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    d = json.loads(analysis.read_text())
    d['arcs'][0].update(t_start=start, t_end=end)
    analysis.write_text(json.dumps(d))
    out = tmp_path/'invalid-arc'
    with pytest.raises(ValueError, match='span|finite'):
        export_drop_audit(video, analysis, raw, out, drop_index=0, frames=(1, 4))
    assert not out.exists()


def test_existing_symlink_output_is_never_removed(tmp_path, monkeypatch):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    existing = tmp_path/'existing'
    existing.mkdir()
    marker = existing/'keep.txt'
    marker.write_text('keep')
    out = tmp_path/'link'
    out.symlink_to(existing, target_is_directory=True)
    with pytest.raises(FileExistsError):
        export_drop_audit(video, analysis, raw, out, drop_index=0, frames=(1, 4))
    assert out.is_symlink() and marker.read_text() == 'keep'


@pytest.mark.parametrize('empty_stream', [False, True])
def test_interval_zero_drop_analysis_and_proposal_coverage(tmp_path, monkeypatch, empty_stream):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    data = json.loads(analysis.read_text())
    data['drops'] = []
    data['arcs'] = []  # No engine hypothesis is needed to review a missed loss.
    if empty_stream:
        raw.write_text('')
        data['meta']['detector_detections_sha256'] = hashlib.sha256(raw.read_bytes()).hexdigest()
    analysis.write_text(json.dumps(data))
    out = tmp_path/'interval'
    report = export_drop_audit(video, analysis, raw, out, interval=True, frames=(1, 4))
    assert report['kind'] == 'interval_native_source_audit'
    assert report['selected_arc'] is None and report['recorded_drop'] is None
    assert report['interval_recorded_drops'] == []
    assert report['interval_recorded_drop_count'] == 0
    summary = report['interval_summary']
    assert summary['evidence_scope'] == 'offline_analysis_only_no_live_trace'
    assert [summary['first_t'], summary['last_t']] == pytest.approx([.04, .21])
    assert summary['frames_without_proposals'] == (4 if empty_stream else 3)
    assert summary['frames_with_proposals'] == (0 if empty_stream else 1)
    assert summary['raw_proposal_count'] == (0 if empty_stream else 1)
    assert [r['frame_idx'] for r in report['frames']] == [1, 2, 3, 4]
    assert all(r['selected_arc_center'] is None for r in report['frames'])
    with VideoReader(video) as reader:
        originals = dict((idx, f) for idx, _, f in reader.frames())
    for row in report['frames']:
        assert np.array_equal(cv2.imread(str(out/row['image'])), originals[row['frame_idx']])
    assert 'does not establish zero physical losses' in report['limitation']
    assert 'No live warning or confirmation trace was supplied' in (out/'index.html').read_text()
    assert 'NO RAW BOXES' in (out/'index.html').read_text()
    assert (out/'source-review.html').exists()


def test_interval_event_time_selection_is_inclusive_and_retains_original_indices(tmp_path, monkeypatch):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    data = json.loads(analysis.read_text())
    data['drops'] = [dict(t=t, x=.5, arc_id=7, signals=[]) for t in [.01, .04, .17, .21, .32]]
    analysis.write_text(json.dumps(data))
    report = export_drop_audit(video, analysis, raw, tmp_path/'events', interval=True, frames=(1, 4))
    assert report['interval_recorded_drop_count'] == 3
    assert [d['recorded_drop_index'] for d in report['interval_recorded_drops']] == [1, 2, 3]
    assert [d['t'] for d in report['interval_recorded_drops']] == [.04, .17, .21]
    assert report['interval_summary']['event_selection'].startswith('estimated_drop_t')


def test_interval_negative_control_has_no_events_in_bracket(tmp_path, monkeypatch):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    report = export_drop_audit(video, analysis, raw, tmp_path/'control', interval=True, frames=(4, 5))
    assert report['interval_recorded_drops'] == []  # The saved event is earlier than this control.
    assert report['interval_summary']['raw_proposal_count'] == 0
    assert report['interval_summary']['frames_without_proposals'] == 2


def test_interval_cli_and_collision_protection(tmp_path, monkeypatch):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    out = tmp_path/'cli-interval'
    args = ['drop-audit', str(video), str(analysis), str(raw), '--interval',
            '--frames', '1', '4', '--out', str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert 'source interval' in result.output
    before = (out/'manifest.json').read_bytes()
    assert CliRunner().invoke(app, args).exit_code != 0
    assert (out/'manifest.json').read_bytes() == before
    for selector in [[], ['--drop-index', '0'], ['--provisional-episode', '1']]:
        invalid = args[:-2] + ['--out', str(tmp_path/'bad-selector')] + selector
        if not selector:
            invalid.remove('--interval')
        assert CliRunner().invoke(app, invalid).exit_code != 0
        assert not (tmp_path/'bad-selector').exists()


@pytest.mark.parametrize('change', ['hash', 'clock', 'dimensions', 'nan_drop'])
def test_interval_mismatches_leave_no_output(tmp_path, monkeypatch, change):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    data = json.loads(analysis.read_text())
    if change == 'hash':
        data['meta']['detector_source_sha256'] = 'a'*64
    elif change == 'clock':
        row = json.loads(raw.read_text())
        row['t'] = .1
        raw.write_text(json.dumps(row)+'\n')
        data['meta']['detector_detections_sha256'] = hashlib.sha256(raw.read_bytes()).hexdigest()
    elif change == 'dimensions':
        data['meta']['height'] = 61
    else:
        data['drops'][0]['t'] = float('nan')
    analysis.write_text(json.dumps(data))
    out = tmp_path/'bad-interval'
    with pytest.raises(ValueError):
        export_drop_audit(video, analysis, raw, out, interval=True, frames=(1, 4))
    assert not out.exists()
