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


@pytest.mark.parametrize('later_fallback', [False, True])
def test_provisional_episode_uses_first_issue_and_adds_issue_outside_slice(
        tmp_path, monkeypatch, later_fallback):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    timeline = tmp_path/'timeline.json'
    source_sha = hashlib.sha256(video.read_bytes()).hexdigest()
    detections_sha = hashlib.sha256(raw.read_bytes()).hexdigest()
    timeline.write_text(json.dumps({
        'schema_version': 1, 'source': str(video),
        'event_clock': 'source_seconds_zero_at_first_frame',
        'source_sha256': source_sha, 'detections_sha256': detections_sha,
        'detections_path': str(raw), 'detector_source_binding': 'verified_detector_source',
        'clock_segments': [dict(clock_mode='file_pts', frame_idx=0, source_pts_s=0)]
                          + ([dict(clock_mode='file_fps_fallback_rebased', frame_idx=5)]
                             if later_fallback else []),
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
    assert 'No live timeline was supplied' in (out/'index.html').read_text()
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


def interval_timeline(tmp_path, video, raw, **updates):
    timeline = dict(schema_version=1, source=str(video),
        event_clock='source_seconds_zero_at_first_frame',
        source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
        detections_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
        detector_source_binding='verified_detector_source',
        clock_segments=[dict(clock_mode='file_pts')],
        frames_processed=6, final_state_t=.32, stop_reason='source_end',
        confirmations=[], provisional=dict(snapshots=[dict(
            sequence=1, frame_idx=2, state_t=.09, source_pts_s=2.09,
            clock_mode='file_pts', phase='feed', candidates=[])], transitions=[], episodes=[]))
    timeline.update(updates)
    path = tmp_path/'live-timeline.json'
    path.write_text(json.dumps(timeline))
    return path


def test_interval_live_zero_candidates_is_sampled_evidence_not_missing_trace(tmp_path, monkeypatch):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    timeline = interval_timeline(tmp_path, video, raw)
    out = tmp_path/'live-interval'
    args = ['drop-audit', str(video), str(analysis), str(raw), '--interval',
            '--live-timeline', str(timeline), '--frames', '1', '4', '--out', str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    report = json.loads((out/'manifest.json').read_text())
    evidence = report['interval_live_evidence']
    assert evidence['provisional_trace'] == 'recorded'
    assert evidence['interval_feed_snapshot_count'] == 1
    assert evidence['interval_nonempty_feed_snapshot_count'] == 0
    assert evidence['sampled_frame_count'] == 1
    assert evidence['requested_native_frame_count'] == 4
    assert evidence['sample_coverage'] == 'cadence_samples_only'
    assert evidence['replay_extent'] == 'reaches_interval_end'
    assert report['live_timeline_sha256'] == hashlib.sha256(timeline.read_bytes()).hexdigest()
    assert report['provisional_timeline_sha256'] is None
    assert report['interval_summary']['evidence_scope'] == 'offline_analysis_and_bound_live_trace'
    page = (out/'index.html').read_text()
    assert '1 saved feed samples: 0 with candidates' in page
    assert 'Samples cover 1 of 4 native frames' in page
    assert 'Cadence samples do not check every frame' in page
    assert 'the app does not show them as drop warnings' in page
    assert 'Live counter confirmations' in page


@pytest.mark.parametrize('trace', ['absent', 'legacy', 'empty', 'out_of_range', 'early_stop'])
def test_interval_live_missing_or_sparse_coverage_stays_unknown(tmp_path, monkeypatch, trace):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    timeline = interval_timeline(tmp_path, video, raw)
    data = json.loads(timeline.read_text())
    if trace == 'absent':
        del data['provisional']
    elif trace == 'legacy':
        del data['provisional']['snapshots']
    elif trace == 'empty':
        data['provisional']['snapshots'] = []
    elif trace == 'early_stop':
        data.update(frames_processed=3, final_state_t=.09, stop_reason='user_quit')
    timeline.write_text(json.dumps(data))
    out = tmp_path/trace
    report = export_drop_audit(video, analysis, raw, out, interval=True, frames=(4, 5),
                               live_timeline=timeline)
    evidence = report['interval_live_evidence']
    assert evidence['interval_feed_snapshot_count'] == 0
    assert evidence['sample_coverage'] == 'no_feed_samples'
    assert evidence['provisional_trace'] == ({'absent': 'not_recorded',
        'legacy': 'snapshots_not_recorded'}.get(trace, 'recorded'))
    if trace == 'early_stop':
        assert evidence['replay_extent'] == 'ends_before_interval'
        assert 'Replay stopped before this interval' in (out/'index.html').read_text()
    if trace in ('empty', 'out_of_range', 'early_stop'):
        assert 'candidate presence is unknown' in (out/'index.html').read_text()


def test_interval_live_issue_and_estimate_clocks_and_finalize_remain_separate(tmp_path, monkeypatch):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    timeline = interval_timeline(tmp_path, video, raw)
    data = json.loads(timeline.read_text())
    candidate = dict(estimated_event_t=.17, x=.5, local_arc_id=11)
    data['provisional']['snapshots'][0]['candidates'] = [candidate, dict(candidate, estimated_event_t=.3)]
    issue = dict(frame_idx=4, state_t=.21, source_pts_s=2.21, clock_mode='file_pts', phase='feed')
    final = dict(frame_idx=5, state_t=.32, source_pts_s=2.32, clock_mode='file_pts', phase='finalize')
    data['provisional']['transitions'] = [dict(issue, action='start', episode_id=1, candidate=candidate),
        dict(data['provisional']['snapshots'][0], action='start', episode_id=2,
             candidate=dict(candidate, estimated_event_t=.3)),
        dict(final, action='confirm', episode_id=1, estimated_event_t=.17, finalized_only=True)]
    data['confirmations'] = [dict(issue, estimated_event_t=.17, finalized_only=False),
                             dict(final, estimated_event_t=.17, finalized_only=True)]
    timeline.write_text(json.dumps(data))
    out = tmp_path/'clocks'
    report = export_drop_audit(video, analysis, raw, out, interval=True, frames=(1, 3),
                               live_timeline=timeline)
    evidence = report['interval_live_evidence']
    assert evidence['interval_feed_snapshot_count'] == 1
    assert evidence['interval_nonempty_feed_snapshot_count'] == 1
    assert evidence['interval_feed_candidate_count'] == 2
    assert evidence['interval_candidates_estimated_in_bracket'] == 1
    start = evidence['feed_transitions'][0]
    assert start['frame_idx'] == 4 and start['state_t'] == .21
    assert start['estimated_event_t'] == .17
    assert start['issue_in_interval'] is False and start['estimate_in_interval'] is True
    second_start = evidence['feed_transitions'][1]
    assert second_start['issue_in_interval'] is True
    assert second_start['estimate_in_interval'] is False
    assert len(evidence['feed_confirmations']) == 1
    assert len(evidence['finalize_confirmations']) == 1
    assert evidence['finalize_confirmations'][0]['frame_idx'] == 5
    assert len(evidence['finalize_transitions']) == 1
    assert [r['frame_idx'] for r in report['frames']] == [1, 2, 3]  # No silent bracket widening.
    page = (out/'index.html').read_text()
    assert 'Issue session time' in page and 'Estimated event time' in page
    assert 'End-of-replay confirmations — never in HUD' in page
    assert 'estimate only' in page


@pytest.mark.parametrize('change', ['source_hash', 'raw_hash', 'clock', 'pts', 'frame',
                                     'relative_time', 'missing_candidates', 'bad_estimate',
                                     'duplicate_sequence', 'extent', 'final_clock'])
def test_interval_live_bad_provenance_and_clocks_reject_and_clean_output(tmp_path, monkeypatch, change):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    timeline = interval_timeline(tmp_path, video, raw)
    data = json.loads(timeline.read_text())
    row = data['provisional']['snapshots'][0]
    if change == 'source_hash':
        data['source_sha256'] = 'a'*64
    elif change == 'raw_hash':
        data['detections_sha256'] = 'a'*64
    elif change == 'clock':
        row['clock_mode'] = 'file_fps_fallback_rebased'
    elif change == 'pts':
        row['source_pts_s'] = 2.1
    elif change == 'relative_time':
        row['state_t'] = .1
    elif change == 'frame':
        row['frame_idx'] = 9
    elif change == 'missing_candidates':
        del row['candidates']
    elif change == 'bad_estimate':
        row['candidates'] = [dict(estimated_event_t=float('nan'))]
    elif change == 'duplicate_sequence':
        data['provisional']['snapshots'].append(dict(row))
    elif change == 'extent':
        data['frames_processed'] = 2
        data['final_state_t'] = .04
    else:
        data['final_state_t'] = .3
    timeline.write_text(json.dumps(data))
    out = tmp_path/'bad-live'
    with pytest.raises(ValueError):
        export_drop_audit(video, analysis, raw, out, interval=True, frames=(1, 4),
                          live_timeline=timeline)
    assert not out.exists()


def test_interval_live_timeline_requires_interval_and_protects_existing_output(tmp_path, monkeypatch):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    timeline = interval_timeline(tmp_path, video, raw)
    out = tmp_path/'existing'
    out.mkdir()
    (out/'keep').write_text('existing')
    with pytest.raises(FileExistsError):
        export_drop_audit(video, analysis, raw, out, interval=True, frames=(1, 4), live_timeline=timeline)
    assert (out/'keep').read_text() == 'existing'
    with pytest.raises(ValueError, match='requires --interval'):
        export_drop_audit(video, analysis, raw, tmp_path/'invalid', drop_index=0, frames=(1, 4),
                          live_timeline=timeline)


@pytest.mark.parametrize('missing', ['confirmations', 'transitions'])
def test_interval_live_missing_event_arrays_are_not_reported_as_empty(tmp_path, monkeypatch, missing):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    timeline = interval_timeline(tmp_path, video, raw)
    data = json.loads(timeline.read_text())
    if missing == 'confirmations':
        del data['confirmations']
    else:
        del data['provisional']['transitions']
    timeline.write_text(json.dumps(data))
    out = tmp_path/'missing-events'
    if missing == 'confirmations':
        with pytest.raises(ValueError, match='explicit confirmations array'):
            export_drop_audit(video, analysis, raw, out, interval=True, frames=(1, 4),
                              live_timeline=timeline)
        assert not out.exists()
    else:
        report = export_drop_audit(video, analysis, raw, out, interval=True, frames=(1, 4),
                                   live_timeline=timeline)
        assert report['interval_live_evidence']['provisional_transitions_trace'] == 'not_recorded'
        assert 'Provisional candidate starts: diagnostic transitions not recorded.' in (out/'index.html').read_text()


def test_interval_live_zero_feed_early_stop_is_supported(tmp_path, monkeypatch):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    timeline = interval_timeline(tmp_path, video, raw, frames_processed=0, final_state_t=0,
        stop_reason='user_quit', provisional=dict(snapshots=[], transitions=[], episodes=[]))
    report = export_drop_audit(video, analysis, raw, tmp_path/'zero-feed', interval=True,
                               frames=(0, 2), live_timeline=timeline)
    evidence = report['interval_live_evidence']
    assert evidence['replay_extent'] == 'ends_before_interval'
    assert evidence['processed_last_frame_idx'] is None
    assert evidence['sample_coverage'] == 'no_feed_samples'


@pytest.mark.parametrize('change', ['bad_action', 'no_start_estimate', 'no_confirm_estimate',
                                     'later_fallback'])
def test_interval_live_bad_lifecycle_rows_and_fallback_are_rejected(tmp_path, monkeypatch, change):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    timeline = interval_timeline(tmp_path, video, raw)
    data = json.loads(timeline.read_text())
    row = dict(data['provisional']['snapshots'][0], action='start', episode_id=1,
               candidate=dict(estimated_event_t=.17))
    if change == 'bad_action':
        row['action'] = ['start']
    elif change == 'no_start_estimate':
        row['candidate'] = {}
    elif change == 'no_confirm_estimate':
        row.update(action='confirm', candidate={})
    else:
        data['clock_segments'].append(dict(clock_mode='file_fps_fallback_rebased'))
    data['provisional']['transitions'] = [row]
    timeline.write_text(json.dumps(data))
    out = tmp_path/'bad-lifecycle'
    with pytest.raises(ValueError):
        export_drop_audit(video, analysis, raw, out, interval=True, frames=(1, 4),
                          live_timeline=timeline)
    assert not out.exists()


def producer_zero_frame_timeline(tmp_path, video, raw):
    from juggletrack.pipeline.drop_timeline import DropTimeline
    from juggletrack.pipeline.realtime import RealtimeAnalyzer

    analyzer = RealtimeAnalyzer()
    analyzer.capture_drop_candidates = True
    final = analyzer.finalize()
    producer = DropTimeline(source=str(video), provisional=True)
    producer.observe(analyzer.confirmed_drop_times, final, frame_idx=None,
        source_pts_s=None, clock_mode='file_pts', phase='finalize',
        candidate_snapshot=analyzer.drop_candidate_snapshot)
    producer.finish(final, stop_reason='source_end', frames_processed=0)
    producer.report.update(source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
        detections_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
        detector_source_binding='verified_detector_source')
    path = tmp_path/'zero-frame-producer.json'
    path.write_text(json.dumps(producer.report))
    return path


def test_interval_live_accepts_actual_zero_frame_producer_receipt_without_coverage(tmp_path, monkeypatch):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    timeline = producer_zero_frame_timeline(tmp_path, video, raw)
    receipt = json.loads(timeline.read_text())['provisional']['snapshots'][0]
    assert receipt['sequence'] == 1 and receipt['candidates'] == []
    assert receipt['frame_idx'] is None and receipt['source_pts_s'] is None
    out = tmp_path/'zero-frame-producer-audit'
    report = export_drop_audit(video, analysis, raw, out, interval=True,
                               frames=(0, 2), live_timeline=timeline)
    evidence = report['interval_live_evidence']
    assert evidence['unpositioned_empty_finalize_receipts'] == [receipt]
    assert evidence['interval_feed_snapshot_count'] == 0
    assert evidence['sampled_frame_count'] == 0
    assert evidence['interval_feed_candidate_count'] == 0
    assert evidence['feed_snapshots'] == evidence['finalize_snapshots'] == []
    assert evidence['feed_confirmations'] == evidence['finalize_confirmations'] == []
    assert evidence['replay_extent'] == 'ends_before_interval'
    assert evidence['sample_coverage'] == 'no_feed_samples'
    assert evidence['processed_last_frame_idx'] is None
    assert 'candidate presence is unknown' in (out/'index.html').read_text()
    assert 'Samples cover 0 of 3 native frames' in (out/'index.html').read_text()


@pytest.mark.parametrize('change', ['nonempty_candidates', 'positioned', 'partial_position',
    'confirmation', 'transition', 'episode', 'counter', 'hud_change', 'nonzero_state',
    'nonzero_extent', 'missing_extent', 'duplicate_receipt', 'bad_sequence'])
def test_interval_live_zero_frame_receipt_exception_is_narrow(tmp_path, monkeypatch, change):
    video, analysis, raw = inputs(tmp_path, monkeypatch)
    timeline = producer_zero_frame_timeline(tmp_path, video, raw)
    data = json.loads(timeline.read_text())
    receipt = data['provisional']['snapshots'][0]
    if change == 'nonempty_candidates':
        receipt['candidates'] = [dict(estimated_event_t=.1)]
    elif change == 'positioned':
        receipt.update(frame_idx=0, source_pts_s=2)
    elif change == 'partial_position':
        receipt['source_pts_s'] = 2
    elif change == 'confirmation':
        data['confirmations'] = [dict(receipt, estimated_event_t=.1, finalized_only=True)]
    elif change == 'transition':
        data['provisional']['transitions'] = [dict(receipt, action='confirm', estimated_event_t=.1)]
    elif change == 'episode':
        data['provisional']['episodes'] = [dict(id=1)]
    elif change == 'counter':
        data['final_drops_total'] = 1
    elif change == 'hud_change':
        data['hud_drop_changes'] = [dict(drops_total=1)]
    elif change == 'nonzero_state':
        data['final_state_t'] = .1
    elif change == 'nonzero_extent':
        data.update(frames_processed=1, final_state_t=0)
    elif change == 'missing_extent':
        del data['frames_processed']
    elif change == 'duplicate_receipt':
        data['provisional']['snapshots'].append(dict(receipt))
    else:
        receipt['sequence'] = 2
    timeline.write_text(json.dumps(data))
    out = tmp_path/'invalid-zero-frame-receipt'
    with pytest.raises(ValueError):
        export_drop_audit(video, analysis, raw, out, interval=True, frames=(0, 2),
                          live_timeline=timeline)
    assert not out.exists()
