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


def lookup_inputs(tmp_path, monkeypatch):
    video, ledger, data, event = inputs(tmp_path, monkeypatch)
    data.update(t=.32, catches_total=1)
    ledger.write_text(json.dumps(data))
    return video, ledger, data, event


def write_lookup(ledger, data, events):
    data['catch_events']['confirmations'] = events
    data['catches_total'] = len(events)
    ledger.write_text(json.dumps(data))


def test_after_frame_uses_estimated_order_preserves_indices_and_anchor(tmp_path, monkeypatch):
    import copy

    video, ledger, data, event = lookup_inputs(tmp_path, monkeypatch)
    # First-issued report describes a later estimated reception. It is not first
    # in source time; original ledger indices remain visible in the lookup.
    later = copy.deepcopy(event)
    later.update(estimated_event_t=.17, frame_idx=3, state_t=.17, source_pts_s=2.17)
    write_lookup(ledger, data, [later, event])
    report = export_live_catch_review(video, ledger, tmp_path/'ordered', after_frame=1,
                                      before=.001, after=.001)
    lookup = report['after_frame_lookup']
    assert lookup['status'] == 'selected'
    assert lookup['selected_confirmation_index'] == report['catch_index'] == 2
    assert lookup['eligible_confirmation_indices'] == [1, 2]
    assert lookup['anchor'] == dict(frame_idx=1, t=pytest.approx(.04), source_pts_s=2.04)
    assert [r['frame_idx'] for r in report['frames']] == [1, 2, 4]
    assert report['frames'][0]['is_anchor_frame']
    page = (tmp_path/'ordered/index.html').read_text()
    assert 'PICKUP ANCHOR' in page and '#frame-1' in page
    assert 'held transfers' in page and 'airborne receptions' in page
    assert lookup['partial_source'] is False


def test_lookup_excludes_late_old_estimates_finalize_and_future_predictions(tmp_path, monkeypatch):
    import copy

    video, ledger, data, event = lookup_inputs(tmp_path, monkeypatch)
    events = []
    for estimate in (.01, .04, .09, .5):
        row = copy.deepcopy(event)
        row['estimated_event_t'] = estimate
        events.append(row)
    final = copy.deepcopy(event)
    final.update(phase='finalize', frame_idx=5, state_t=.32, source_pts_s=2.32,
                 estimated_event_t=.05)
    events.append(final)
    write_lookup(ledger, data, events)
    report = export_live_catch_review(video, ledger, tmp_path/'excluded', after_frame=1)
    lookup = report['after_frame_lookup']
    assert report['catch_index'] == 3
    assert lookup['delayed_pre_anchor_feed_indices'] == [1, 2]
    assert lookup['beyond_processed_horizon_feed_indices'] == [4]
    assert lookup['eligible_confirmation_indices'] == [3]


@pytest.mark.parametrize('tied', [False, True])
def test_lookup_absence_and_ties_export_neutral_anchor_gallery(tmp_path, monkeypatch, tied):
    import copy

    video, ledger, data, event = lookup_inputs(tmp_path, monkeypatch)
    data['t'] = .21
    write_lookup(ledger, data, [event, copy.deepcopy(event)] if tied else [])
    report = export_live_catch_review(video, ledger, tmp_path/'status', after_frame=1)
    lookup = report['after_frame_lookup']
    assert lookup['status'] == ('tied_earliest_estimate' if tied else 'no_eligible_confirmation')
    assert lookup['tied_confirmation_indices'] == ([1, 2] if tied else [])
    assert lookup['selected_confirmation_index'] is report['catch_index'] is None
    assert lookup['partial_source']
    assert lookup['processed_source_end_t'] == pytest.approx(.21)
    assert [r['frame_idx'] for r in report['frames']] == [1]
    page = (tmp_path/'status/index.html').read_text()
    assert 'Replay stopped at' in page
    assert ('--catch-index' in page) == tied
    assert 'id="frame-1"' in page and 'href="#frame-1"' in page


def test_lookup_does_not_skip_earliest_without_fit(tmp_path, monkeypatch):
    import copy

    video, ledger, data, event = lookup_inputs(tmp_path, monkeypatch)
    later = copy.deepcopy(event)
    later['estimated_event_t'] = .17
    event['fit'] = None
    write_lookup(ledger, data, [event, later])
    with pytest.raises(ValueError, match='confirmation 1 fitted arc.*cannot skip'):
        export_live_catch_review(video, ledger, tmp_path/'missing', after_frame=1)
    assert not (tmp_path/'missing').exists()
    # An unrelated missing fit cannot prevent ordering by valid native clocks.
    event['estimated_event_t'] = .01
    write_lookup(ledger, data, [event, later])
    report = export_live_catch_review(video, ledger, tmp_path/'missing-old', after_frame=1)
    assert report['catch_index'] == 2


def test_lookup_same_frame_clock_tolerance_is_not_later_issue(tmp_path, monkeypatch):
    video, ledger, data, event = lookup_inputs(tmp_path, monkeypatch)
    event.update(frame_idx=4, state_t=.210001, source_pts_s=2.21,
                 estimated_event_t=.25)
    write_lookup(ledger, data, [event])
    report = export_live_catch_review(video, ledger, tmp_path/'same-frame', after_frame=4)
    assert report['after_frame_lookup']['status'] == 'no_eligible_confirmation'


@pytest.mark.parametrize('mutation', ['clock', 'index', 'estimate', 'horizon', 'count', 'source'])
def test_lookup_validates_entire_ledger_before_output(tmp_path, monkeypatch, mutation):
    import copy

    video, ledger, data, event = lookup_inputs(tmp_path, monkeypatch)
    second = copy.deepcopy(event)
    events = [event, second]
    if mutation == 'clock':
        second['source_pts_s'] += .01
    elif mutation == 'index':
        second['frame_idx'] = 999
    elif mutation == 'estimate':
        second['estimated_event_t'] = float('nan')
    elif mutation == 'horizon':
        data['t'] = .3
    elif mutation == 'source':
        data['catch_events']['source_sha256'] = '0' * 64
    write_lookup(ledger, data, events)
    if mutation == 'count':
        data['catches_total'] = 1
        ledger.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        export_live_catch_review(video, ledger, tmp_path/'bad-lookup', after_frame=1)
    assert not (tmp_path/'bad-lookup').exists()


def test_lookup_cli_exclusivity_and_anchor_cap(tmp_path, monkeypatch):
    video, ledger, _, _ = lookup_inputs(tmp_path, monkeypatch)
    command = ['live-catch-review', str(video), str(ledger), '--out', str(tmp_path/'cli')]
    for selectors in ([], ['--catch-index', '1', '--after-frame', '1']):
        result = CliRunner().invoke(app, command + selectors)
        assert result.exit_code != 0
        assert 'choose exactly one' in result.output
    result = CliRunner().invoke(app, command + ['--after-frame', '1'])
    assert result.exit_code == 0, result.output
    assert 'First eligible contact estimate after frame 1' in result.output
    assert 'live catch 1' in result.output
    with pytest.raises(ValueError, match='max_frames'):
        export_live_catch_review(video, ledger, tmp_path/'anchor-cap', after_frame=1,
                                 before=.001, after=.001, max_frames=2)
    assert not (tmp_path/'anchor-cap').exists()


def test_lookup_includes_intervening_source_context_or_reports_exact_gap(tmp_path, monkeypatch):
    video, ledger, data, event = lookup_inputs(tmp_path, monkeypatch)
    event['estimated_event_t'] = .21
    write_lookup(ledger, data, [event])
    report = export_live_catch_review(video, ledger, tmp_path/'context', after_frame=0,
                                      before=.001, after=.001, max_frames=5)
    assert [r['frame_idx'] for r in report['frames']] == [0, 1, 2, 3, 4]
    context = report['after_frame_lookup']['source_context']
    assert context['status'] == 'continuous'
    assert context['missing_frame_ranges'] == []
    assert report['frames'][2]['is_source_context_frame']
    assert 'SOURCE CONTEXT' in (tmp_path/'context/index.html').read_text()
    bounded = export_live_catch_review(video, ledger, tmp_path/'bounded', after_frame=0,
                                       before=.001, after=.001, max_frames=2)
    assert [r['frame_idx'] for r in bounded['frames']] == [0, 4]
    context = bounded['after_frame_lookup']['source_context']
    assert context == dict(status='gap_requires_source_review', inclusive_range=[0, 4],
                          missing_frame_ranges=[[1, 3]], required_max_frames=5)
    page = (tmp_path/'bounded/index.html').read_text()
    assert 'frames 1–3 inclusive' in page
    assert '--max-frames 5' in page and 'real catch may occur' in page
    # Explicit-index selection retains its original narrow window.
    indexed = export_live_catch_review(video, ledger, tmp_path/'indexed-narrow', catch_index=1,
                                       before=.001, after=.001, max_frames=1)
    assert [r['frame_idx'] for r in indexed['frames']] == [4]


@pytest.mark.parametrize('partial', [False, True])
def test_lookup_estimates_strictly_bounded_by_native_processed_frame(tmp_path, monkeypatch, partial):
    video, ledger, data, event = lookup_inputs(tmp_path, monkeypatch)
    horizon = 2.21 - 2 if partial else 2.32 - 2
    data['t'] = horizon + .000001
    event['estimated_event_t'] = horizon + 5e-10
    write_lookup(ledger, data, [event])
    report = export_live_catch_review(video, ledger, tmp_path/'native-end', after_frame=1)
    lookup = report['after_frame_lookup']
    assert lookup['status'] == 'no_eligible_confirmation'
    assert lookup['beyond_processed_horizon_feed_indices'] == [1]
    assert lookup['processed_source_end_t'] == horizon
    assert lookup['processed_source_end_frame'] == (4 if partial else 5)
    assert lookup['partial_source'] is partial
    assert lookup['ledger_close_out_t'] == data['t']


@pytest.mark.parametrize('tied', [None, False, True])
def test_lookup_binds_initial_native_clock_to_export_and_cleans_up(tmp_path, monkeypatch, tied):
    import copy

    from juggletrack.data import review

    video, ledger, data, event = lookup_inputs(tmp_path, monkeypatch)
    events = [event] if tied is None else [event, copy.deepcopy(event)] if tied else []
    write_lookup(ledger, data, events)
    # Keep selected issue position intact; corrupt an unselected native position.
    # Selection and anchor provenance still must be bound to the exported source.
    monkeypatch.setattr(review, '_source_frame_pts', lambda _: [2, 2.041, 2.09, 2.17, 2.21, 2.32])
    out = tmp_path/'clock-change'
    with pytest.raises(ValueError, match='native clock changed'):
        export_live_catch_review(video, ledger, out, after_frame=1)
    assert not out.exists()
