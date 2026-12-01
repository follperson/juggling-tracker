import copy
import json

import pytest

from juggletrack.pipeline.prefix_baseline import apply_baseline_session
from juggletrack.pipeline.realtime import RealtimeConfig


@pytest.fixture
def baseline_case(tmp_path):
    fit = dict(id=1, t_start=0., t_end=1., ay=1., by=-1., cy=.5, bx=.2,
               cx=.2, n_points=9, rmse=0.)
    row = dict(estimated_event_t=1., x=.4, hand_line_y=.5, fit=fit,
               frame_idx=2, state_t=2., phase='feed', clock_mode='file_pts',
               source_pts_s=12., source_pts_mode='ffprobe_native_frame_pts',
               evidence_source='primary', confidence_note='retained unchanged')
    state = dict(t=3., catches_total=1, throws_total=2, drops_total=0,
                 catch_matching='persistent', calibration={'original': True})
    data = dict(**state, catch_events=dict(schema_version=1, source='test.mp4',
                source_sha256='a'*64, detections_sha256='b'*64,
                config=RealtimeConfig(catch_matching='persistent').model_dump(),
                confirmations=[row]))
    raw_row = dict(estimated_event_t=1., x=.4, hand_line_y=.5, fit=copy.deepcopy(fit),
                   issued_frame=2, issued_t=2., phase='feed', source='primary')
    candidate = dict(raw_row, source='supplemental_prefix', estimated_event_t=.2)
    report = dict(primary_state=dict(t=3., catches_total=1), confirmations=[raw_row, candidate],
                  supplemental_catches_total=1, catches_total=2)
    path = tmp_path/'baseline.json'

    def apply():
        path.write_text(json.dumps(data))
        return apply_baseline_session(report, path, source_sha256='a'*64,
                                      detections_sha256='b'*64, source_pts=[10., 11., 12., 13.])
    return data, report, apply


def test_matching_baseline_preserves_authoritative_rows_state_and_candidates(baseline_case):
    data, _, apply = baseline_case
    actual = apply()
    first = actual['confirmations'][0]
    assert all(first[key] == value for key, value in data['catch_events']['confirmations'][0].items())
    assert first['authoritative_baseline']
    assert first['ledger_origin'] == 'baseline_session'
    assert actual['primary_state']['calibration'] == {'original': True}
    assert actual['primary_state_origin'] == 'authoritative_baseline_session'
    assert actual['baseline_session']['raw_primary_sequence_matches']
    assert actual['catches_total'] == 2
    assert actual['supplemental_catches_total'] == 1


@pytest.mark.parametrize('difference', ['time', 'fit', 'count', 'config', 'evidence'])
def test_mismatch_preserves_baseline_and_abstains(baseline_case, difference):
    data, report, apply = baseline_case
    if difference == 'time':
        report['confirmations'][0]['estimated_event_t'] = .9
    elif difference == 'fit':
        report['confirmations'][0]['fit']['bx'] = .3
    elif difference == 'count':
        report['confirmations'].pop(0)
    elif difference == 'config':
        data['catch_events']['config']['event_match_tol'] = .2
    else:
        data['catch_events']['confirmations'][0]['evidence_source'] = 'enrolled_color'
    actual = apply()
    assert actual['catches_total'] == 1
    assert actual['supplemental_catches_total'] == 0
    assert actual['baseline_session']['prefix_abstention_reason']
    assert len(actual['withheld_baseline_mismatch']) == 1
    assert actual['confirmations'][0]['estimated_event_t'] == 1.


@pytest.mark.parametrize('fault', ['source_hash', 'detector_hash', 'count', 'nan', 'frame',
                                  'pts', 'phase', 'state_t', 'fit', 'matching', 'total'])
def test_invalid_baseline_rejected(baseline_case, fault):
    data, _, apply = baseline_case
    block = data['catch_events']
    row = block['confirmations'][0]
    if fault == 'source_hash':
        block['source_sha256'] = 'c'*64
    elif fault == 'detector_hash':
        block['detections_sha256'] = 'c'*64
    elif fault == 'count':
        data['catches_total'] = 2
    elif fault == 'nan':
        row['estimated_event_t'] = float('nan')
    elif fault == 'frame':
        row['frame_idx'] = 1.5
    elif fault == 'pts':
        row['source_pts_s'] = 11.
    elif fault == 'phase':
        row['phase'] = 'finalize'
    elif fault == 'state_t':
        row['state_t'] = 1.
    elif fault == 'fit':
        row['fit']['t_end'] = 4.
    elif fault == 'matching':
        block['config']['catch_matching'] = 'time'
    else:
        data['drops_total'] = -1
    with pytest.raises(ValueError):
        apply()


def test_authoritative_source_tag_survives(baseline_case):
    data, _, apply = baseline_case
    data['catch_events']['confirmations'][0]['source'] = 'supplemental_prefix'
    row = apply()['confirmations'][0]
    assert row['source'] == 'supplemental_prefix'
    assert row['authoritative_baseline']


def test_cli_preserves_supplied_baseline_and_protects_it(tmp_path):
    from typer.testing import CliRunner

    from juggletrack.cli import app
    from juggletrack.pipeline.offline import save_detections_jsonl
    from juggletrack.sim import simulate_cascade
    from tests.helpers import write_test_video

    video, primary, proposals = [tmp_path/name for name in ('test.mp4', 'primary.jsonl', 'extra.jsonl')]
    points = simulate_cascade(n_throws=12, fps=30., seed=1).detections
    write_test_video(video, n_frames=max(p.frame_idx for p in points)+1, fps=30)
    save_detections_jsonl(points, primary)
    proposals.write_text('')
    live = tmp_path/'live'
    runner = CliRunner()
    result = runner.invoke(app, ['live', str(video), '--detections', str(primary), '--catch-events',
                                '--catch-matching', 'persistent', '--no-display', '--out', str(live)])
    assert result.exit_code == 0, result.output
    baseline = live/'live_session.json'
    original = baseline.read_bytes()
    out = tmp_path/'reconciled.json'
    args = ['reconcile-prefix', str(video), '--detections', str(primary), '--proposals',
            str(proposals), '--baseline-session', str(baseline)]
    result = runner.invoke(app, [*args, '--out', str(out)])
    assert result.exit_code == 0, result.output
    actual = json.loads(out.read_text())
    previous = json.loads(original)
    assert actual['catches_total'] == previous['catches_total'] > 0
    assert actual['primary_state']['catches_total'] == previous['catches_total']
    assert actual['baseline_session']['catch_events'] == previous['catch_events']
    assert all(r['authoritative_baseline'] for r in actual['confirmations'])
    result = runner.invoke(app, [*args, '--out', str(baseline)])
    assert result.exit_code == 2
    assert baseline.read_bytes() == original
