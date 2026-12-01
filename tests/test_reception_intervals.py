import json

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.eval.reception_intervals import reception_intervals
from tests.test_focal_track_eval import files


def paired(tmp_path, states):
    manifest, labels, _ = files(tmp_path)
    review = json.loads(labels.read_text())
    review.update(schema_version=2, receiving_hand='screen_left')
    for i, (frame, state) in enumerate(zip(review['frames'], states)):
        frame.update(state=state, center=None if state == 'uncertain' else
                     dict(x=.4+.02*i, y=.4+.02*i),
                     palm=dict(state='visible', center=dict(x=.4+.02*i, y=.5+.02*i)))
    labels.write_text(json.dumps(review))
    return manifest, labels


def test_real_comotion_displacement_release_timing_and_cli(tmp_path):
    manifest, labels = paired(tmp_path, ['airborne', 'held', 'held', 'held', 'airborne', 'airborne'])
    result = CliRunner().invoke(app, ['reception-intervals', str(manifest), str(labels),
                                    '--reported-catch-t', '.05', '--out', str(tmp_path/'out.json')])
    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path/'out.json').read_text())
    span = report['spans'][1]
    assert span['evidence_after_report_s'] == pytest.approx(.1)
    assert span['motion'][0]['ball_displacement_px'] == pytest.approx([8, 4])
    assert span['motion'][0]['palm_displacement_px'] == pytest.approx([8, 4])
    assert span['motion'][0]['offset_scatter_rms_px'] == pytest.approx(0, abs=1e-12)
    assert span['motion'][0]['lowest_ball_frame'] == 13
    assert span['motion'][0]['ball_y_range_px'] == pytest.approx([42, 46])
    release = report['transitions'][-1]
    assert release['interpretation'] == 'reviewed_release'
    assert release['source_interval_s'] == pytest.approx([.15, .2])
    assert release['evidence_after_report_s'] == pytest.approx(.15)
    assert 'outcome' not in report


def test_near_palm_falling_ball_and_bounce_never_become_held(tmp_path):
    paths = paired(tmp_path, ['falling']*4+['airborne']*2)
    report = reception_intervals(*paths, reported_catch_t=.1)
    assert report['spans'][0]['motion'][0]['offset_scatter_rms_px'] < 1e-12
    assert report['transitions'][0]['interpretation'] == 'reviewed_state_change_not_retention_proof'
    assert not any(s['state'] == 'held' for s in report['spans'])


def test_uncertain_identity_and_palm_gaps_break_measurement(tmp_path):
    manifest, labels = paired(tmp_path, ['held', 'held', 'uncertain', 'held', 'held', 'held'])
    review = json.loads(labels.read_text())
    review['frames'][4]['palm'] = dict(state='occluded', center=None)
    labels.write_text(json.dumps(review))
    report = reception_intervals(manifest, labels, reported_catch_t=0)
    assert report['transitions'] == []
    assert report['spans'][1]['paired_frames'] == 0
    assert [x['points'] for x in report['spans'][2]['motion']] == [1, 1]
    assert all(x['duration_s'] == 0 for x in report['spans'][2]['motion'])


@pytest.mark.parametrize('bad', [-1, float('nan'), float('inf')])
def test_invalid_report_time_rejected(tmp_path, bad):
    with pytest.raises(ValueError, match='finite and nonnegative'):
        reception_intervals(*paired(tmp_path, ['held']*6), reported_catch_t=bad)


def test_manifest_binding_still_enforced(tmp_path):
    manifest, labels = paired(tmp_path, ['held']*6)
    review = json.loads(labels.read_text())
    review['source_sha256'] = 'b'*64
    labels.write_text(json.dumps(review))
    with pytest.raises(ValueError, match='source, clock'):
        reception_intervals(manifest, labels, reported_catch_t=0)


def test_unreported_reception_has_source_times_without_report_delays(tmp_path):
    labels = paired(tmp_path, ['held']*3 + ['airborne']*3)
    result = reception_intervals(*labels)
    assert result['reported_catch_t'] is None
    for row in result['spans'] + result['transitions']:
        assert row['evidence_t'] >= 0
        assert row['evidence_after_report_s'] is None
