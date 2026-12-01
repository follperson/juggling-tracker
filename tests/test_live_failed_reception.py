import copy
import json

import pytest

from juggletrack.practice.live_failed_reception import review_live_failed_reception
from tests.test_live_catch_review import inputs


def reviewed(tmp_path, monkeypatch):
    video, ledger, data, event = inputs(tmp_path, monkeypatch)
    event['fit'].update(t_start=0., t_end=.17, by=.2, cy=.3)
    ledger.write_text(json.dumps(data))
    pts = [2, 2.04, 2.09, 2.17, 2.21, 2.32]
    frames = [dict(frame_idx=i, t=p-2, source_pts_s=p, offset_s=p-2,
                   image=f'{i}.png') for i, p in enumerate(pts)]
    gallery = dict(schema_version=1, source_sha256=data['catch_events']['source_sha256'],
                   width=80, height=60, clock='session_seconds_zero_at_first_source_pts',
                   timestamp_mode='ffprobe_frame_pts_no_fallback', source_pts_offset_s=2.,
                   target_t=0., frames=frames)
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(gallery))
    review = copy.deepcopy(gallery)
    review.update(kind='focal_flight_review', focal_id='same-incoming-prop',
                  review_method='model_assisted')
    for i, row in enumerate(review['frames']):
        t=row['t']
        row.update(state='airborne' if i<3 else 'falling',
                   center=dict(x=.5, y=.3+.2*t+t*t))
    labels=tmp_path/'review.json'
    labels.write_text(json.dumps(review))
    return video, ledger, manifest, labels, data, review


def test_link_preserves_issued_ledger_and_distinguishes_evidence_availability(tmp_path, monkeypatch):
    video, ledger, manifest, labels, data, _ = reviewed(tmp_path, monkeypatch)
    before=ledger.read_bytes()
    result=review_live_failed_reception(video, ledger, manifest, labels, catch_index=1, radius_px=1.)
    assert ledger.read_bytes()==before
    assert result['original_confirmations']==data['catch_events']
    assert result['original_confirmed_count']==1
    assert result['reviewed_unretained_confirmation_indices']==[1]
    assert result['first_falling_frame']==3
    assert result['review_evidence_available_frame']==4
    assert result['review_evidence_available_by_issue']
    assert result['review_evidence_minus_issue_s']==pytest.approx(0)


@pytest.mark.parametrize('mutation', ['held', 'wrong_prop', 'duplicate', 'source_clock', 'synthetic', 'finalize'])
def test_reject_unsupported_identity_retention_or_source(tmp_path, monkeypatch, mutation):
    video, ledger, manifest, labels, data, review=reviewed(tmp_path, monkeypatch)
    if mutation=='held':
        review['frames'][3]['state']='held'
    elif mutation=='wrong_prop':
        for row in review['frames']:
            row['center']['x']=.9
    elif mutation=='duplicate':
        data['catch_events']['confirmations'].append(copy.deepcopy(data['catch_events']['confirmations'][0]))
        ledger.write_text(json.dumps(data))
    elif mutation=='finalize':
        data['catch_events']['confirmations'][0]['phase']='finalize'
        ledger.write_text(json.dumps(data))
    elif mutation=='source_clock':
        review['source_sha256']='0'*64
    else:
        review['review_method']='synthetic'
    labels.write_text(json.dumps(review))
    with pytest.raises(ValueError):
        review_live_failed_reception(video, ledger, manifest, labels, catch_index=1, radius_px=1.)


def test_cli_writes_separate_outcome(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from juggletrack.cli import app
    video, ledger, manifest, labels, _, _ = reviewed(tmp_path, monkeypatch)
    before=ledger.read_bytes()
    out=tmp_path/'outcome.json'
    result=CliRunner().invoke(app, ['review-live-failed-reception', str(video), str(ledger),
                                  str(manifest), str(labels), '--catch-index', '1',
                                  '--radius-px', '1', '--out', str(out)])
    assert result.exit_code==0, result.output
    assert '1 original confirmations preserved' in result.output
    assert ledger.read_bytes()==before
    assert json.loads(out.read_text())['reviewed_unretained_confirmation_indices']==[1]



def test_reject_mutually_consistent_resized_review_dimensions(tmp_path, monkeypatch):
    video, ledger, manifest, labels, _, review = reviewed(tmp_path, monkeypatch)
    gallery = json.loads(manifest.read_text())
    for metadata in (gallery, review):
        metadata.update(width=40, height=30)
    manifest.write_text(json.dumps(gallery))
    labels.write_text(json.dumps(review))
    with pytest.raises(ValueError, match='native source display dimensions'):
        review_live_failed_reception(video, ledger, manifest, labels, catch_index=1, radius_px=1.)


@pytest.mark.parametrize('malformed', [None, [], 'bad', 7])
@pytest.mark.parametrize('selected', [True, False])
def test_non_object_confirmations_are_value_errors(tmp_path, monkeypatch, malformed, selected):
    video, ledger, manifest, labels, data, _ = reviewed(tmp_path, monkeypatch)
    confirmations = data['catch_events']['confirmations']
    if selected:
        confirmations[0] = malformed
    else:
        confirmations.append(malformed)
    ledger.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='confirmation'):
        review_live_failed_reception(video, ledger, manifest, labels, catch_index=1, radius_px=1.)
