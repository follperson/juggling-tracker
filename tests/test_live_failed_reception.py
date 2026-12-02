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


def batch_inputs(tmp_path, monkeypatch):
    video, ledger, manifest, labels, data, review = reviewed(tmp_path, monkeypatch)
    data.update(catches_total=2, t=.21, primary_catches_total=2)
    other = copy.deepcopy(data['catch_events']['confirmations'][0])
    other['fit']['cx'] = .8
    data['catch_events']['confirmations'].append(other)
    ledger.write_text(json.dumps(data))
    second = copy.deepcopy(review)
    for row in second['frames']:
        row['center']['x'] = .8
    second_labels = tmp_path/'second.json'
    second_labels.write_text(json.dumps(second))
    return video, ledger, manifest, labels, second_labels, data, review


def test_batch_multi_removal_idempotence_and_provenance(tmp_path, monkeypatch):
    import juggletrack.practice.live_failed_reception as module

    video, ledger, manifest, labels, second, data, _ = batch_inputs(tmp_path, monkeypatch)
    before = ledger.read_bytes()
    calls = []
    original = module._source_frame_pts
    monkeypatch.setattr(module, '_source_frame_pts', lambda path: (calls.append(path), original(path))[1])
    report = module.review_live_failed_receptions(video, ledger,
        [(manifest, labels), (manifest, second), (manifest, labels)], radius_px=1.)
    assert calls == [video]
    assert report['original_confirmed_count'] == 2
    assert report['reviewed_confirmed_count'] == 0
    assert report['original_hud_feed_count'] == 2
    assert report['reviewed_hud_feed_count'] == 0
    assert report['removed_confirmation_indices'] == [1, 2]
    assert report['kept_confirmation_indices'] == []
    assert [d['status'] for d in report['decisions']] == [
        'removed_after_review', 'removed_after_review', 'already_reviewed']
    assert report['original_report_counts'] == {'catches_total': 2, 'primary_catches_total': 2}
    assert report['original_confirmations'] == data['catch_events']
    assert report['source_clock']['partial_source']
    assert report['decisions'][1]['evidence_inputs']['focal_review'] == str(second.resolve())
    assert ledger.read_bytes() == before


@pytest.mark.parametrize('mutation', ['source', 'clock', 'held', 'incomplete', 'other_clock'])
def test_batch_fails_bad_inputs_even_outside_selected_row(tmp_path, monkeypatch, mutation):
    from juggletrack.practice.live_failed_reception import review_live_failed_receptions

    video, ledger, manifest, labels, _, data, review = batch_inputs(tmp_path, monkeypatch)
    if mutation == 'incomplete':
        data['catches_total'] = 3
    elif mutation == 'other_clock':
        data['catch_events']['confirmations'][1]['source_pts_s'] += .01
    elif mutation == 'held':
        review['frames'][3]['state'] = 'held'
    else:
        gallery = json.loads(manifest.read_text())
        if mutation == 'source':
            gallery['source_sha256'] = review['source_sha256'] = '0' * 64
        else:
            for metadata in (gallery, review):
                metadata['frames'][0]['source_pts_s'] += .001
                metadata['frames'][0]['t'] += .001
                metadata['frames'][0]['offset_s'] += .001
        manifest.write_text(json.dumps(gallery))
    ledger.write_text(json.dumps(data))
    labels.write_text(json.dumps(review))
    with pytest.raises(ValueError):
        review_live_failed_receptions(video, ledger, [(manifest, labels)], radius_px=1.)


@pytest.mark.parametrize('mutation,status', [('unmatched', 'no_matching_confirmation'),
    ('repeat', 'ambiguous_confirmation'), ('missing', 'unresolved_confirmation_geometry')])
def test_batch_keeps_unverified(tmp_path, monkeypatch, mutation, status):
    from juggletrack.practice.live_failed_reception import review_live_failed_receptions

    video, ledger, manifest, labels, _, data, review = batch_inputs(tmp_path, monkeypatch)
    if mutation == 'unmatched':
        for row in review['frames']:
            row['center']['x'] = .1
    elif mutation == 'repeat':
        data['catch_events']['confirmations'][1]['fit']['cx'] = .5
    elif mutation == 'missing':
        data['catch_events']['confirmations'][0]['fit'] = None
    labels.write_text(json.dumps(review))
    ledger.write_text(json.dumps(data))
    report = review_live_failed_receptions(video, ledger, [(manifest, labels)], radius_px=1.)
    assert report['reviewed_confirmed_count'] == 2
    assert report['kept_confirmation_indices'] == [1, 2]
    assert report['removed_confirmation_indices'] == []
    assert report['decisions'][0]['status'] == status


def test_batch_cli_repeatable_pairs_and_stdout_json(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from juggletrack.cli import app
    video, ledger, manifest, labels, second, _, _ = batch_inputs(tmp_path, monkeypatch)
    args = ['review-live-failed-receptions', str(video), str(ledger),
            str(manifest), str(labels),
            str(manifest), str(second), '--radius-px', '1']
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)['removed_confirmation_indices'] == [1, 2]
    assert '2 original confirmations, 0 after source review (2 removed)' in result.stderr
    out = tmp_path/'batch.json'
    result = CliRunner().invoke(app, [*args, '--out', str(out)])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())['reviewed_confirmed_count'] == 0


def test_batch_cli_rejects_incomplete_pair_and_existing_output(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from juggletrack.cli import app
    video, ledger, manifest, labels, _, _, _ = batch_inputs(tmp_path, monkeypatch)
    args = ['review-live-failed-receptions', str(video), str(ledger), str(manifest)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert 'supply a manifest and focal review' in result.output
    out = tmp_path/'existing.json'
    out.write_text('previous review')
    result = CliRunner().invoke(app, [*args, str(labels), '--out', str(out)])
    assert result.exit_code == 2
    assert out.read_text() == 'previous review'


@pytest.mark.parametrize('early_unknown', [False, True])
def test_missing_competitor_abstains_unless_native_horizon_excludes_it(tmp_path, monkeypatch, early_unknown):
    from juggletrack.practice.live_failed_reception import review_live_failed_receptions

    video, ledger, manifest, labels, _, data, _ = batch_inputs(tmp_path, monkeypatch)
    missing = copy.deepcopy(data['catch_events']['confirmations'][1])
    missing['fit'] = None
    if early_unknown:
        # Only two incoming marks exist before this issue; its observed fit
        # cannot possibly contain the required three, even with unknown shape.
        missing.update(frame_idx=1, state_t=.04, source_pts_s=2.04)
        data['catch_events']['confirmations'].insert(0, missing)
    else:
        data['catch_events']['confirmations'].append(missing)
    data['catches_total'] = 3
    ledger.write_text(json.dumps(data))
    report = review_live_failed_receptions(video, ledger, [(manifest, labels)], radius_px=1.)
    decision = report['decisions'][0]
    if early_unknown:
        assert decision['status'] == 'removed_after_review'
        assert report['removed_confirmation_indices'] == [2]
        assert decision['unresolved_geometry_confirmation_indices'] == []
    else:
        assert decision['status'] == 'unresolved_confirmation_geometry'
        assert report['removed_confirmation_indices'] == []
        assert decision['candidate_confirmation_indices'] == [1]
        assert decision['unresolved_geometry_confirmation_indices'] == [3]


@pytest.mark.parametrize('missing_fit', [False, True])
def test_post_session_airborne_centers_cannot_supply_identity(tmp_path, monkeypatch, missing_fit):
    from juggletrack.practice.live_failed_reception import review_live_failed_receptions

    video, ledger, manifest, labels, _, data, _ = batch_inputs(tmp_path, monkeypatch)
    # A partial native recording run ended after only two airborne marks.
    data['t'] = .04
    for row in data['catch_events']['confirmations']:
        row.update(frame_idx=1, state_t=.04, source_pts_s=2.04)
        row['fit']['t_end'] = .04
        if missing_fit:
            row['fit'] = None
    ledger.write_text(json.dumps(data))
    report = review_live_failed_receptions(video, ledger, [(manifest, labels)], radius_px=1.)
    assert report['removed_confirmation_indices'] == []
    assert report['decisions'][0]['status'] == 'no_matching_confirmation'
    assert report['decisions'][0]['post_session_airborne_frames'] == [2]
    assert report['decisions'][0]['unresolved_geometry_confirmation_indices'] == []


def test_later_falling_evidence_remains_valid_for_observed_incoming_geometry(tmp_path, monkeypatch):
    from juggletrack.practice.live_failed_reception import review_live_failed_receptions

    video, ledger, manifest, labels, _, data, _ = batch_inputs(tmp_path, monkeypatch)
    # Three incoming native marks are observed, but all falling evidence is later.
    data['t'] = .09
    for row in data['catch_events']['confirmations']:
        row.update(frame_idx=2, state_t=.09, source_pts_s=2.09)
        row['fit']['t_end'] = .09
    ledger.write_text(json.dumps(data))
    report = review_live_failed_receptions(video, ledger, [(manifest, labels)], radius_px=1.)
    assert report['removed_confirmation_indices'] == [1]
    assert not report['decisions'][0]['review_evidence_available_by_issue']
    assert report['source_clock']['partial_source']


def test_batch_subtracts_unique_finalize_from_saved_total_once_without_hud_claims(tmp_path, monkeypatch):
    from juggletrack.practice.live_failed_reception import review_live_failed_receptions

    video, ledger, manifest, labels, _, data, _ = batch_inputs(tmp_path, monkeypatch)
    # The first row remains a distinct HUD catch; the reviewed row is finalized.
    data['catch_events']['confirmations'][0]['fit']['cx'] = .8
    data['catch_events']['confirmations'][1]['fit']['cx'] = .5
    data['catch_events']['confirmations'][1]['phase'] = 'finalize'
    ledger.write_text(json.dumps(data))
    report = review_live_failed_receptions(video, ledger,
        [(manifest, labels), (manifest, labels)], radius_px=1.)
    assert report['original_confirmed_count'] == 2
    assert report['reviewed_confirmed_count'] == 1
    assert report['removed_confirmation_indices'] == [2]
    assert report['kept_confirmation_indices'] == [1]
    assert report['original_hud_feed_count'] == report['reviewed_hud_feed_count'] == 1
    assert report['finalized_confirmation_indices'] == [2]
    assert [d['status'] for d in report['decisions']] == ['removed_after_review', 'already_reviewed']
    for decision in report['decisions']:
        assert decision['confirmation_phase'] == 'finalize'
        assert decision['hud_issued'] is False
        assert decision['close_out_source_t'] == pytest.approx(.21)
        assert decision['close_out_frame'] == 4
        assert 'issue_source_t' not in decision
        assert 'review_evidence_minus_issue_s' not in decision
        assert 'review_evidence_available_by_issue' not in decision


def test_batch_ambiguous_geometry_across_feed_finalize_never_subtracts(tmp_path, monkeypatch):
    from juggletrack.practice.live_failed_reception import review_live_failed_receptions

    video, ledger, manifest, labels, _, data, _ = batch_inputs(tmp_path, monkeypatch)
    data['catch_events']['confirmations'][1]['phase'] = 'finalize'
    data['catch_events']['confirmations'][1]['fit']['cx'] = .5
    ledger.write_text(json.dumps(data))
    report = review_live_failed_receptions(video, ledger, [(manifest, labels)], radius_px=1.)
    assert report['reviewed_confirmed_count'] == 2
    assert report['removed_confirmation_indices'] == []
    assert report['original_hud_feed_count'] == report['reviewed_hud_feed_count'] == 1
    assert report['decisions'][0]['status'] == 'ambiguous_confirmation'
    assert report['decisions'][0]['candidate_confirmation_indices'] == [1, 2]
