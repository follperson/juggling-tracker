"""Saved-ledger comparisons cannot establish physical identity or human truth."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    'compare_catch_ledgers', Path(__file__).parents[1] / 'scripts/compare_catch_ledgers.py')
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
compare, load_ledger = _module.compare, _module.load_ledger


def ledger():
    row = dict(frame_idx=3, state_t=3., source_pts_s=3., phase='feed', clock_mode='file_pts',
               source_pts_mode='ffprobe_native_frame_pts', estimated_event_t=2., x=.5,
               hand_line_y=.5, fit=dict(id=1, t_start=0., t_end=1., ay=1., by=0., cy=0.,
                                       bx=0., cx=.5, n_points=5, rmse=.01))
    return dict(t=4., catches_total=1, catch_events=dict(schema_version=1, source='old.mp4',
                source_sha256='a'*64, config={}, confirmations=[row]))


def test_exact_geometry_ignores_id_and_reports_issue_movement():
    a, b = ledger(), ledger()
    b['catch_events']['confirmations'][0].update(frame_idx=2, state_t=2., source_pts_s=2.)
    b['catch_events']['confirmations'][0]['fit']['id'] = 99
    result = compare(a, b)
    assert result['retained_geometry_count'] == 1
    assert result['uniquely_retained'][0]['issue_changed']
    b['catch_events']['confirmations'][0]['fit']['cx'] += 1e-12
    result = compare(a, b)
    assert result['unmatched_old_indices'] == result['unmatched_new_indices'] == [1]


def test_duplicate_multiplicity_is_ambiguous_not_arbitrary_pairing():
    a, b = ledger(), ledger()
    a['catch_events']['confirmations'] *= 2
    a['catches_total'] = 2
    result = compare(a, b)
    assert result['retained_geometry_count'] == 1
    assert result['unmatched_old_count'] == 1
    assert result['unmatched_old_indices'] == []
    assert result['uniquely_retained'] == []
    assert result['ambiguous_repeated_geometries'] == [dict(
        old_indices=[1, 2], new_indices=[1], retained_count=1,
        unmatched_old_count=1, unmatched_new_count=0)]


@pytest.mark.parametrize('missing', ['fit', 'color'])
def test_missing_evidence_never_matches(missing):
    a = ledger()
    if missing == 'fit':
        a['catch_events']['confirmations'][0].pop('fit')
    else:
        a['color_enrollment'] = {}
    result = compare(a, deepcopy(a))
    assert result['retained_geometry_count'] == 0
    assert result['unmatchable_old'][0]['reason'] == ('missing_fit' if missing == 'fit'
                                                  else 'missing_color_provenance')


def test_color_provenance_disagreement_never_matches():
    a = ledger()
    a['color_enrollment'] = {'palette': [1]}
    a['catch_events']['confirmations'][0]['evidence_source'] = 'registered_color_cohort'
    b = deepcopy(a)
    b['color_enrollment']['palette'] = [2]
    assert compare(a, b)['retained_geometry_count'] == 0


@pytest.mark.parametrize('mutation', ['source', 'horizon'])
def test_incompatible_ledgers_rejected(mutation):
    a, b = ledger(), ledger()
    if mutation == 'source':
        b['catch_events']['source_sha256'] = 'b'*64
    else:
        b['t'] = 5.
    with pytest.raises(ValueError):
        compare(a, b)


@pytest.mark.parametrize('mutation', ['count', 'source', 'clock', 'fit', 'bool', 'phase'])
def test_incomplete_malformed_ledgers_rejected(tmp_path, mutation):
    a = ledger()
    row = a['catch_events']['confirmations'][0]
    if mutation == 'count':
        a['catches_total'] = 2
    elif mutation == 'source':
        del a['catch_events']['source_sha256']
    elif mutation == 'clock':
        row['source_pts_mode'] = 'unavailable_unverified'
    elif mutation == 'fit':
        del row['fit']['ay']
    elif mutation == 'bool':
        row['fit']['cx'] = True
    else:
        row['phase'] = 'finalize'
    path = tmp_path / 'live_session.json'
    path.write_text(json.dumps(a))
    with pytest.raises(ValueError):
        load_ledger(path)


def profile():
    return dict(schema_version=1, hue=12., hue_halfwidth=12., saturation_min=50.,
                value_min=50., radius_fraction=.05)


def colored_ledger():
    data = ledger()
    data['live_recovery_profiles'] = [profile()]
    data['live_recovery_after'] = 1.
    data['live_recovery_clock'] = 'live_source_relative_seconds'
    data['catch_events']['confirmations'][0]['evidence_source'] = 'registered_color_cohort'
    return data


@pytest.mark.parametrize('mutation', ['empty', 'malformed', 'missing', 'bool', 'activation', 'conflicting_receipt'])
def test_invalid_color_profiles_abstain(mutation):
    a = colored_ledger()
    if mutation == 'empty':
        a['live_recovery_profiles'] = []
    elif mutation == 'malformed':
        a['live_recovery_profiles'] = ['profile.json']
    elif mutation == 'missing':
        del a['live_recovery_profiles']
    elif mutation == 'bool':
        a['live_recovery_profiles'][0]['hue'] = True
    elif mutation == 'activation':
        a['live_recovery_after'] = '1'
    else:
        a['catch_events']['live_recovery_after'] = 2.
    result = compare(a, deepcopy(a))
    assert result['retained_geometry_count'] == 0
    assert result['unmatchable_old'][0]['reason'] == 'missing_color_provenance'


def test_enrollment_and_profile_signatures_ignore_machine_paths():
    a = ledger()
    a['color_enrollment'] = dict(schema_version=1, status='active',
        kind='streaming_prefix_flight_appearance_bank', clock='live_source_relative_seconds',
        before=1., activation_t=1., profiles=[dict(profile=profile(), sample_indices=[0])],
        samples=[dict(profile=profile(), frame_idx=0, t=0.)],
        detections_path='/old/detections.jsonl')
    a['catch_events']['confirmations'][0]['evidence_source'] = 'registered_color_cohort'
    b = deepcopy(a)
    b['color_enrollment']['detections_path'] = '/new/detections.jsonl'
    assert compare(a, b)['retained_geometry_count'] == 1
    b['color_enrollment']['profiles'][0]['profile']['hue'] = 13.
    assert compare(a, b)['retained_geometry_count'] == 0
    b['color_enrollment']['profiles'] = []
    assert compare(b, deepcopy(b))['retained_geometry_count'] == 0


def test_valid_registered_profiles_match():
    a = colored_ledger()
    assert compare(a, deepcopy(a))['retained_geometry_count'] == 1


@pytest.mark.parametrize('cross_ledger', [False, True])
@pytest.mark.parametrize('conflict', ['same_frame', 'same_pts', 'reverse_pts'])
def test_native_frame_mapping_rejects_conflicts(tmp_path, cross_ledger, conflict):
    a, b = ledger(), ledger()
    row = b['catch_events']['confirmations'][0]
    if conflict == 'same_frame':
        row.update(source_pts_s=2., state_t=2.)
    elif conflict == 'same_pts':
        row['frame_idx'] = 4
    else:
        row.update(frame_idx=4, source_pts_s=2., state_t=2.)
    with pytest.raises(ValueError):
        if cross_ledger:
            compare(a, b)
        else:
            a['catch_events']['confirmations'] += b['catch_events']['confirmations']
            a['catches_total'] = 2
            path = tmp_path / 'live_session.json'
            path.write_text(json.dumps(a))
            load_ledger(path)


def test_feed_finalize_can_share_last_frame(tmp_path):
    a = ledger()
    a['t'] = 3.
    final = deepcopy(a['catch_events']['confirmations'][0])
    final['phase'] = 'finalize'
    a['catch_events']['confirmations'].append(final)
    a['catches_total'] = 2
    path = tmp_path / 'live_session.json'
    path.write_text(json.dumps(a))
    loaded = load_ledger(path)
    assert compare(loaded, loaded)['retained_geometry_count'] == 2


def test_equal_eight_counts_can_hide_a_geometry_swap():
    a = ledger()
    a['catch_events']['confirmations'] = [deepcopy(a['catch_events']['confirmations'][0])
                                        for _ in range(8)]
    a['catches_total'] = 8
    for index, row in enumerate(a['catch_events']['confirmations']):
        row['fit']['cx'] = index / 10
    b = deepcopy(a)
    b['catch_events']['confirmations'][0]['fit']['cx'] = .9
    result = compare(a, b)
    assert result['old_count'] == result['new_count'] == 8
    assert result['retained_geometry_count'] == 7
    assert result['unmatched_old_indices'] == result['unmatched_new_indices'] == [1]
