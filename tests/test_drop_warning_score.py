"""Issue time, coverage and reviewed exposure contracts for offline scoring."""
from copy import deepcopy
from collections import Counter

import pytest

from juggletrack.eval.drop_warning import score_warning_trials


PTS = [100 + i / 10 for i in range(21)]
LOSS = dict(id='loss', kind='loss', first_frame=0, last_frame=10,
            onset_first_frame=4, onset_last_frame=6)
NO_LOSS = dict(id='clean', kind='no_loss', first_frame=11, last_frame=20)
DIAGNOSTIC = 'provisional_episode_starts'
COUNTER = 'live_counter_confirmations'


def position(frame, phase='feed'):
    return dict(frame_idx=frame, phase=phase, state_t=PTS[frame]-PTS[0],
                source_pts_s=PTS[frame], clock_mode='file_pts')


def event(frame, estimate=0.5, phase='feed'):
    return dict(position(frame, phase), estimated_event_t=estimate)


def timeline(starts=(), confirmations=()):
    feed_counts = Counter(f for f, _, phase in confirmations if phase == 'feed')
    total = 0
    changes = []
    for frame, count in sorted(feed_counts.items()):
        changes.append(dict(position(frame), previous_total=total, drops_total=total+count))
        total += count
    return dict(
        schema_version=1, source='native.mp4', source_sha256='s', detections_sha256='d',
        detector_source_binding='verified_detector_source',
        event_clock='source_seconds_zero_at_first_frame',
        clock_segments=[dict(position(0), clock_mode='file_pts')],
        frames_processed=len(PTS), final_state_t=PTS[-1]-PTS[0],
        last_hud_drops_total=total, final_drops_total=len(confirmations),
        hud_drop_changes=changes,
        confirmations=[event(f, estimate=t, phase=p) for f, t, p in confirmations],
        provisional=dict(
            snapshots=[dict(position(f), sequence=f+1,
                            candidates=[dict(estimated_event_t=t) for frame, t in starts if frame == f])
                       for f in sorted({0, 5, 10, 15, 20} | {f for f, _ in starts})],
            transitions=[dict(event(f, estimate=t), action='start', episode_id=i+1,
                              candidate=dict(estimated_event_t=t))
                         for i, (f, t) in enumerate(starts)],
            episodes=[dict(id=i+1, started_t=PTS[f]-PTS[0], first=dict(estimated_event_t=t))
                      for i, (f, t) in enumerate(starts)]),
    )


def cell(report, signal=DIAGNOSTIC, index=0):
    return report['trials'][index]['signals'][signal]


def test_issue_clock_not_estimated_clock_and_separate_counter_role():
    data = timeline(starts=[(3, 1.8), (7, 0.5)],
                    confirmations=[(8, 0.3, 'feed'), (9, 0.3, 'finalize')])
    report = score_warning_trials(data, PTS, [LOSS, NO_LOSS])
    diagnostic = cell(report)
    assert diagnostic['timing_category'] == 'early'
    assert diagnostic['issue_count'] == 2
    assert diagnostic['repeated_alarm_count'] == 1
    assert diagnostic['first_issue']['frame_idx'] == 3
    assert diagnostic['first_issue']['issue_minus_onset_interval_s'] == pytest.approx([-0.3, -0.1])
    assert cell(report, COUNTER)['timing_category'] == 'late'
    assert cell(report, COUNTER)['issue_count'] == 1
    assert report['signals'][DIAGNOSTIC]['role'] == 'diagnostic_only_not_a_user_visible_warning'


@pytest.mark.parametrize('frame,category', [(0, 'early'), (4, 'on_bracket'),
                                            (6, 'on_bracket'), (10, 'late')])
def test_inclusive_trial_and_onset_endpoints(frame, category):
    result = score_warning_trials(timeline(starts=[(frame, 0.5)]), PTS, [LOSS])
    assert cell(result)['timing_category'] == category


def test_estimate_only_in_trial_is_not_a_signal_and_finalize_never_counts():
    data = timeline(starts=[(11, 0.5)], confirmations=[(10, 0.5, 'finalize')])
    report = score_warning_trials(data, PTS, [LOSS, NO_LOSS])
    assert cell(report)['timing_category'] == 'no_signal'
    assert cell(report, COUNTER)['timing_category'] == 'no_signal'
    assert cell(report, index=1)['issue_count'] == 1


def test_false_alarm_rate_uses_disjoint_native_exposure_once():
    data = timeline(starts=[(11, 1.2), (20, 0.5)],
                    confirmations=[(11, 1.2, 'feed'), (20, 0.5, 'finalize')])
    report = score_warning_trials(data, PTS, [NO_LOSS, LOSS])
    aggregate = report['signals'][DIAGNOSTIC]
    assert aggregate['no_loss_exposure_s'] == pytest.approx(0.9)
    assert aggregate['no_loss_false_alarm_count'] == 2
    assert aggregate['no_loss_false_alarms_per_minute'] == pytest.approx(2*60/0.9)
    assert report['signals'][COUNTER]['no_loss_false_alarm_count'] == 1


def test_missing_provisional_trace_never_becomes_zero():
    data = timeline()
    del data['provisional']
    report = score_warning_trials(data, PTS, [LOSS, NO_LOSS])
    assert cell(report)['status'] == 'unscorable'
    assert cell(report)['issue_count'] is None
    assert report['signals'][DIAGNOSTIC]['no_loss_false_alarm_count'] is None
    assert report['signals'][DIAGNOSTIC]['no_loss_false_alarms_per_minute'] is None
    assert cell(report, COUNTER)['timing_category'] == 'no_signal'


@pytest.mark.parametrize('missing', ['snapshots', 'transitions'])
def test_partial_provisional_trace_is_unscorable(missing):
    data = timeline()
    del data['provisional'][missing]
    report = score_warning_trials(data, PTS, [LOSS])
    assert cell(report)['status'] == 'unscorable'


def test_no_saved_feed_samples_is_unknown_even_with_empty_transition_array():
    data = timeline()
    data['provisional']['snapshots'] = []
    report = score_warning_trials(data, PTS, [LOSS])
    assert cell(report)['reason'] == 'no_feed_candidate_samples_in_trial'


def test_incomplete_replay_excludes_exposure_instead_of_recording_no_alarm():
    data = timeline()
    data['frames_processed'] = 11
    data['final_state_t'] = PTS[10]-PTS[0]
    data['provisional']['snapshots'] = data['provisional']['snapshots'][:3]
    report = score_warning_trials(data, PTS, [LOSS, NO_LOSS])
    assert cell(report)['status'] == 'scorable'
    assert cell(report, index=1)['status'] == 'unscorable'
    assert report['signals'][COUNTER]['no_loss_exposure_s'] == 0
    assert report['signals'][COUNTER]['no_loss_false_alarm_count'] is None


def test_unknown_replay_extent_is_unscorable():
    data = timeline()
    del data['frames_processed']
    report = score_warning_trials(data, PTS, [LOSS])
    assert cell(report, COUNTER)['status'] == 'unscorable'


@pytest.mark.parametrize('mutation', [
    lambda t: t.pop('confirmations'),
    lambda t: t.update(event_clock='relative_monotonic_seconds_zero_at_first_frame'),
    lambda t: t['clock_segments'].append(dict(clock_mode='fallback')),
    lambda t: t['provisional']['snapshots'][0].update(source_pts_s=99),
    lambda t: t['provisional']['snapshots'][0].update(state_t=1),
    lambda t: t.update(final_state_t=9),
    lambda t: t['provisional']['transitions'].append(dict(event(3), action='start')),
])
def test_invalid_or_untraced_clocks_and_missing_ledger_raise(mutation):
    data = timeline()
    mutation(data)
    with pytest.raises(ValueError):
        score_warning_trials(data, PTS, [LOSS])


@pytest.mark.parametrize('trials', [
    [], [LOSS, LOSS], [dict(LOSS, id='')], [dict(LOSS, kind='guess')],
    [dict(LOSS, first_frame=True)], [dict(LOSS, last_frame=21)],
    [dict(LOSS, first_frame=10)], [dict(LOSS, onset_last_frame=11)],
    [dict(LOSS, onset_first_frame=7)], [dict(LOSS, onset_first_frame=None)],
    [LOSS, dict(NO_LOSS, first_frame=10)],
    [dict(NO_LOSS, onset_first_frame=None)],
])
def test_trial_validation(trials):
    with pytest.raises(ValueError):
        score_warning_trials(timeline(), PTS, trials)


@pytest.mark.parametrize('pts', [[0, 0], [0, float('nan')], [0, True], [1, 0]])
def test_invalid_native_pts(pts):
    with pytest.raises(ValueError):
        score_warning_trials(timeline(), pts, [LOSS])


def test_scoring_does_not_mutate_inputs():
    data = timeline(starts=[(3, 0.5)])
    trials = [deepcopy(LOSS)]
    before = deepcopy((data, trials))
    score_warning_trials(data, PTS, trials)
    assert (data, trials) == before


def test_start_requires_a_matching_saved_candidate_observation():
    data = timeline(starts=[(3, 0.5)])
    for snapshot in data['provisional']['snapshots']:
        snapshot['candidates'] = []
    with pytest.raises(ValueError, match='matching saved feed'):
        score_warning_trials(data, PTS, [LOSS])


def test_episode_cannot_restart_in_a_different_trial():
    data = timeline(starts=[(3, 0.5), (11, 1.2)])
    data['provisional']['transitions'][1]['episode_id'] = 1
    with pytest.raises(ValueError, match='globally distinct'):
        score_warning_trials(data, PTS, [LOSS, NO_LOSS])


@pytest.mark.parametrize('key', ['last_hud_drops_total', 'final_drops_total', 'hud_drop_changes'])
def test_missing_counter_receipts_are_unscorable_not_zero(key):
    data = timeline()
    del data[key]
    result = score_warning_trials(data, PTS, [NO_LOSS])
    assert cell(result, COUNTER)['status'] == 'unscorable'
    assert result['signals'][COUNTER]['no_loss_false_alarm_count'] is None


@pytest.mark.parametrize('mutation', [
    lambda t: t['confirmations'].clear(),
    lambda t: t['confirmations'].append(deepcopy(t['confirmations'][0])),
    lambda t: t.update(last_hud_drops_total=0),
    lambda t: t.update(final_drops_total=0),
    lambda t: t['hud_drop_changes'].clear(),
    lambda t: t['hud_drop_changes'][0].update(previous_total=1),
    lambda t: t['hud_drop_changes'][0].update(frame_idx=14),
    lambda t: t['confirmations'][0].update(hud_updated=False),
])
def test_contradictory_counter_receipts_raise(mutation):
    data = timeline(confirmations=[(15, 1.5, 'feed')])
    mutation(data)
    with pytest.raises(ValueError):
        score_warning_trials(data, PTS, [NO_LOSS])


def test_multiple_counter_increments_in_one_feed_and_finalize_receipt_are_valid():
    data = timeline(confirmations=[(15, 1.2, 'feed'), (15, 1.3, 'feed'), (20, 1.8, 'finalize')])
    result = score_warning_trials(data, PTS, [NO_LOSS])
    assert cell(result, COUNTER)['issue_count'] == 2


@pytest.mark.parametrize('mutation', [
    lambda t: t['provisional']['transitions'].clear(),
    lambda t: t['provisional']['episodes'].clear(),
    lambda t: t['provisional']['episodes'][0].update(started_t=1.6),
    lambda t: t['provisional']['episodes'][0].update(first=dict(estimated_event_t=1.6)),
    lambda t: t['provisional']['episodes'].append(deepcopy(t['provisional']['episodes'][0])),
])
def test_contradictory_diagnostic_episode_receipts_raise(mutation):
    data = timeline(starts=[(15, 1.5)])
    mutation(data)
    with pytest.raises(ValueError):
        score_warning_trials(data, PTS, [NO_LOSS])


def test_missing_episode_receipts_are_unscorable():
    data = timeline(starts=[(15, 1.5)])
    del data['provisional']['episodes']
    result = score_warning_trials(data, PTS, [NO_LOSS])
    assert cell(result)['status'] == 'unscorable'
    assert cell(result)['issue_count'] is None



def test_quiet_time_issue_can_be_delayed_from_an_estimate_outside_trial():
    data = timeline(starts=[(15, 0.5), (20, 1.5)],
                    confirmations=[(15, 0.5, 'feed'), (20, 1.5, 'feed')])
    result = score_warning_trials(data, PTS, [NO_LOSS])
    for signal in (DIAGNOSTIC, COUNTER):
        scored = cell(result, signal)
        assert scored['issue_count'] == 2
        assert scored['first_issue']['estimated_event_t'] == 0.5
        assert scored['no_loss_estimate_inside_trial_issue_count'] == 1
        assert scored['no_loss_estimate_outside_trial_issue_count'] == 1
        total = result['signals'][signal]
        assert total['no_loss_false_alarm_count'] == 2
        assert total['no_loss_exposure_s'] == pytest.approx(0.9)
        assert total['no_loss_false_alarms_per_minute'] == pytest.approx(2*60/0.9)
