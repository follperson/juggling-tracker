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
    early, late = diagnostic['issues']
    assert early['timing_category'] == 'early'
    assert early['issue_minus_onset_interval_s'] == pytest.approx([-.3, -.1])
    assert late['timing_category'] == 'late'
    assert late['issue_minus_onset_interval_s'] == pytest.approx([.1, .3])
    counter, = cell(report, COUNTER)['issues']
    assert counter['timing_category'] == 'late'
    assert counter['issue_minus_onset_interval_s'] == pytest.approx([.2, .4])
    assert cell(report, COUNTER)['timing_category'] == 'late'
    assert cell(report, COUNTER)['issue_count'] == 1
    assert report['signals'][DIAGNOSTIC]['role'] == 'diagnostic_only_not_a_user_visible_warning'


@pytest.mark.parametrize('frame,category', [(0, 'early'), (4, 'on_bracket'),
                                            (6, 'on_bracket'), (10, 'late')])
def test_inclusive_trial_and_onset_endpoints(frame, category):
    result = score_warning_trials(timeline(starts=[(frame, 0.5)]), PTS, [LOSS])
    assert cell(result)['timing_category'] == category
    assert cell(result)['issues'][0]['timing_category'] == category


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
    for signal in cell(report, index=1), cell(report, COUNTER, index=1):
        for issue in signal['issues']:
            assert 'timing_category' not in issue
            assert 'issue_minus_onset_interval_s' not in issue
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


def marked_timeline(starts=((7, 0.5),)):
    data = timeline(starts=starts)
    for index, row in enumerate(data['provisional']['transitions']):
        support = dict(t_start=0.1, t_end=0.6, ay=0., by=0., cy=.25,
                       bx=0., cx=.5 + index*.2, n_points=6, rmse=0.)
        row['candidate']['support'] = support
        data['provisional']['episodes'][index]['first'] = deepcopy(row['candidate'])
        for snapshot in data['provisional']['snapshots']:
            if snapshot['frame_idx'] == row['frame_idx']:
                snapshot['candidates'] = [deepcopy(row['candidate'])]
    return data


def source_evidence(data=None, marks=None, pts=PTS):
    marks = marks if marks is not None else [dict(frame_idx=f, x_px=100., y_px=25., radius_px=1.)
                                            for f in (2, 5)]
    result = score_warning_trials(data or marked_timeline(), pts,
                                 [dict(LOSS, source_marks=marks)], source_size=(200, 100))
    return result['trials'][0]['provisional_source_evidence']


def test_source_marks_compare_original_pixels_using_rebased_time_and_first_fit():
    data = marked_timeline()
    # A later saved fit must never replace the first issued candidate.
    data['provisional']['episodes'][0]['latest'] = dict(support=dict(cx=.9))
    evidence = source_evidence(data)
    first = evidence['starts'][0]
    assert first['status'] == 'compatible'
    assert first['supported_mark_count'] == 2
    assert [row['distance_px'] for row in first['marks']] == [0., 0.]
    assert first['marks'][0]['source_pts_s'] == PTS[2]
    assert first['marks'][0]['state_t'] == pytest.approx(.2)


def test_source_marks_compare_each_new_start_independently():
    evidence = source_evidence(marked_timeline(starts=((7, .5), (9, .5))))
    assert evidence['status_counts'] == dict(compatible=1, contradictory=1, inconclusive=0)
    assert evidence['starts'][1]['outside_radius_mark_count'] == 2
    assert evidence['starts'][1]['marks'][0]['distance_px'] == pytest.approx(40.)


def test_source_marks_exclude_future_and_outside_support_and_need_multiple_frames():
    marks = [dict(frame_idx=f, x_px=100., y_px=25., radius_px=1.) for f in (0, 2, 8)]
    first = source_evidence(marks=marks)['starts'][0]
    assert first['status'] == 'inconclusive'
    assert first['supported_mark_count'] == 1
    assert first['outside_support_mark_count'] == first['after_issue_mark_count'] == 1
    assert first['marks'][0]['distance_px'] is None
    assert first['marks'][-1]['distance_px'] is None
    marks[1]['x_px'] = 110.
    assert source_evidence(marks=marks)['starts'][0]['status'] == 'contradictory'


@pytest.mark.parametrize('support', [None, {}, dict(t_start=0., t_end=9.),
                                    dict(t_start=0., t_end=.5, ay=float('nan'))])
def test_missing_or_invalid_first_fit_stays_inconclusive(support):
    data = marked_timeline()
    row = data['provisional']['transitions'][0]
    row['candidate']['support'] = support
    data['provisional']['episodes'][0]['first'] = deepcopy(row['candidate'])
    for snapshot in data['provisional']['snapshots']:
        if snapshot['frame_idx'] == 7:
            snapshot['candidates'] = [deepcopy(row['candidate'])]
    first = source_evidence(data)['starts'][0]
    assert first['status'] == 'inconclusive'
    assert first['missing_evidence_mark_count'] == 2
    assert all(row['distance_px'] is None for row in first['marks'])


def test_variable_native_pts_use_local_arc_time_not_frame_rate():
    pts = [100 + i*i/1000 for i in range(21)]
    data = marked_timeline()
    for block in (data['provisional']['snapshots'], data['provisional']['transitions']):
        for row in block:
            row.update(state_t=pts[row['frame_idx']]-pts[0], source_pts_s=pts[row['frame_idx']])
    row = data['provisional']['transitions'][0]
    row['candidate']['support'].update(t_start=0., t_end=.04, bx=1.)
    data['provisional']['episodes'][0].update(started_t=row['state_t'], first=deepcopy(row['candidate']))
    for snapshot in data['provisional']['snapshots']:
        if snapshot['frame_idx'] == 7:
            snapshot['candidates'] = [deepcopy(row['candidate'])]
    data['final_state_t'] = pts[-1]-pts[0]
    marks = [dict(frame_idx=f, x_px=200*(.5 + pts[f]-pts[0]), y_px=25., radius_px=.001)
             for f in (2, 5)]
    assert source_evidence(data, marks, pts)['starts'][0]['status'] == 'compatible'


@pytest.mark.parametrize('mark', [dict(frame_idx=True, x_px=1, y_px=1, radius_px=1),
    dict(frame_idx=21, x_px=1, y_px=1, radius_px=1),
    dict(frame_idx=1, x_px=200, y_px=1, radius_px=1),
    dict(frame_idx=1, x_px=1, y_px=float('nan'), radius_px=1),
    dict(frame_idx=1, x_px=1, y_px=1, radius_px=0)])
def test_invalid_source_marks_rejected(mark):
    with pytest.raises(ValueError, match='source marks'):
        source_evidence(marks=[mark])


@pytest.mark.parametrize('size', [None, (0, 100), (True, 100), (200., 100), (200,)])
def test_marks_require_verified_dimensions(size):
    with pytest.raises(ValueError, match='dimensions'):
        score_warning_trials(timeline(), PTS, [dict(LOSS, source_marks=[
            dict(frame_idx=1, x_px=1, y_px=1, radius_px=1)])], source_size=size)


def test_optional_marks_preserve_timing_and_unmarked_schema():
    data = marked_timeline()
    plain = score_warning_trials(data, PTS, [LOSS])
    marked = score_warning_trials(data, PTS, [dict(LOSS, source_marks=[
        dict(frame_idx=2, x_px=100, y_px=25, radius_px=1)])], source_size=(200, 100))
    assert 'provisional_source_evidence' not in plain['trials'][0]
    assert marked['signals'] == plain['signals']
    assert marked['trials'][0]['signals'] == plain['trials'][0]['signals']


@pytest.mark.parametrize('missing', ['provisional', 'episodes', 'snapshots', 'transitions'])
def test_missing_diagnostic_telemetry_preserves_unknown_source_counts(missing):
    data = marked_timeline()
    if missing == 'provisional':
        del data['provisional']
    else:
        del data['provisional'][missing]
    evidence = source_evidence(data)
    assert evidence['status'] == 'unscorable'
    assert evidence['recorded_start_count'] is evidence['status_counts'] is None


def test_duplicate_frames_and_empty_marks_rejected():
    mark = dict(frame_idx=2, x_px=100., y_px=25., radius_px=1.)
    for marks in ([], [mark, mark]):
        with pytest.raises(ValueError):
            source_evidence(marks=marks)


def test_marked_collection_preserves_quiet_exposure_and_all_native_issue_frames():
    quiet = dict(id='collection', kind='no_loss', first_frame=5, last_frame=9)
    data = marked_timeline(starts=((7, .1), (9, .5)))
    plain = score_warning_trials(data, PTS, [quiet])
    marks = [dict(frame_idx=f, x_px=100, y_px=25, radius_px=1) for f in (4, 5)]
    marked = score_warning_trials(data, PTS, [dict(quiet, source_marks=marks)], source_size=(200, 100))
    assert marked['unreviewed_frame_ranges'] == [[0, 4], [10, 20]]
    assert marked['signals'] == plain['signals']
    assert cell(marked) == cell(plain)
    assert marked['signals'][DIAGNOSTIC]['no_loss_false_alarm_count'] == 2
    assert [(i['frame_idx'], i['episode_id']) for i in cell(marked)['issues']] == [(7, 1), (9, 2)]
    assert cell(marked, COUNTER)['issues'] == []
    assert marked['trials'][0]['provisional_source_evidence']['status_counts'] == dict(
        compatible=1, contradictory=1, inconclusive=0)


def test_absent_starts_are_not_identity_claims():
    evidence = source_evidence(timeline())
    assert evidence['recorded_start_count'] == 0
    assert evidence['starts'] == []
    assert evidence['status_counts'] == dict(compatible=0, contradictory=0, inconclusive=0)
