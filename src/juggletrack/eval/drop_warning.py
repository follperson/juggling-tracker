"""Offline timing of recorded signals in disjoint, source-reviewed trials.

Trial membership is temporal co-occurrence, never physical-event or ball identity.
Provisional starts are diagnostics; only feed confirmations changed the live counter.
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import Counter

from juggletrack.data.drop_interval_timeline import (
    summarize_interval_timeline,
    validate_timeline_binding,
    validate_file_position,
)


SIGNALS = {
    'provisional_episode_starts': 'diagnostic_only_not_a_user_visible_warning',
    'live_counter_confirmations': 'actual_live_counter_confirmation',
}


def _checked_trials(pts, trials):
    if (len(pts) < 2 or any(type(t) not in (int, float) or not math.isfinite(t) for t in pts)
            or any(b <= a for a, b in zip(pts, pts[1:]))):
        raise ValueError('native PTS must be finite and strictly increasing')
    if not isinstance(trials, list) or not trials:
        raise ValueError('trials must be a nonempty list')
    ids = set()
    for trial in trials:
        if not isinstance(trial, dict):
            raise ValueError('each trial must be an object')
        ident = trial.get('id')
        if not isinstance(ident, str) or not ident.strip() or ident in ids:
            raise ValueError('trial ids must be unique nonempty strings')
        ids.add(ident)
        if trial.get('kind') not in ('loss', 'no_loss'):
            raise ValueError('trial kind must be loss or no_loss')
        first, last = trial.get('first_frame'), trial.get('last_frame')
        if (type(first) is not int or type(last) is not int
                or not 0 <= first < last < len(pts)):
            raise ValueError('trial requires 0 <= first_frame < last_frame < native frame count')
        onset = (trial.get('onset_first_frame'), trial.get('onset_last_frame'))
        if trial['kind'] == 'loss':
            if (any(type(f) is not int for f in onset)
                    or not first <= onset[0] <= onset[1] <= last):
                raise ValueError('loss onset bracket must be inside its trial')
        elif any(k in trial for k in ('onset_first_frame', 'onset_last_frame')):
            raise ValueError('no_loss trial cannot contain a loss onset bracket')
    ordered = sorted(trials, key=lambda trial: trial['first_frame'])
    if any(a['last_frame'] >= b['first_frame'] for a, b in zip(ordered, ordered[1:])):
        raise ValueError('reviewed trials must not overlap, including endpoint frames')
    return ordered


def _score_signal(rows, trial, pts, reason):
    if reason is not None:
        return dict(status='unscorable', reason=reason, issue_count=None,
                    first_issue=None, timing_category=None, repeated_alarm_count=None,
                    no_loss_estimate_inside_trial_issue_count=None,
                    no_loss_estimate_outside_trial_issue_count=None)
    issued = rows
    first = None
    category = None
    if issued:
        row = issued[0]
        first = dict(frame_idx=row['frame_idx'], issue_t=row['state_t'],
                     source_pts_s=row['source_pts_s'], estimated_event_t=row['estimated_event_t'])
        if trial['kind'] == 'loss':
            onset_lo = pts[trial['onset_first_frame']] - pts[0]
            onset_hi = pts[trial['onset_last_frame']] - pts[0]
            first['issue_minus_onset_first_s'] = row['state_t'] - onset_lo
            first['issue_minus_onset_last_s'] = row['state_t'] - onset_hi
            first['issue_minus_onset_interval_s'] = [row['state_t'] - onset_hi,
                                                      row['state_t'] - onset_lo]
            category = ('early' if row['frame_idx'] < trial['onset_first_frame'] else
                        'late' if row['frame_idx'] > trial['onset_last_frame'] else 'on_bracket')
    elif trial['kind'] == 'loss':
        category = 'no_signal'
    inside = sum(pts[trial['first_frame']]-pts[0] <= row['estimated_event_t']
                 <= pts[trial['last_frame']]-pts[0] for row in issued)
    no_loss = trial['kind'] == 'no_loss'
    return dict(status='scorable', reason=None, issue_count=len(issued), first_issue=first,
                timing_category=category, repeated_alarm_count=max(0, len(issued)-1),
                no_loss_estimate_inside_trial_issue_count=inside if no_loss else None,
                no_loss_estimate_outside_trial_issue_count=len(issued)-inside if no_loss else None)


def _counter_receipts(timeline, pts):
    confirmations = timeline['confirmations']
    feed = Counter(r['frame_idx'] for r in confirmations if r['phase'] == 'feed')
    for row in confirmations:
        if 'hud_updated' in row and row['hud_updated'] is not (row['phase'] == 'feed'):
            raise ValueError('confirmation phase contradicts HUD update receipt')
    for key, expected in (('last_hud_drops_total', sum(feed.values())),
                          ('final_drops_total', len(confirmations))):
        if key in timeline and (type(timeline[key]) is not int or timeline[key] != expected):
            raise ValueError('confirmation ledger contradicts finish counter totals')
    changes = timeline.get('hud_drop_changes')
    if changes is not None:
        if not isinstance(changes, list) or any(not isinstance(r, dict) for r in changes):
            raise ValueError('invalid HUD counter change ledger')
        total = 0
        previous_frame = -1
        observed = {}
        for row in changes:
            validate_file_position(row)
            frame = row['frame_idx']
            if (frame >= len(pts) or abs(row['source_pts_s']-pts[frame]) > 1e-5
                    or abs(row['state_t']-(pts[frame]-pts[0])) > 1e-5
                    or frame <= previous_frame):
                raise ValueError('HUD counter change has invalid native issue position')
            before, after = row.get('previous_total'), row.get('drops_total')
            if (type(before) is not int or type(after) is not int
                    or before != total or after <= before):
                raise ValueError('HUD counter change totals must be consecutive increases')
            observed[frame] = after-before
            total = after
            previous_frame = frame
        if observed != dict(feed):
            raise ValueError('HUD changes contradict feed confirmation ledger')
    required = ('hud_drop_changes', 'last_hud_drops_total', 'final_drops_total')
    if any(k not in timeline or timeline[k] is None for k in required):
        return 'live_counter_finish_or_hud_receipts_not_recorded'
    return None


def _diagnostic_receipts(timeline):
    provisional = timeline.get('provisional')
    if not isinstance(provisional, dict) or any(
            k not in provisional for k in ('snapshots', 'transitions', 'episodes')):
        return 'provisional_snapshots_or_transitions_or_episodes_not_recorded'
    starts = [r for r in provisional['transitions'] if r.get('action') == 'start']
    ids = [r.get('episode_id') for r in starts]
    if any(type(i) is not int or i <= 0 for i in ids) or len(ids) != len(set(ids)):
        raise ValueError('provisional starts require globally distinct positive episode ids')
    snapshots = {r['frame_idx']: r for r in provisional['snapshots'] if r['phase'] == 'feed'}
    by_id = {r['episode_id']: r for r in starts}
    for row in starts:
        snapshot = snapshots.get(row['frame_idx'])
        if snapshot is None or row.get('candidate') not in snapshot['candidates']:
            raise ValueError('provisional start lacks a matching saved feed candidate snapshot')
    episodes = provisional['episodes']
    if not isinstance(episodes, list) or any(not isinstance(e, dict) for e in episodes):
        raise ValueError('invalid provisional episode receipts')
    seen = set()
    for episode in episodes:
        ident = episode.get('id')
        if type(ident) is not int or ident in seen or ident not in by_id:
            raise ValueError('provisional episodes contradict start transition ids')
        seen.add(ident)
        row = by_id[ident]
        started = episode.get('started_t')
        if (type(started) not in (int, float) or not math.isfinite(started)
                or abs(started-row['state_t']) > 1e-5
                or episode.get('first') != row.get('candidate')):
            raise ValueError('provisional episode receipt contradicts its start transition')
    if seen != set(by_id):
        raise ValueError('provisional episode receipts omit recorded start transitions')
    return None


def score_warning_trials(timeline: dict, pts: list[float], trials: list[dict]) -> dict:
    """Score native issue clocks against frozen reviewed trial/onset boundaries.

    The caller binds the source, detections and review hashes before calling.
    Invalid clocks/structure raise ValueError. Unknown or incomplete replay extent
    and absent diagnostic telemetry yield explicit unscorable cells, never zeros.
    Only scorable no-loss trials contribute to each signal's exposure denominator.
    """
    ordered = _checked_trials(pts, trials)
    validate_timeline_binding(timeline, timeline.get('source_sha256'),
                              timeline.get('detections_sha256'), require_all_file_clocks=True)
    # Validate all native positions once, then index issue frames independently of estimates.
    evidence = summarize_interval_timeline(timeline, pts, 0, len(pts)-1)
    counter_reason = _counter_receipts(timeline, pts)
    diagnostic_trace_reason = _diagnostic_receipts(timeline)
    starts = [r for r in evidence['feed_transitions'] if r.get('action') == 'start']
    confirmations = evidence['feed_confirmations']
    samples = sorted(r['frame_idx'] for r in evidence['feed_snapshots'])
    starts.sort(key=lambda r: r['frame_idx'])
    confirmations.sort(key=lambda r: r['frame_idx'])
    start_frames = [r['frame_idx'] for r in starts]
    confirmation_frames = [r['frame_idx'] for r in confirmations]
    scored = []
    for trial in ordered:
        first, last = trial['first_frame'], trial['last_frame']
        processed = timeline.get('frames_processed')
        extent = ('unknown' if processed is None else
                  'ends_before_interval' if processed <= first else
                  'ends_within_interval' if processed <= last else 'reaches_interval_end')
        incomplete = (None if extent == 'reaches_interval_end'
                      else 'replay_does_not_demonstrate_trial_end_coverage')
        diagnostic_reason = incomplete or diagnostic_trace_reason
        if (diagnostic_reason is None
                and bisect_right(samples, last) == bisect_left(samples, first)):
            diagnostic_reason = 'no_feed_candidate_samples_in_trial'
        item = dict(trial, source_interval_s=[pts[first], pts[last]],
                    exposure_s=pts[last]-pts[first], replay_extent=extent,
                    signals={})
        if trial['kind'] == 'loss':
            item['onset_source_interval_s'] = [pts[trial['onset_first_frame']],
                                                pts[trial['onset_last_frame']]]
        for signal, rows, reason in (
            ('provisional_episode_starts',
             starts[bisect_left(start_frames, first):bisect_right(start_frames, last)],
             diagnostic_reason),
            ('live_counter_confirmations',
             confirmations[bisect_left(confirmation_frames, first):
                           bisect_right(confirmation_frames, last)], incomplete or counter_reason),
        ):
            item['signals'][signal] = _score_signal(rows, trial, pts, reason)
        scored.append(item)
    summary = {}
    for signal, role in SIGNALS.items():
        valid = [t for t in scored if t['signals'][signal]['status'] == 'scorable']
        negative = [t for t in valid if t['kind'] == 'no_loss']
        exposure = sum(t['exposure_s'] for t in negative)
        count = sum(t['signals'][signal]['issue_count'] for t in negative)
        losses = [t for t in valid if t['kind'] == 'loss']
        summary[signal] = dict(
            role=role, scorable_trial_count=len(valid), unscorable_trial_count=len(scored)-len(valid),
            scorable_loss_trial_count=len(losses), scorable_no_loss_trial_count=len(negative),
            loss_timing_counts={k: sum(t['signals'][signal]['timing_category'] == k for t in losses)
                                for k in ('early', 'on_bracket', 'late', 'no_signal')},
            repeated_alarm_count=sum(t['signals'][signal]['repeated_alarm_count'] for t in valid),
            no_loss_false_alarm_count=count if negative else None,
            no_loss_estimate_inside_trial_issue_count=(sum(
                t['signals'][signal]['no_loss_estimate_inside_trial_issue_count'] for t in negative)
                if negative else None),
            no_loss_estimate_outside_trial_issue_count=(sum(
                t['signals'][signal]['no_loss_estimate_outside_trial_issue_count'] for t in negative)
                if negative else None),
            no_loss_exposure_s=exposure,
            no_loss_false_alarms_per_minute=count * 60 / exposure if exposure else None,
        )
    return dict(
        schema_version=1, purpose='offline_reviewed_trial_signal_timing',
        interval_semantics='inclusive_native_frame_instants_exposure_last_pts_minus_first_pts',
        issue_clock='state_t_source_seconds_zero_at_first_frame',
        latency_sign='issue_minus_onset_negative_is_early',
        qualification=('Trial membership means time co-occurrence, not event or ball identity. '
                       'Provisional episode starts are diagnostic only. Feed confirmations are '
                       'live counter decisions. Finalize and estimated event clocks never issue '
                       'warnings. No-loss rates apply only to disjoint scorable reviewed exposure; '
                       'missing telemetry is unscorable. Cadence samples do not observe every frame. '
                       'An issue in reviewed quiet time can be delayed from another event; the '
                       'false-alarm count measures quiet-time alarm burden and does not alone '
                       'prove a false physical loss. Estimate-in-trial counts provide context '
                       'only and do not change issue timing or exposure. '
                       'These reviewed trials do not establish general detection performance.'),
        trials=scored, signals=summary,
    )
