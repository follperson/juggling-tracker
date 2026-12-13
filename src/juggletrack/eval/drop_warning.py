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


def _score_signal(rows, trial, pts, reason, *, diagnostic):
    if reason is not None:
        return dict(status='unscorable', reason=reason, issue_count=None,
                    first_issue=None, issues=None, timing_category=None, repeated_alarm_count=None,
                    no_loss_estimate_inside_trial_issue_count=None,
                    no_loss_estimate_outside_trial_issue_count=None)
    issues = []
    for row in rows:
        issue = dict(frame_idx=row['frame_idx'], issue_t=row['state_t'], source_pts_s=row['source_pts_s'],
                     estimated_event_t=row['estimated_event_t'])
        if diagnostic:
            issue['episode_id'] = row['episode_id']
        issues.append(issue)
    first = None
    category = None
    if issues:
        first = {k: v for k, v in issues[0].items() if k != 'episode_id'}
        if trial['kind'] == 'loss':
            start, end = trial['onset_first_frame'], trial['onset_last_frame']
            onset_lo, onset_hi = pts[start] - pts[0], pts[end] - pts[0]
            for issue in issues:
                frame = issue['frame_idx']
                issue['timing_category'] = ('early' if frame < start else
                                            'late' if frame > end else 'on_bracket')
                issue['issue_minus_onset_interval_s'] = [
                    issue['issue_t'] - onset_hi, issue['issue_t'] - onset_lo,
                ]
            category = issues[0]['timing_category']
            interval = issues[0]['issue_minus_onset_interval_s']
            first['issue_minus_onset_first_s'] = interval[1]
            first['issue_minus_onset_last_s'] = interval[0]
            first['issue_minus_onset_interval_s'] = interval.copy()
    elif trial['kind'] == 'loss':
        category = 'no_signal'
    inside = sum(pts[trial['first_frame']]-pts[0] <= row['estimated_event_t']
                 <= pts[trial['last_frame']]-pts[0] for row in rows)
    no_loss = trial['kind'] == 'no_loss'
    return dict(status='scorable', reason=None, issue_count=len(rows), first_issue=first, issues=issues,
                timing_category=category, repeated_alarm_count=max(0, len(rows)-1),
                no_loss_estimate_inside_trial_issue_count=inside if no_loss else None,
                no_loss_estimate_outside_trial_issue_count=len(rows)-inside if no_loss else None)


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


def _checked_source_marks(trials, source_size, frame_count):
    marked = [trial for trial in trials if 'source_marks' in trial]
    if not marked:
        return
    if (not isinstance(source_size, (tuple, list)) or len(source_size) != 2
            or any(type(v) is not int or v <= 0 for v in source_size)):
        raise ValueError('source marks require verified positive source dimensions')
    width, height = source_size
    for trial in marked:
        marks = trial['source_marks']
        if not isinstance(marks, list) or not marks:
            raise ValueError('source_marks must be a nonempty list')
        seen = set()
        for mark in marks:
            if not isinstance(mark, dict):
                raise ValueError('source mark must be an object')
            frame = mark.get('frame_idx')
            values = [mark.get(k) for k in ('x_px', 'y_px', 'radius_px')]
            if (type(frame) is not int or frame in seen
                    or not 0 <= frame < frame_count
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                    or not 0 <= values[0] < width or not 0 <= values[1] < height
                    or values[2] <= 0):
                raise ValueError('source marks require unique native frames and finite in-image centers/radii')
            seen.add(frame)


def _source_mark_evidence(starts, marks, pts, source_size, telemetry_reason):
    """Compare the first issued fit only; spatial compatibility does not identify a ball."""
    from juggletrack.types import Arc

    width, height = source_size
    results = []
    for start in starts:
        candidate = start.get('candidate') or {}
        support = candidate.get('support')
        arc = None
        reason = 'first_issued_fitted_support_not_recorded'
        if isinstance(support, dict):
            fields = ('t_start', 't_end', 'ay', 'by', 'cy', 'bx', 'cx', 'rmse')
            if (all(type(support.get(k)) in (int, float) and math.isfinite(support[k])
                    for k in fields)
                    and type(support.get('n_points')) is int and support['n_points'] > 0
                    and support['rmse'] >= 0
                    and 0 <= support['t_start'] <= support['t_end'] <= start['state_t'] + 1e-9):
                arc = Arc(id=0, **{k: support[k] for k in (*fields, 'n_points')})
                reason = None
            else:
                reason = 'first_issued_fitted_support_invalid_or_extends_after_issue'
        rows = []
        for mark in marks:
            frame = mark['frame_idx']
            t = pts[frame] - pts[0]
            row = dict(mark, source_pts_s=pts[frame], state_t=t,
                       fit_x_px=None, fit_y_px=None, distance_px=None,
                       within_radius=None)
            if frame > start['frame_idx']:
                row['status'] = 'after_issue'
            elif arc is None:
                row['status'] = 'missing_fit_evidence'
            elif not arc.t_start - 1e-9 <= t <= arc.t_end + 1e-9:
                row['status'] = 'outside_observed_fit_support'
            else:
                x, y = arc.x_at(t) * width, arc.y_at(t) * height
                distance = math.hypot(x - mark['x_px'], y - mark['y_px'])
                if not all(math.isfinite(v) for v in (x, y, distance)):
                    row['status'] = 'nonfinite_fit_projection'
                else:
                    row.update(status='supported', fit_x_px=x, fit_y_px=y,
                               distance_px=distance, within_radius=distance <= mark['radius_px'])
            rows.append(row)
        supported = [row for row in rows if row['status'] == 'supported']
        outside = sum(not row['within_radius'] for row in supported)
        # A single coincidence cannot establish compatibility. One explicit
        # contradiction is retained even if other marked frames lack evidence.
        status = ('contradictory' if outside else
                  'compatible' if len(supported) >= 2 else 'inconclusive')
        results.append(dict(
            episode_id=start['episode_id'], issue_frame_idx=start['frame_idx'],
            issue_t=start['state_t'], status=status,
            reason=reason or ('fewer_than_two_supported_distinct_frames'
                              if status == 'inconclusive' else None),
            first_issued_support=(dict(support) if arc is not None else None),
            supported_mark_count=len(supported),
            inside_radius_mark_count=len(supported)-outside,
            outside_radius_mark_count=outside,
            after_issue_mark_count=sum(r['status'] == 'after_issue' for r in rows),
            outside_support_mark_count=sum(r['status'] == 'outside_observed_fit_support' for r in rows),
            missing_evidence_mark_count=sum(r['status'] in
                ('missing_fit_evidence', 'nonfinite_fit_projection') for r in rows),
            marks=rows,
        ))
    return dict(
        status='unscorable' if telemetry_reason else 'scorable', reason=telemetry_reason,
        source_width_px=width, source_height_px=height,
        coordinate_system='original_source_pixels_after_video_rotation',
        rule='compatible_requires_at_least_two_distinct_supported_frames_all_within_reviewer_radii',
        qualification=('Only the first saved fitted arc at each provisional start is compared. '
                       'Marks after issue time or outside observed fit support are excluded. '
                       'Compatibility is conditional on supplied marks and radii and does not establish physical ball identity; contradiction '
                       'means a supported projection falls outside a reviewer uncertainty radius. '
                       'Missing evidence is inconclusive. Confirmations have no fitted-arc attribution. '
                       'No recorded starts does not establish that a physical loss was detected.'),
        recorded_start_count=None if telemetry_reason else len(results),
        saved_start_row_count=len(results),
        status_counts=(None if telemetry_reason else
                       {key: sum(r['status'] == key for r in results)
                        for key in ('compatible', 'contradictory', 'inconclusive')}),
        starts=results,
    )


def score_warning_trials(timeline: dict, pts: list[float], trials: list[dict], *,
                         source_size: tuple[int, int] | None = None) -> dict:
    """Score native issue clocks against frozen reviewed trial/onset boundaries.

    The caller binds the source, detections and review hashes before calling.
    Invalid clocks/structure raise ValueError. Unknown or incomplete replay extent
    and absent diagnostic telemetry yield explicit unscorable cells, never zeros.
    Only scorable no-loss trials contribute to each signal's exposure denominator.
    """
    validate_timeline_binding(timeline, timeline.get('source_sha256'),
                              timeline.get('detections_sha256'), require_all_file_clocks=True)
    return _score_replay(timeline, pts, trials, source_size=source_size)


def _score_replay(timeline, pts, trials, *, source_size):
    """Shared arithmetic after validating the raw or reviewer-assisted replay."""
    ordered = _checked_trials(pts, trials)
    _checked_source_marks(ordered, source_size, len(pts))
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
            item['signals'][signal] = _score_signal(
                rows, trial, pts, reason, diagnostic=signal == 'provisional_episode_starts')
        if 'source_marks' in trial:
            item['provisional_source_evidence'] = _source_mark_evidence(
                starts[bisect_left(start_frames, first):bisect_right(start_frames, last)],
                trial['source_marks'], pts, source_size, diagnostic_reason)
        scored.append(item)
    # Trial bounds are inclusive native frame indices. Unlabelled frames never
    # enter either signal's quiet-exposure denominator.
    unreviewed = []
    next_frame = 0
    for trial in ordered:
        if next_frame < trial['first_frame']:
            unreviewed.append([next_frame, trial['first_frame'] - 1])
        next_frame = trial['last_frame'] + 1
    if next_frame < len(pts):
        unreviewed.append([next_frame, len(pts) - 1])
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
        trials=scored, signals=summary, unreviewed_frame_ranges=unreviewed,
    )
