"""Read-only live evidence for a native interval; absence is never a loss label."""
from __future__ import annotations

import math


def validate_timeline_binding(timeline: dict, source_hash: str, detections_hash: str, *,
                              require_all_file_clocks: bool = False) -> None:
    validate_replay_timeline(timeline, source_hash, detections_hash,
                             require_all_file_clocks=require_all_file_clocks)
    if timeline.get('detector_source_binding') != 'verified_detector_source':
        raise ValueError('malformed or unbound provisional timeline: detector source binding missing')


def validate_replay_timeline(timeline: dict, source_hash: str, detections_hash: str, *,
                             require_all_file_clocks: bool = True) -> None:
    """Check stream identity and clock independently of raw detector provenance."""
    if timeline.get('schema_version') != 1:
        raise ValueError('malformed or unbound provisional timeline: schema missing')
    if (timeline.get('source_sha256') != source_hash
            or timeline.get('detections_sha256') != detections_hash):
        raise ValueError('malformed or unbound provisional timeline: source/detections hashes mismatch')
    segments = timeline.get('clock_segments')
    if (timeline.get('event_clock') != 'source_seconds_zero_at_first_frame'
            or not isinstance(segments, list) or not segments
            or not isinstance(segments[0], dict) or segments[0].get('clock_mode') != 'file_pts'
            or (require_all_file_clocks and any(
                not isinstance(s, dict) or s.get('clock_mode') != 'file_pts' for s in segments))
            or not isinstance(timeline.get('source'), str) or not timeline['source']):
        raise ValueError('malformed or unbound provisional timeline: requires source file clock')


def validate_file_position(row: dict) -> None:
    frame = row.get('frame_idx')
    times = (row.get('state_t'), row.get('source_pts_s'))
    if (row.get('clock_mode') != 'file_pts'
            or type(frame) is not int or frame < 0
            or any(type(t) not in (int, float) or not math.isfinite(t) for t in times)):
        raise ValueError('timeline position requires a frame index and finite file clocks')


def summarize_interval_timeline(timeline: dict, pts: list[float], first: int, last: int) -> dict:
    """Validate native positions, then select issue and estimate clocks independently."""
    lo, hi = pts[first]-pts[0], pts[last]-pts[0]

    def in_time(t):
        return t is not None and lo-1e-9 <= t <= hi+1e-9

    def estimate(row):
        t = row.get('estimated_event_t')
        if t is None and isinstance(row.get('candidate'), dict):
            t = row['candidate'].get('estimated_event_t')
        if t is not None and (type(t) not in (int, float) or not math.isfinite(t)):
            raise ValueError('timeline estimated event time must be finite')
        return t

    def position(row):
        validate_file_position(row)
        idx = row['frame_idx']
        if (idx >= len(pts) or abs(row['source_pts_s']-pts[idx]) > 1e-5
                or abs(row['state_t']-(pts[idx]-pts[0])) > 1e-5):
            raise ValueError('timeline position disagrees with native source PTS/session time')
        if row.get('phase') not in ('feed', 'finalize'):
            raise ValueError('timeline row requires feed or finalize phase')
        if ('finalized_only' in row
                and row['finalized_only'] is not (row['phase'] == 'finalize')):
            raise ValueError('timeline confirmation phase and finalized_only flag disagree')

    def rows(block, key):
        value = block.get(key, [])
        if not isinstance(value, list) or any(not isinstance(r, dict) for r in value):
            raise ValueError(f'invalid timeline {key} rows')
        return value

    def selected(row):
        t = estimate(row)
        issued = first <= row['frame_idx'] <= last
        estimated = in_time(t)
        if not (issued or estimated):
            return None
        return dict(row, estimated_event_t=t, issue_in_interval=issued,
                    estimate_in_interval=estimated)

    provisional = timeline.get('provisional')
    if provisional is not None and not isinstance(provisional, dict):
        raise ValueError('invalid timeline provisional block')
    status = ('not_recorded' if provisional is None else
              'snapshots_not_recorded' if 'snapshots' not in provisional else 'recorded')
    snapshots = rows(provisional or {}, 'snapshots')
    transitions = rows(provisional or {}, 'transitions')
    if 'confirmations' not in timeline:
        raise ValueError('interval live timeline requires an explicit confirmations array')
    confirmations = rows(timeline, 'confirmations')
    unpositioned_receipts = []
    if type(timeline.get('frames_processed')) is int and timeline['frames_processed'] == 0:
        # finalize() still analyzes an empty buffer and the producer records its
        # empty candidate set. It is a closure receipt, not a native-frame sample.
        if (transitions or confirmations or rows(provisional or {}, 'episodes')
                or timeline.get('hud_drop_changes', []) != []
                or any(type(timeline.get(k, 0)) is not int or timeline.get(k, 0) != 0
                       for k in ('last_hud_drops_total', 'final_drops_total'))
                or type(timeline.get('final_state_t')) not in (int, float)
                or timeline['final_state_t'] != 0):
            raise ValueError('zero-frame timeline cannot contain events or nonzero final state')
        for row in snapshots:
            if (row.get('phase') == 'finalize' and row.get('clock_mode') == 'file_pts'
                    and 'frame_idx' in row and row['frame_idx'] is None
                    and 'source_pts_s' in row and row['source_pts_s'] is None
                    and type(row.get('state_t')) in (int, float) and row['state_t'] == 0
                    and type(row.get('sequence')) is int and row['sequence'] == 1
                    and row.get('candidates') == [] and estimate(row) is None):
                unpositioned_receipts.append(row)
        if len(unpositioned_receipts) > 1:
            raise ValueError('zero-frame timeline has duplicate empty finalize receipts')
        snapshots = [r for r in snapshots if r not in unpositioned_receipts]
    for row in snapshots + transitions + confirmations:
        position(row)
        estimate(row)
    if any(estimate(r) is None for r in confirmations):
        raise ValueError('timeline confirmation lacks estimated event time')
    for row in transitions:
        if (not isinstance(row.get('action'), str) or row['action'] not in
                ('start', 'update', 'retract', 'confirm', 'expire', 'unmatched_confirmation')):
            raise ValueError('invalid timeline transition action')
        if row['action'] in ('confirm', 'unmatched_confirmation') and estimate(row) is None:
            raise ValueError('timeline confirmation transition lacks estimated event time')
        if row.get('action') == 'start' and (row['phase'] != 'feed' or estimate(row) is None):
            raise ValueError('timeline candidate start requires feed phase and estimated event time')
    seen = set()
    previous_feed_frame = -1
    for row in snapshots:
        sequence = row.get('sequence')
        if type(sequence) is not int or sequence < 0 or sequence in seen:
            raise ValueError('timeline snapshot sequence must be a unique integer')
        seen.add(sequence)
        if row['phase'] == 'feed':
            if row['frame_idx'] <= previous_feed_frame:
                raise ValueError('timeline feed samples must have increasing native frames')
            previous_feed_frame = row['frame_idx']
        candidates = row.get('candidates')
        if not isinstance(candidates, list) or any(not isinstance(c, dict) for c in candidates):
            raise ValueError('timeline snapshot requires an explicit candidates array')
        for candidate in candidates:
            if estimate(candidate) is None:
                raise ValueError('timeline candidate lacks estimated event time')
    feed = [r for r in snapshots if r['phase'] == 'feed' and first <= r['frame_idx'] <= last]
    # A finish receipt describes how far this replay ran, not continuous candidate sampling.
    processed = timeline.get('frames_processed')
    extent = 'unknown'
    processed_last = None
    if processed is not None:
        if type(processed) is not int or not 0 <= processed <= len(pts):
            raise ValueError('timeline frames_processed is outside native source')
        processed_last = processed-1 if processed else None
        if processed and (type(timeline.get('final_state_t')) not in (int, float)
                          or not math.isfinite(timeline['final_state_t'])
                          or abs(timeline['final_state_t']-(pts[processed-1]-pts[0])) > 1e-5):
            raise ValueError('timeline final clock disagrees with processed native frame')
        extent = ('ends_before_interval' if processed <= first else
                  'ends_within_interval' if processed <= last else 'reaches_interval_end')
        if any(r['frame_idx'] >= processed for r in snapshots + transitions + confirmations):
            raise ValueError('timeline row extends beyond processed native frames')
    events = [s for row in transitions if (s := selected(row)) is not None]
    confirms = [s for row in confirmations if (s := selected(row)) is not None]
    unique = sorted({r['frame_idx'] for r in feed})
    return dict(
        provisional_trace=status,
        provisional_transitions_trace=('recorded' if provisional is not None
                                   and 'transitions' in provisional else 'not_recorded'),
        interval_feed_snapshot_count=len(feed),
        interval_nonempty_feed_snapshot_count=sum(bool(r['candidates']) for r in feed),
        interval_feed_candidate_count=sum(len(r['candidates']) for r in feed),
        interval_candidates_estimated_in_bracket=sum(in_time(estimate(c)) for r in feed
                                                       for c in r['candidates']),
        sampled_frame_indices=unique, sampled_frame_count=len(unique),
        requested_native_frame_count=last-first+1,
        sample_coverage=('no_feed_samples' if not feed else 'cadence_samples_only'),
        replay_extent=extent, processed_last_frame_idx=processed_last,
        stop_reason=timeline.get('stop_reason'),
        unpositioned_empty_finalize_receipts=unpositioned_receipts,
        feed_snapshots=feed,
        feed_transitions=[r for r in events if r['phase'] == 'feed'],
        feed_confirmations=[r for r in confirms if r['phase'] == 'feed'],
        finalize_snapshots=[dict(r, issue_in_interval=first <= r['frame_idx'] <= last,
                                  estimate_in_interval=any(in_time(estimate(c))
                                                           for c in r['candidates']))
                            for r in snapshots if r['phase'] == 'finalize'
                            and (first <= r['frame_idx'] <= last
                                 or any(in_time(estimate(c)) for c in r['candidates']))],
        finalize_transitions=[r for r in events if r['phase'] == 'finalize'],
        finalize_confirmations=[r for r in confirms if r['phase'] == 'finalize'],
        qualification=('Counts describe explicitly saved cadence samples only. Unobserved frames '
                       'were not checked. No samples or candidates does not establish no physical '
                       'losses. Estimated event time is separate from issue/availability time; '
                       'Provisional starts are diagnostic trace entries, not user-visible drop warnings. '
                       'Finalize entries never appeared in the HUD.'),
    )


def interval_timeline_html(evidence: dict) -> str:
    """A compact normal entry; raw lifecycle detail remains in the manifest."""
    import html

    trace = evidence['provisional_trace']
    count = evidence['interval_feed_snapshot_count']
    if trace != 'recorded':
        status = ('Provisional trace not recorded.' if trace == 'not_recorded' else
                  'Provisional cadence snapshots not recorded.')
    elif not count:
        status = 'No saved feed samples in this interval; candidate presence is unknown.'
    else:
        status = (f'{count} saved feed samples: '
                  f'{evidence["interval_nonempty_feed_snapshot_count"]} with candidates, '
                  f'{evidence["interval_feed_candidate_count"]} candidate observations.')
    extent = {
        'unknown': 'Replay extent unknown.',
        'ends_before_interval': 'Replay stopped before this interval.',
        'ends_within_interval': 'Replay stopped within this interval.',
        'reaches_interval_end': 'Replay reached the interval end.',
    }[evidence['replay_extent']]
    text = (f'<section><h2>Live evidence</h2><p>{status} {extent} '
            f'Samples cover {evidence["sampled_frame_count"]} of '
            f'{evidence["requested_native_frame_count"]} native frames. '
            'Cadence samples do not check every frame or establish physical losses. '
            'Provisional starts are diagnostic trace entries; the app does not show them '
            'as drop warnings.</p>')

    def table(rows, label):
        if not rows:
            return f'<p>{label}: none with issue or estimate in this bracket.</p>'
        cells = []
        for row in rows:
            t = row['estimated_event_t']
            estimate_text = f'{t:.6f}s' if t is not None else 'unrecorded'
            reason = ('issue and estimate' if row['issue_in_interval'] and row['estimate_in_interval']
                      else 'issue only' if row['issue_in_interval'] else 'estimate only')
            cells.append(f'<tr><td>{html.escape(str(row.get("action", "confirmation")))}</td>'
                         f'<td>{row["frame_idx"]}</td><td>{row["state_t"]:.6f}s</td>'
                         f'<td>{estimate_text}</td><td>{reason}</td></tr>')
        return (f'<h3>{label}</h3><table><thead><tr><th>Event</th><th>Issue frame</th>'
                '<th>Issue session time</th><th>Estimated event time</th><th>In bracket</th>'
                '</tr></thead><tbody>' + ''.join(cells) + '</tbody></table>')

    starts = [r for r in evidence['feed_transitions'] if r.get('action') == 'start']
    text += (table(starts, 'Provisional candidate starts')
             if evidence['provisional_transitions_trace'] == 'recorded'
             else '<p>Provisional candidate starts: diagnostic transitions not recorded.</p>')
    text += table(evidence['feed_confirmations'], 'Live counter confirmations')
    final_samples = evidence['finalize_snapshots']
    if final_samples:
        text += (f'<p>Finalize: {len(final_samples)} saved snapshots, '
                 f'{sum(len(r["candidates"]) for r in final_samples)} candidate observations. '
                 'Finalize cannot start provisional candidates.</p>')
    text += table(evidence['finalize_confirmations'], 'End-of-replay confirmations — never in HUD')
    return text + '</section>'
