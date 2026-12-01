"""Opt-in observed detector follow-through proposals; never alter counted events.

Association is provisional. A smooth descent can belong to a carried prop or a
different ball. Missing evidence is explicitly unassessed, never a safe catch.
The accepted fitted arc is an offline input: issuance times describe source
evidence availability, not a measured streaming-counter latency.
"""
from __future__ import annotations

import hashlib
import io
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from juggletrack.events.catches import reported_catches
from juggletrack.types import Detection, SessionResult, run_hand_line

# Frozen on one December phone recording before the saved-stream control pass.
GATE = dict(confidence=.5, seed_window_before=.08, seed_window_after=.04,
            seed_radius_height=.045, lookahead=.4, max_gap_frames=3,
            link_radius_base_height=.025, link_radius_speed_height_per_s=1.8,
            downward_jitter_height=.012, min_points=6, min_span=.15,
            below_line_height=.12, curvature_ratio=.55, min_curvature=.3,
            y_fit_rmse_height=.012, x_fit_rmse_width=.04, fit_last_n=7)


def followthrough_candidates(session: SessionResult, detections: list[Detection],
                             width: int, height: int) -> dict:
    """Inspect actual detector points linked to counted incoming fits, without labels."""
    if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0):
        raise ValueError('native raster dimensions must be positive integers')
    arcs = {a.id: a for a in session.arcs}
    if len(arcs) != len(session.arcs):
        raise ValueError('duplicate arc IDs')
    for a in session.arcs:
        if (not all(math.isfinite(getattr(a, key)) for key in
                    ('t_start', 't_end', 'ay', 'by', 'cy', 'bx', 'cx', 'rmse'))
                or a.t_start > a.t_end):
            raise ValueError('arc coefficients and times must be finite and ordered')
    events = reported_catches(session)
    heights = {i: run_hand_line(run, session.hand_line_y)
               for run in session.runs for i in run.arc_ids}
    if any(not math.isfinite(y) or not 0 <= y <= 1 for y in heights.values()):
        raise ValueError('receiving hand heights must be finite normalized positions')
    by_frame = defaultdict(list)
    previous = (-1, -1.)
    frame_times = {}
    for row, d in enumerate(detections):
        if (type(d.frame_idx) is not int or d.frame_idx < 0 or not math.isfinite(d.t) or d.t < 0
                or not all(math.isfinite(v) and 0 <= v <= 1 for v in
                           (d.x, d.y, d.w, d.h, d.confidence))):
            raise ValueError('detector rows require finite normalized values and source times')
        if d.frame_idx < previous[0] or d.t < previous[1]:
            raise ValueError('detector frames and times must be ordered')
        if d.frame_idx in frame_times and d.t != frame_times[d.frame_idx]:
            raise ValueError('one source frame cannot have conflicting detector timestamps')
        if d.frame_idx > previous[0] and d.t <= previous[1]:
            raise ValueError('successive source frames require increasing detector timestamps')
        frame_times[d.frame_idx] = d.t
        previous = d.frame_idx, d.t
        if d.confidence >= GATE['confidence']:
            by_frame[d.frame_idx].append(dict(row=row, **d.model_dump(mode='json')))
    points = [d for group in by_frame.values() for d in group]
    assessments = []
    for event in events:
        arc = arcs[event.arc_id]
        line = heights[event.arc_id]

        def fitted(t):
            return np.array([arc.x_at(t)*width, arc.y_at(t)*height])

        seeds = [d for d in points
                 if arc.t_end-GATE['seed_window_before'] <= d['t'] <=
                 arc.t_end+GATE['seed_window_after'] and np.linalg.norm(
                     np.array([d['x']*width, d['y']*height])-fitted(d['t'])) <=
                 GATE['seed_radius_height']*height]
        item = dict(arc_id=arc.id, reported_catch_t=event.t,
                    crossing_t=event.crossing_t, hand_line_y=line,
                    status='insufficient_seed', seed=None, observed_path=[], prefix_fits=[],
                    proposal=None)
        assessments.append(item)
        if not seeds:
            continue
        seed = max(seeds, key=lambda d: (d['t'], -np.linalg.norm(
            np.array([d['x']*width, d['y']*height])-fitted(d['t']))))
        item['seed'] = seed
        path = [seed]
        item['observed_path'] = path
        item['status'] = 'insufficient_observations'
        frames = [f for f, t in frame_times.items() if seed['t'] < t <=
                  event.t+GATE['lookahead']]
        for frame in frames:
            previous = path[-1]
            if frame-previous['frame_idx'] > GATE['max_gap_frames']:
                break
            candidates = [d for d in by_frame[frame] if d['y'] >=
                          previous['y']-GATE['downward_jitter_height']]
            if not candidates:
                continue
            t = candidates[0]['t']
            dt = t-previous['t']
            old = np.array([previous['x']*width, previous['y']*height])
            predicted = old+fitted(t)-fitted(previous['t'])
            if len(path) >= 3:
                recent = path[-3:]
                ts = np.array([d['t']-previous['t'] for d in recent])
                xy = np.array([[d['x']*width, d['y']*height] for d in recent])
                coefficients = np.linalg.lstsq(np.array([ts, np.ones(len(ts))]).T,
                                               xy, rcond=None)[0]
                predicted = old+coefficients[0]*dt
            candidates = [d for d in candidates if np.linalg.norm(
                np.array([d['x']*width, d['y']*height])-old) <= height*(
                    GATE['link_radius_base_height']+GATE['link_radius_speed_height_per_s']*dt)]
            if not candidates:
                continue
            path.append(min(candidates, key=lambda d: np.linalg.norm(
                np.array([d['x']*width, d['y']*height])-predicted)))
            recent = path[-GATE['fit_last_n']:]
            span = recent[-1]['t']-recent[0]['t']
            if len(recent) < GATE['min_points'] or span < GATE['min_span']:
                continue
            ts = np.array([d['t']-recent[0]['t'] for d in recent])
            ys = np.array([d['y'] for d in recent])
            xs = np.array([d['x'] for d in recent])
            quadratic = np.array([ts*ts, ts, np.ones(len(ts))]).T
            cy = np.linalg.lstsq(quadratic, ys, rcond=None)[0]
            y_rmse = float(np.sqrt(np.mean((quadratic@cy-ys)**2)))
            linear = np.array([ts, np.ones(len(ts))]).T
            cx = np.linalg.lstsq(linear, xs, rcond=None)[0]
            x_rmse = float(np.sqrt(np.mean((linear@cx-xs)**2)))
            below = path[-1]['y']-line
            flagged = (below >= GATE['below_line_height'] and
                       cy[0] >= max(GATE['min_curvature'], GATE['curvature_ratio']*arc.ay) and
                       y_rmse <= GATE['y_fit_rmse_height'] and x_rmse <= GATE['x_fit_rmse_width'])
            witness = dict(frame_idx=frame, t=t, span_s=span, points=len(recent),
                           below_line_height=below, ay=float(cy[0]), y_rmse=y_rmse,
                           x_rmse=x_rmse, flagged=bool(flagged))
            item['prefix_fits'].append(witness)
            if item['proposal'] is None:
                item['status'] = 'no_observed_flag'
            if flagged and item['proposal'] is None:
                item['status'] = 'review_proposal'
                item['proposal'] = dict(status='unresolved', arc_id=arc.id,
                                        physical_identity='unresolved_may_be_a_different_prop',
                                        reason='observed_detector_descent_after_counted_flight',
                                        issued_t=max(t, arc.t_end, event.t),
                                        evidence_frame_idx=frame, evidence_t=t,
                                        delay_from_report_s=max(t, arc.t_end, event.t)-event.t,
                                        witness=witness)
    coverage = dict(counted_reports=len(assessments),
                    seeded=sum(a['seed'] is not None for a in assessments),
                    fit_supported=sum(bool(a['prefix_fits']) for a in assessments),
                    proposals=sum(a['proposal'] is not None for a in assessments))
    return dict(coverage=coverage, assessments=assessments,
                proposals=[a['proposal'] for a in assessments if a['proposal'] is not None])


def _reverse_summary(reverse, height):
    """Summarize the best raw path. All alternatives still share the same anchor."""
    best = reverse['hypotheses'][0]
    gate = reverse['method']['compare_radius_height']
    target = next((fit for fit in best['fits'] if fit['arc_id'] == reverse['nominated_arc_id']), None)
    near = [fit['arc_id'] for fit in best['fits'] if fit['median_error_height'] <= gate]
    if target is None:
        status = 'insufficient_overlap'
    elif target['median_error_height'] > gate:
        status = 'outside_incoming_fit'
    elif len(near) > 1:
        status = 'near_multiple_fits'
    else:
        status = 'near_incoming_fit'
    return dict(status=status, overlapping_positions=target['points'] if target else 0,
                median_distance_px=target['median_error_height']*height if target else None,
                tolerance_px=gate*height, nearby_arc_ids=near)


def inspect_catch_followthrough(video: Path, analysis: Path, detections: Path) -> dict:
    """Bind all evidence to exact source content, then export unresolved proposals."""
    from juggletrack.data.review import _source_frame_pts
    from juggletrack.detect.template_receptions import _analysis_binding
    from juggletrack.pipeline.offline import check_frames_in_video, parse_detections_jsonl
    from juggletrack.pipeline.source_binding import check_detector_source, sha256_file
    from juggletrack.video.reader import VideoReader

    digest = sha256_file(video)
    analysis_bytes = analysis.read_bytes()
    session = SessionResult.model_validate_json(analysis_bytes)
    analysis_binding = _analysis_binding(session, digest)
    payload = detections.read_bytes()
    detections_digest = hashlib.sha256(payload).hexdigest()
    binding = check_detector_source(detections, video, detections_sha256=detections_digest)
    if sha256_file(video) != digest:
        raise ValueError('source changed during detector binding check')
    if binding != 'verified_detector_source':
        raise ValueError('follow-through inspection requires a source-bound raw detector stream')
    if (session.meta.get('detector_detections_sha256') != detections_digest or
            session.meta.get('detector_detections_filename') != detections.name):
        raise ValueError('accepted analysis does not bind this exact raw detector stream')
    rows = parse_detections_jsonl(io.BytesIO(payload), detections)
    pts = _source_frame_pts(video)
    if not pts or any(not math.isfinite(t) for t in pts) or any(
            b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError('source PTS must be finite and strictly increasing')
    check_frames_in_video(rows, len(pts))
    if any(abs(d.t-(pts[d.frame_idx]-pts[0])) > .002 for d in rows):
        raise ValueError('detector timestamps disagree with original source PTS')
    with VideoReader(video) as reader:
        width, height = reader.info.width, reader.info.height
    if any(session.meta.get(k) != v for k, v in (('width', width), ('height', height))):
        raise ValueError('accepted analysis raster differs from source video')
    result = followthrough_candidates(session, rows, width, height)
    from juggletrack.detect import reverse_identity
    from juggletrack.detect.reverse_identity import compare_reverse, reverse_hypotheses
    for assessment in result['assessments']:
        proposal = assessment['proposal']
        if proposal is None:
            continue
        anchor = next(d for d in assessment['observed_path']
                      if d['frame_idx'] == proposal['evidence_frame_idx'])
        hypotheses = reverse_hypotheses(rows, anchor['row'], width, height)
        reverse = compare_reverse(
            hypotheses, session.arcs, assessment['arc_id'], width, height)
        proposal['reverse_identity'] = reverse
        proposal['reverse_summary'] = _reverse_summary(reverse, height)
        arc = next(a for a in session.arcs if a.id == assessment['arc_id'])
        start = max(arc.t_start, arc.t_end-reverse['method']['compare_window_s'])
        stop = pts[anchor['frame_idx']] + .5
        proposal['suggested_review_frames'] = [
            min(bisect_left(pts, pts[0]+start-1e-7), anchor['frame_idx']),
            bisect_right(pts, stop+1e-7)-1,
        ]
        for hypothesis in hypotheses:
            for point in hypothesis['observed_path']:
                point['source_pts_s'] = pts[point['frame_idx']]
    if sha256_file(video) != digest:
        raise ValueError('source changed during follow-through inspection')
    for a in result['assessments']:
        for d in a['observed_path']:
            d['source_pts_s'] = pts[d['frame_idx']]
    for p in result['proposals']:
        p['issued_source_pts_s'] = pts[0]+p['issued_t']
        evidence_frame = p['evidence_frame_idx']
        p['evidence_source_pts_s'] = pts[evidence_frame]
        # The fitted catch can fall between displayed frames or beyond the clip.
        # Label the first source frame on which all the required times have elapsed.
        index = bisect_left(pts, p['issued_source_pts_s'] - 1e-7, lo=evidence_frame)
        p['issued_frame_idx'] = index if index < len(pts) else None
        p['issued_frame_source_pts_s'] = pts[index] if index < len(pts) else None
    # Store the full set of backward paths once per nomination in proposals.
    for a in result['assessments']:
        if a['proposal'] is not None:
            a['proposal'] = {k: v for k, v in a['proposal'].items() if k != 'reverse_identity'}
    return dict(schema_version=1, purpose='unresolved_catch_followthrough_source_review',
                method='detector_observed_descent_v1', gate=dict(GATE),
                reverse_method='raw_reverse_beam_v1',
                reverse_implementation_sha256=hashlib.sha256(
                    Path(reverse_identity.__file__).read_bytes()).hexdigest(),
                created_at=datetime.now(timezone.utc).isoformat(), source_sha256=digest,
                analysis_sha256=hashlib.sha256(analysis_bytes).hexdigest(),
                detections_sha256=detections_digest, analysis_binding=analysis_binding,
                detector_binding=binding, width=width, height=height,
                clock='session_seconds_zero_at_first_source_pts', source_pts_offset_s=pts[0],
                timestamp_mode='ffprobe_frame_pts_no_fallback',
                implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                limitations=('Review proposals only; associations may switch physical balls or follow '
                             'a carried prop. A real nearby loss may concern a different physical '
                             'flight from the nominated arc; no proposal establishes that the '
                             'nominated catch was false. No flag means no observed flag, never verified retention. '
                             'Accepted fits are offline inputs; issued_t is source evidence availability, '
                             'not measured streaming latency. No event count or outcome is changed.'),
                **result)
