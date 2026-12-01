"""Summarize source-reviewed support, separation, and release intervals.

States are reviewer observations, never inferred from relative motion. A rising
ball may be a floor bounce. Neither co-motion nor appearance proves retention.
"""
from __future__ import annotations

import math
from itertools import groupby
from pathlib import Path

from juggletrack.eval.focal_track import VISIBLE_STATES, _checked_review


def reception_intervals(manifest: Path, labels: Path, *, reported_catch_t: float | None = None) -> dict:
    """Export consecutive reviewed state spans with native-pixel paired motion.

    Missing/uncertain marks break spans; no velocity or state transition is
    inferred across them. End timestamps describe source evidence availability,
    not measured online latency. Original event counts are never modified.
    """
    if reported_catch_t is not None and (not math.isfinite(reported_catch_t) or reported_catch_t < 0):
        raise ValueError('reported catch time must be finite and nonnegative')
    _, review, hashes = _checked_review(manifest, labels)
    if review.schema_version != 2:
        raise ValueError('reception intervals need a version 2 review with receiving palm marks')
    spans = []
    for state, group in groupby(review.frames, key=lambda f: f.state):
        frames = list(group)
        first, last = frames[0], frames[-1]
        item = dict(state=state, first_frame=first.frame_idx, last_frame=last.frame_idx,
                    first_t=first.t, evidence_t=last.t, duration_s=last.t-first.t,
                    evidence_after_report_s=None if reported_catch_t is None else last.t-reported_catch_t,
                    reviewed_frames=len(frames), paired_frames=0, motion=None)
        spans.append(item)
        # A palm gap splits measurable segments even inside a visible-state span.
        segments = []
        segment = []
        for frame in frames:
            if state in VISIBLE_STATES and frame.palm.center is not None:
                segment.append(frame)
            else:
                if segment:
                    segments.append(segment)
                segment = []
        if segment:
            segments.append(segment)
        item['paired_frames'] = sum(len(s) for s in segments)
        item['motion'] = []
        for segment in segments:
            a, b = segment[0], segment[-1]
            ball = [(f.center.x*review.width, f.center.y*review.height) for f in segment]
            palm = [(f.palm.center.x*review.width, f.palm.center.y*review.height)
                    for f in segment]
            offsets = [(x-u, y-v) for (x, y), (u, v) in zip(ball, palm)]
            mx = sum(x for x, _ in offsets)/len(offsets)
            my = sum(y for _, y in offsets)/len(offsets)
            lowest = max(range(len(ball)), key=lambda i: ball[i][1])
            item['motion'].append(dict(
                first_frame=a.frame_idx, last_frame=b.frame_idx, points=len(segment),
                duration_s=b.t-a.t,
                ball_displacement_px=[ball[-1][i]-ball[0][i] for i in (0, 1)],
                palm_displacement_px=[palm[-1][i]-palm[0][i] for i in (0, 1)],
                relative_displacement_px=[offsets[-1][i]-offsets[0][i] for i in (0, 1)],
                ball_y_range_px=[min(y for _, y in ball), max(y for _, y in ball)],
                lowest_ball_frame=segment[lowest].frame_idx,
                lowest_ball_t=segment[lowest].t,
                offset_scatter_rms_px=math.sqrt(sum((x-mx)**2+(y-my)**2
                                                   for x, y in offsets)/len(offsets)),
                max_distance_px=max(math.hypot(x, y) for x, y in offsets),
            ))
    transitions = []
    for a, b in zip(review.frames, review.frames[1:]):
        if a.state not in VISIBLE_STATES or b.state not in VISIBLE_STATES or a.state == b.state:
            continue
        transitions.append(dict(
            from_state=a.state, to_state=b.state,
            last_prior_frame=a.frame_idx, first_next_frame=b.frame_idx,
            source_interval_s=[a.t, b.t], evidence_t=b.t,
            evidence_after_report_s=None if reported_catch_t is None else b.t-reported_catch_t,
            interpretation=('reviewed_release' if a.state == 'held' and b.state == 'airborne'
                            else 'reviewed_state_change_not_retention_proof'),
        ))
    return dict(schema_version=1, purpose='reviewed_reception_intervals_not_event_decisions',
                source_sha256=review.source_sha256, manifest_sha256=hashes[manifest],
                review_sha256=hashes[labels], focal_id=review.focal_id,
                receiving_hand=review.receiving_hand, review_method=review.review_method,
                width=review.width, height=review.height, reported_catch_t=reported_catch_t,
                limitations='States come from source review. Co-motion, turnaround and matching '
                'appearance alone do not establish support. Floor bounces can rise again. '
                'Missing individual identity or palm marks remain unmeasured. Evidence times '
                'are source availability, not streaming latency. No counts are changed.',
                spans=spans, transitions=transitions)
