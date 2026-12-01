"""Causal coordinate-only separation diagnostics; never decides possession or counts."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

LOOKBACK_S = .12
MIN_SPAN_S = .04
HEIGHT_FRACTION = .02


def _number(value, name, *, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    if nonnegative and value < 0:
        raise ValueError(f'{name} must be nonnegative')
    return value


def _point(point):
    if point is None:
        return None
    if set(point) - {'x_px', 'y_px', 'error_px'}:
        raise ValueError('coordinates accept only x_px, y_px and radial error_px')
    x = _number(point['x_px'], 'x_px')
    y = _number(point['y_px'], 'y_px')
    error = point.get('error_px')
    if error is not None:
        error = _number(error, 'error_px', nonnegative=True)
    return x, y, error


def separation_trace(document: dict, *, from_closest_approach: bool = False) -> dict:
    """Compare each row with an earlier observed ball and palm on a continuous trace.

    Points use native displayed pixels, y down. error_px is an absolute radial
    bound, not a standard deviation. Unknown error bounds prevent all decisions.
    Inputs deliberately have no reviewed state, outcome or event timestamp.
    """
    allowed = {'schema_version', 'source_sha256', 'width', 'height', 'clock',
               'source_pts_offset_s', 'focal_id', 'frames'}
    if set(document) - allowed:
        raise ValueError('unsupported input fields; supply coordinates and provenance only')
    if document['schema_version'] != 1:
        raise ValueError('coordinate schema_version must be 1')
    sha = document['source_sha256']
    if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
        raise ValueError('source_sha256 must be lowercase SHA256')
    if document['clock'] != 'session_seconds_zero_at_first_source_pts':
        raise ValueError('unsupported coordinate clock')
    width = _number(document['width'], 'width')
    height = _number(document['height'], 'height')
    if min(width, height) <= 0:
        raise ValueError('image dimensions must be positive')
    offset = _number(document['source_pts_offset_s'], 'source_pts_offset_s')
    threshold = height * HEIGHT_FRACTION
    lookback_s = .25 if from_closest_approach else LOOKBACK_S
    history, rows = [], []
    previous_t, previous_frame = -math.inf, -1
    for frame in document['frames']:
        if set(frame) - {'frame_idx', 't', 'source_pts_s', 'ball', 'palm'}:
            raise ValueError('frame accepts coordinates and native clock only')
        idx = frame['frame_idx']
        if isinstance(idx, bool) or not isinstance(idx, int) or idx <= previous_frame:
            raise ValueError('frame_idx must be strictly increasing nonnegative integers')
        t = _number(frame['t'], 't', nonnegative=True)
        pts = _number(frame['source_pts_s'], 'source_pts_s')
        if t <= previous_t or abs(pts-offset-t) > 1e-5:
            raise ValueError('timestamps must increase and match source PTS offset')
        ball, palm = _point(frame.get('ball')), _point(frame.get('palm'))
        row = dict(frame_idx=idx, t=t, source_pts_s=pts, anchor_frame=None,
                   radial_growth_lower_px=None, relative_down_lower_px=None,
                   relative_motion_upper_px=None, ball_down_lower_px=None,
                   separating=None, downward_separating=None, baseline_ball_down=None,
                   compatible_motion=None)
        rows.append(row)
        if ball is None or palm is None:
            row['status'] = 'missing_ball' if ball is None else 'missing_palm'
            history.clear()
        elif ball[2] is None or palm[2] is None:
            row['status'] = 'missing_uncertainty'
            history.clear()
        else:
            if idx != previous_frame + 1 or t-previous_t > lookback_s:
                history.clear()
            history = [p for p in history if t-p[0] <= lookback_s+1e-9]
            eligible = [p for p in history if t-p[0] >= MIN_SPAN_S-1e-9]
            if eligible:
                anchor = eligible[0]
                if from_closest_approach:
                    # History is chronological, so equal distances retain the earliest row.
                    anchor = min(eligible, key=lambda p: math.dist(p[2][:2], p[3][:2]))
                old_t, old_idx, old_ball, old_palm = anchor
                r = (ball[0]-palm[0], ball[1]-palm[1])
                old_r = (old_ball[0]-old_palm[0], old_ball[1]-old_palm[1])
                error = ball[2]+palm[2]+old_ball[2]+old_palm[2]
                growth = math.hypot(*r)-math.hypot(*old_r)-error
                down = r[1]-old_r[1]-error
                motion = math.hypot(r[0]-old_r[0], r[1]-old_r[1])+error
                baseline = ball[1]-old_ball[1]-ball[2]-old_ball[2]
                row.update(status='measured', anchor_frame=old_idx, anchor_t=old_t,
                           radial_growth_lower_px=growth, relative_down_lower_px=down,
                           relative_motion_upper_px=motion, ball_down_lower_px=baseline,
                           separating=growth > threshold,
                           downward_separating=growth > threshold and down > threshold,
                           baseline_ball_down=baseline > threshold,
                           compatible_motion=motion <= threshold)
            else:
                row['status'] = 'insufficient_history'
            history.append((t, idx, ball, palm))
        previous_t, previous_frame = t, idx
    return dict(schema_version=1, purpose='coordinate_separation_diagnostic_not_event_decisions',
                source_sha256=sha, focal_id=document.get('focal_id'),
                clock=document['clock'], source_pts_offset_s=offset,
                width=width, height=height,
                rule=dict(lookback_s=lookback_s, min_span_s=MIN_SPAN_S,
                          anchor='closest_observed_approach' if from_closest_approach else 'oldest_observation',
                          threshold_height_fraction=HEIGHT_FRACTION, threshold_px=threshold),
                limitations='Manual coordinates and absolute radial bounds are uncalibrated. '
                'Separation can be an ordinary release. Compatible motion does not prove support. '
                'Evidence t is source availability, not online latency. No counts changed.',
                frames=rows)


def export_separation(path: Path, *, from_closest_approach: bool = False) -> dict:
    raw = path.read_bytes()
    result = separation_trace(json.loads(raw), from_closest_approach=from_closest_approach)
    result['coordinates_sha256'] = hashlib.sha256(raw).hexdigest()
    return result


def reviewed_separation(manifest: Path, labels: Path, *, ball_error_px: float | None,
                        palm_error_px: float | None, from_closest_approach: bool = False) -> dict:
    """Score observed centers directly from a paired source gallery export."""
    from juggletrack.eval.focal_track import _checked_review

    _, review, hashes = _checked_review(manifest, labels)
    if review.schema_version != 2:
        raise ValueError("select a paired review with a receiving palm")
    for value in (ball_error_px, palm_error_px):
        if value is not None:
            _number(value, "position error in pixels", nonnegative=True)

    def point(center, error):
        if center is None:
            return None
        return dict(x_px=center.x*review.width, y_px=center.y*review.height, error_px=error)

    document = dict(schema_version=1, source_sha256=review.source_sha256, width=review.width,
                    height=review.height, clock=review.clock, focal_id=review.focal_id,
                    source_pts_offset_s=review.source_pts_offset_s, frames=[
                        dict(frame_idx=f.frame_idx, t=f.t, source_pts_s=f.source_pts_s,
                             ball=point(f.center, ball_error_px),
                             palm=point(f.palm.center, palm_error_px)) for f in review.frames
                    ])
    result = separation_trace(document, from_closest_approach=from_closest_approach)
    result.update(manifest_sha256=hashes[manifest], review_sha256=hashes[labels],
                  review_method=review.review_method, ball_error_px=ball_error_px,
                  palm_error_px=palm_error_px)
    return result
