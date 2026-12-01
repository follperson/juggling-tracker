"""Raw-only backward hypotheses for review; no physical-identity verdict."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

METHOD = dict(version='raw_reverse_beam_v1', confidence=.5, horizon_s=.8,
              max_gap_frames=6, beam_width=48, base_radius_height=.025,
              speed_height_per_s=1.8, missing_cost=.15, fit_points=4,
              compare_window_s=.25, compare_radius_height=.06, compare_min_points=4)


def reverse_hypotheses(detections, anchor_row, width, height):
    """Traverse raw boxes backward; accepts neither arcs nor forward paths.

    Anchor is the final evidence row. Beam score uses only raw local linear
    prediction residuals and missed frames. Distinct paths are retained rather
    than using a nominated incoming fit to select an association.
    """
    anchor = dict(row=anchor_row, **detections[anchor_row].model_dump(mode='json'))
    frames = defaultdict(list)
    for row, d in enumerate(detections):
        if (d.confidence >= METHOD['confidence'] and
                anchor['t']-METHOD['horizon_s'] <= d.t < anchor['t']):
            frames[d.frame_idx].append(dict(row=row, **d.model_dump(mode='json')))
    beam = [(0., [anchor])]
    finished = []
    scale = np.array([width/height, 1.])
    for frame in sorted(frames, reverse=True):
        next_beam = []
        for cost, path in beam:
            previous = path[-1]
            if previous['frame_idx']-frame > METHOD['max_gap_frames']:
                finished.append((cost, path))
                continue
            # Keeping a missing-frame arm avoids forcing a nearby competitor.
            next_beam.append((cost+METHOD['missing_cost'], path))
            old = np.array([previous['x'], previous['y']])*scale
            for d in frames[frame]:
                dt = previous['t']-d['t']
                radius = METHOD['base_radius_height']+METHOD['speed_height_per_s']*dt
                xy = np.array([d['x'], d['y']])*scale
                if np.linalg.norm(xy-old) > radius:
                    continue
                predicted = old
                if len(path) >= 2:
                    recent = path[-METHOD['fit_points']:]
                    ts = np.array([p['t']-previous['t'] for p in recent])
                    xys = np.array([[p['x'], p['y']] for p in recent])*scale
                    velocity = np.linalg.lstsq(
                        np.column_stack([ts, np.ones(len(ts))]), xys, rcond=None)[0][0]
                    predicted = old-velocity*dt
                residual = float(np.linalg.norm(xy-predicted))
                next_beam.append((cost+(residual/radius)**2, path+[d]))
        beam = sorted(next_beam, key=lambda q: (q[0], -len(q[1]),
                      tuple(p['row'] for p in q[1])))[:METHOD['beam_width']]
        if not beam:
            break
    hypotheses = sorted(finished+beam, key=lambda q: (
        q[0]+METHOD['missing_cost']*max(0, q[1][-1]['frame_idx']-min(frames, default=anchor['frame_idx'])),
        -len(q[1]), tuple(p['row'] for p in q[1])))
    return [dict(score=float(cost), observed_path=list(reversed(path)))
            for cost, path in hypotheses[:METHOD['beam_width']]]


def compare_reverse(hypotheses, arcs, nominated_arc_id, width, height):
    """Compare already constructed hypotheses with every temporally overlapping fit."""
    nominated = next(a for a in arcs if a.id == nominated_arc_id)
    out = []
    for rank, hypothesis in enumerate(hypotheses):
        comparisons = []
        for arc in arcs:
            points = [d for d in hypothesis['observed_path'] if
                      max(nominated.t_start, nominated.t_end-METHOD['compare_window_s'],
                          arc.t_start) <= d['t'] <= min(nominated.t_end, arc.t_end)]
            if len(points) < METHOD['compare_min_points']:
                continue
            errors = [float(np.hypot((d['x']-arc.x_at(d['t']))*width/height,
                                    d['y']-arc.y_at(d['t']))) for d in points]
            comparisons.append(dict(arc_id=arc.id, points=len(points),
                                    median_error_height=float(np.median(errors)),
                                    max_error_height=max(errors), rows=[d['row'] for d in points]))
        comparisons.sort(key=lambda q: (q['median_error_height'], q['arc_id']))
        out.append(dict(rank=rank, score=hypothesis['score'],
                        rows=[d['row'] for d in hypothesis['observed_path']],
                        observed_path=hypothesis['observed_path'], fits=sorted(comparisons,
                            key=lambda q: q['median_error_height'])))
    return dict(method=dict(METHOD), nominated_arc_id=nominated_arc_id,
                physical_identity='unresolved', hypotheses=out,
                limitation='Raw local motion can switch props; agreement is geometric, not identity proof.')
