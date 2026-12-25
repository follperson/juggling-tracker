"""Offline one-to-one detection association, without event-core dependencies."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

from juggletrack.types import Detection


@dataclass(frozen=True)
class TrackPoint:
    detection_index: int
    track_id: int
    detection: Detection


def _position(
    history: list[Detection], t: float, method: str, turn_gap_s: float | None = None,
) -> tuple[float, float]:
    last = history[-1]
    if method == "nearest" or len(history) < 2:
        return last.x, last.y
    recent = history[-6:]
    times = np.asarray([d.t - last.t for d in recent])
    linear = np.column_stack((times, np.ones(len(times))))
    xs, ys = np.asarray([[d.x, d.y] for d in recent]).T
    xfit = np.linalg.lstsq(linear, xs, rcond=None)[0]
    yfit = np.linalg.lstsq(linear, ys, rcond=None)[0]
    dt = t - last.t
    x, y = float(xfit @ [dt, 1]), float(yfit @ [dt, 1])
    # Three centers determine a parabola but leave no residual to
    # check. Only propose that turn across a gap when the caller will
    # verify the descent independently.
    early_turn = len(recent) == 3 and turn_gap_s is not None and dt > turn_gap_s
    if len(recent) >= 4 or early_turn:
        ballistic = np.column_stack((times**2, times, np.ones(len(times))))
        fit = np.linalg.lstsq(ballistic, ys, rcond=None)[0]
        # The existing event core's normalized curvature range; this is only
        # an association proposal, never evidence for a throw or catch.
        if 0.05 <= fit[0] <= 4 and np.sqrt(np.mean((ballistic @ fit - ys)**2)) <= .02:
            y = float(fit @ [dt**2, dt, 1])
    return x, y


def associate_detections(
    detections: list[Detection], *, method: Literal["nearest", "motion"] = "motion",
    max_gap_s: float = .2, max_distance: float = .08,
    turn_gap_s: float | None = None,
) -> list[TrackPoint]:
    """Associate observed centers and return one output per original input row.

    Distances use normalized image x/y units. One global assignment per source
    frame maximizes gated pairs then minimizes distance. Unmatched detections
    immediately start new IDs; unmatched tracks live until max_gap_s after
    their last observation. No centers are interpolated and IDs never recycle.
    The fixed-position nearest baseline uses the same assignment and gates.
    With turn_gap_s set, motion can predict from three points over a longer
    gap. The caller must check both sides of the proposed turn.
    """
    if method not in ("nearest", "motion"):
        raise ValueError("method must be nearest or motion")
    if (not math.isfinite(max_gap_s) or max_gap_s <= 0
            or not math.isfinite(max_distance) or max_distance <= 0):
        raise ValueError("max_gap_s and max_distance must be finite and positive")
    if turn_gap_s is not None and (not math.isfinite(turn_gap_s) or turn_gap_s <= 0):
        raise ValueError("turn_gap_s must be finite and positive")
    frames = defaultdict(list)
    for i, d in enumerate(detections):
        if (d.frame_idx < 0 or not all(math.isfinite(v) for v in (d.t, d.x, d.y))):
            raise ValueError(f"invalid detection at row {i}")
        frames[d.frame_idx].append((i, d))
    live: dict[int, list[Detection]] = {}
    next_id = 0
    result = []
    previous_t = -math.inf
    for frame_idx in sorted(frames):
        rows = sorted(frames[frame_idx], key=lambda r: (r[1].x, r[1].y, r[1].confidence, r[0]))
        t = rows[0][1].t
        if t <= previous_t or any(abs(d.t - t) > 1e-6 for _, d in rows):
            raise ValueError("source frames require strictly increasing, consistent timestamps")
        previous_t = t
        live = {i: h for i, h in live.items() if t - h[-1].t <= max_gap_s + 1e-9}
        ids = sorted(live)
        paired = {}
        if ids:
            predicted = np.asarray([_position(live[i], t, method, turn_gap_s) for i in ids])
            current = np.asarray([(d.x, d.y) for _, d in rows])
            distances = np.linalg.norm(predicted[:, None] - current[None, :], axis=2)
            valid = distances <= max_distance
            penalty = (min(distances.shape) + 1) * max_distance
            ii, jj = linear_sum_assignment(np.where(valid, distances, penalty))
            paired = {int(j): ids[i] for i, j in zip(ii, jj) if valid[i, j]}
        for j, (input_idx, d) in enumerate(rows):
            track_id = paired.get(j)
            if track_id is None:
                track_id = next_id
                next_id += 1
                live[track_id] = []
            live[track_id].append(d)
            live[track_id] = live[track_id][-6:]
            result.append(TrackPoint(input_idx, track_id, d))
    return sorted(result, key=lambda p: p.detection_index)
