"""Experimentally verify a low save from the prop's motion in the source frames."""

from collections import defaultdict
from itertools import groupby
from math import hypot
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from juggletrack.analyze import AnalyzeConfig
from juggletrack.detect.cluster import cluster_detections
from juggletrack.events import CATCH_EXTRAPOLATION_MARGIN, FLOOR_MARGIN
from juggletrack.events.catches import derive_events, hand_line_crossings, reported_catches
from juggletrack.events.contact_motion import timed_catches
from juggletrack.events.runs import flight_span_end
from juggletrack.types import Arc, Detection, SessionResult
from juggletrack.video.reader import VideoReader


class _Sample(NamedTuple):
    t: float
    x: float
    y: float
    detected: bool
    below: tuple[float, float] | None = None


def _centers(mask: np.ndarray, radius: int, left: int, top: int) -> list[np.ndarray]:
    """Centers of connected regions consistent with the incoming prop's size."""
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [
        center + [left, top]
        for (_, _, w, h, area), center in zip(stats[1:], centers[1:])
        if min(w, h) >= radius and max(w, h) <= 4 * radius and radius**2 <= area <= 9 * radius**2
    ]


def _second_prop(
    frame: np.ndarray, point: np.ndarray, left: float, right: float, radius: int, color: np.ndarray,
) -> bool:
    """Look below the lift for a slipping ball even when the detector missed it."""
    x = max(0, int(left) - 4 * radius)
    y = max(0, int(point[1]) - 2 * radius)
    roi = frame[y:, x:int(right) + 4 * radius + 1]
    distance = np.abs(roi - color).max(axis=-1)
    contrast = np.percentile(distance, 25)
    if not contrast:
        return True
    return any(
        other[1] > point[1] + radius and np.linalg.norm(other - point) > 2 * radius
        for other in _centers(distance <= contrast / 2, radius, x, y)
    )


def _follow(
    frame: np.ndarray,
    predicted: np.ndarray,
    radius: int,
    color: np.ndarray,
) -> np.ndarray | None:
    """Require a single prop-sized region near the predicted center."""
    x, y = np.rint(predicted).astype(int)
    pad = 5 * radius
    height, width = frame.shape[:2]
    if not (0 <= x < width and 0 <= y < height):
        return None
    # A low hand can stay in view while the background around it runs
    # out. Keep the true crop origin when mapping centers back to pixels.
    left, top = max(0, x - pad), max(0, y - pad)
    roi = frame[top : y + pad + 1, left : x + pad + 1]
    distance = np.abs(roi - color).max(axis=-1)
    # Compare against the local background, keeping the original color
    # fixed so we cannot gradually adapt to a hand that occludes the ball.
    contrast = np.percentile(distance, 25)
    if not contrast:
        return None
    mask = distance <= contrast / 2
    # A partial prop could leave the frame and be replaced by another.
    # Do not let a fragment at the edge count as a full, isolated ball.
    if (
        (left == 0 and mask[:, 0].any())
        or (top == 0 and mask[0].any())
        or (x + pad >= width - 1 and mask[:, -1].any())
        or (y + pad >= height - 1 and mask[-1].any())
    ):
        return None
    choices = [p for p in _centers(mask, radius, left, top)
               if np.linalg.norm(p - predicted) <= 2 * radius]
    return choices[0] if len(choices) == 1 else None


def _saved(track: list[_Sample], hand: float, tol: float) -> bool:
    """Require smooth braking, a lift and a settled hold backed by the detector."""
    if len(track) < 7:
        return False
    ys = np.array([p.y for p in track])
    bottom = int(ys.argmax())
    low = track[bottom]
    if bottom < 3 or low.y <= hand + FLOOR_MARGIN or len(track) - bottom < 4:
        return False
    if sum(p.detected for p in track[:bottom]) < 2:
        return False
    # A bounce can reach the hand line again. It reverses abruptly at
    # impact, unlike a ball that slows down over multiple frames.
    speeds = np.diff(ys) / np.diff([p.t for p in track])
    if not speeds[bottom - 3] > speeds[bottom - 2] > speeds[bottom - 1] >= 0:
        return False
    down, up = ys[: bottom + 1], ys[bottom:]
    if (
        np.max(np.maximum.accumulate(down) - down) > tol
        or np.max(up - np.minimum.accumulate(up)) > tol
    ):
        return False
    last = track[-1]
    rest = [p for p in track[bottom + 1 :] if last.t - p.t <= CATCH_EXTRAPOLATION_MARGIN]
    if last.t - low.t < CATCH_EXTRAPOLATION_MARGIN or sum(p.detected for p in rest) < 3:
        return False
    return abs(low.x - last.x) >= tol and all(
        abs(p.y - hand) <= tol and hypot(last.x - p.x, last.y - p.y) <= tol for p in rest
    )


def _ball_below(
    frame: np.ndarray,
    centers: list[np.ndarray],
    point: np.ndarray,
    radius: int,
    color: np.ndarray,
    size: np.ndarray,
) -> tuple[float, float] | None:
    """Find one matching ball below the local ambiguity check, in the same column."""
    found = None
    for center in centers:
        if abs(center[0] - point[0]) > 2 * radius or center[1] - point[1] <= 4 * radius:
            continue
        other = _follow(frame, center, radius, color)
        if other is None or np.linalg.norm(other - center) > radius:
            continue
        if found is not None:
            return None
        found = tuple(other / size)
    return found


def _falls_from_hold(track: list[_Sample], ay: float, rx: float, ry: float) -> bool:
    """Did a second ball emerge in free fall from the apparent final hold?"""
    if ay <= 0:
        return False
    # Work back to the start of the stationary hold. Use the ball
    # radius on each image axis, so one pixel means the same on both.
    held = track[-1]
    start = len(track) - 1
    while start:
        prior = track[start - 1]
        if hypot((prior.x - held.x) / rx, (prior.y - held.y) / ry) > 1:
            break
        start -= 1

    # Use all consecutive sightings. A passing ball can agree with
    # part of the descent but trace back to a different starting point.
    for visible, group in groupby(track[start:], key=lambda p: p.below is not None):
        if not visible:
            continue
        points = list(group)
        if len(points) < 3:
            continue
        xy = np.array([p.below for p in points])
        if xy[-1, 1] - xy[0, 1] < 2 * ry or np.any(np.diff(xy[:, 1]) <= 0):
            continue

        # Use the incoming flight's gravity. Subtracting its quadratic
        # term leaves a line on both axes. Trace back to zero vertical
        # speed and require that point to lie inside the held prop.
        dt = np.array([p.t - points[0].t for p in points])
        xy[:, 1] -= ay * dt**2
        design = np.column_stack((dt, np.ones_like(dt)))
        velocity, origin = np.linalg.lstsq(design, xy, rcond=None)[0]
        offset = -velocity[1] / (2 * ay)
        if not track[start].t <= points[0].t + offset < points[0].t:
            continue
        x, y = origin + velocity * offset
        if hypot((x - held.x) / rx, (y + ay * offset**2 - held.y) / ry) > 1:
            continue
        residuals = xy - (origin + dt[:, None] * velocity)
        if np.all(np.linalg.norm(residuals / [rx, ry], axis=1) <= 1):
            return True
    return False


def _matches_rethrow(
    track: list[_Sample], rethrow: Arc, hand: float, rising_t: float, rx: float, ry: float,
) -> bool:
    """Require visible braking and a continuous lift into the witnessed toss."""
    if len(track) < 7:
        return False
    ys = np.array([p.y for p in track])
    bottom = int(ys.argmax())
    low = track[bottom]
    if bottom < 3 or low.y <= hand + FLOOR_MARGIN or low.y - ys[-1] < FLOOR_MARGIN:
        return False
    # Use time windows so single-pixel steps at higher frame rates do not
    # look like sudden changes in speed. Compare an early approach, the
    # middle of braking and the final motion into the turnaround.
    times = np.array([p.t - low.t for p in track])
    brake_times = np.linspace(-CATCH_EXTRAPOLATION_MARGIN, 0., 4)
    if times[0] > brake_times[0] or sum(p.detected for p in track[:bottom]) < 2:
        return False
    speeds = np.diff(np.interp(brake_times, times, ys)) / np.diff(brake_times)
    if not (speeds[0] > speeds[1] > speeds[2] >= 0 and speeds[2] <= speeds[0] / 2):
        return False
    down, up = ys[: bottom + 1], ys[bottom:]
    if (np.max(np.maximum.accumulate(down) - down) > ry
            or np.max(up - np.minimum.accumulate(up)) > ry):
        return False
    # During a pickup a ball can sit still before the hand lifts it.
    # Require visible upward displacement within the braking window.
    if low.y - np.interp(CATCH_EXTRAPOLATION_MARGIN, times, ys) < ry:
        return False
    # A fitted flight can absorb the last part of the lift. Compare its
    # established rising portion with the same track above the hand line.
    matches = [p for p in track[bottom + 1 :] if p.t >= rising_t]
    if sum(p.detected for p in matches) < 3:
        return False
    if sum(p.detected for p in track[bottom + 1 :] if p.t < rising_t) < 2:
        return False
    return all(
        hypot((p.x - rethrow.x_at(p.t)) / rx, (p.y - rethrow.y_at(p.t)) / ry) <= 1
        for p in matches
    )


def _verify(
    video: str | Path,
    dets: list[Detection],
    arc: Arc,
    hand: float,
    cfg: AnalyzeConfig,
    to_s: float | None,
    floor_y: float | None,
    *,
    rethrow: Arc | None = None,
) -> float | None:
    """Follow the same color past the low point into the confirmed outcome."""
    roots = hand_line_crossings(arc, hand)
    if not roots or not arc.t_start < arc.apex_t() < roots[1] <= arc.t_end:
        return None
    landing = roots[1]
    matches = [
        d
        for d in dets
        if arc.apex_t() < d.t <= arc.t_end
        and abs(d.t - landing) <= cfg.link_max_dt
        and hypot(d.x - arc.x_at(d.t), d.y - arc.y_at(d.t)) <= cfg.resid_tol
    ]
    if not matches:
        return None
    first = min(matches, key=lambda d: abs(d.t - landing))
    if first.frame_idx < 0:
        return None
    by_frame = defaultdict(list)
    for d in dets:
        if d.frame_idx >= first.frame_idx:
            by_frame[d.frame_idx].append(d)
    track: list[_Sample] = []
    with VideoReader(video) as reader:
        size = np.array([reader.info.width, reader.info.height])
        radius = round(min(size * [first.w, first.h]) / 2)
        if radius < 3 or radius > min(size) / 10:
            return None

        # Follow the entire horizontal sweep of the lift. An identical
        # prop can fall out underneath the low point after the hand moves.
        left = right = first.x * size[0]
        for k, t, frame in reader.frames(wanted=lambda idx, _: idx >= first.frame_idx):
            if to_s is not None and t >= to_s:
                # A cut during a hold could hide a later slip. Only the
                # original end of the recording can establish a terminal save.
                return None
            if any(abs(d.t - t) > 1e-6 for d in by_frame[k]):
                return None
            if k == first.frame_idx:
                point = size * [first.x, first.y]
                x, y = np.rint(point).astype(int)
                m = radius // 2
                if not m <= x < size[0] - m or not m <= y < size[1] - m:
                    return None
                color = np.median(frame[y - m : y + m + 1, x - m : x + m + 1], axis=(0, 1)).astype(
                    np.int16
                )
                velocity = np.array([arc.bx, arc.vy_at(t)]) * size
            else:
                dt = t - track[-1].t
                if not 0 < dt <= cfg.link_max_dt:
                    return None
                predicted = point + velocity * dt
                if rethrow is not None and t >= rethrow.t_start:
                    prior_t = track[-1].t
                    prior = size * [rethrow.x_at(prior_t), rethrow.y_at(prior_t)]
                    outgoing = size * [rethrow.x_at(t), rethrow.y_at(t)]
                    # A hand can accelerate the ball at release. Use the
                    # outgoing fit only when the prior visible center was
                    # already on that path and the next centers are nearby.
                    if (np.linalg.norm(point - prior) <= 2 * radius
                            and np.linalg.norm(predicted - outgoing) <= 4 * radius):
                        predicted = outgoing
                nxt = _follow(frame, predicted, radius, color)
                if nxt is None:
                    return None
                velocity, point = (nxt - point) / dt, nxt
            # Include the seed frame. Compression can shrink a color blob
            # enough to hide clipping, so also check the detected radius.
            if np.any(point <= radius) or np.any(point + radius >= size - 1):
                return None
            # The later floor check skips verified returns. A pickup
            # must not erase a drop. Compare center rows in the source
            # image so a save even one pixel above the floor can pass.
            if floor_y is not None:
                # A quick rethrow has no settled hold. Keep the entire
                # local ambiguity check above the calibrated floor.
                clearance = 4 * radius if rethrow is not None else 0
                if round(point[1]) + clearance >= round(floor_y * size[1]):
                    return None
            centers = [size * [d.x, d.y] for d in by_frame[k]]
            distances = [np.linalg.norm(point - center) for center in centers]
            if sum(dist <= 4 * radius for dist in distances) > 1:
                return None
            # A lookalike can stay at the hand while the original slips
            # away behind it and first reappears outside the local search.
            if rethrow is not None:
                left = min(left, point[0])
                right = max(right, point[0])
                # Abstain even on a partial box. At the floor or behind
                # the hand the second ball may have no intact color blob.
                if any(left - 2 * radius <= x <= right + 2 * radius
                       and y > point[1] + 2 * radius for x, y in centers):
                    return None
                if _second_prop(frame, point, left, right, radius, color):
                    return None
                below = None
            else:
                below = _ball_below(frame, centers, point, radius, color, size)
            detected = any(dist <= radius for dist in distances)
            track.append(_Sample(t, *(point / size), detected, below))
            if rethrow is not None and t >= rethrow.apex_t():
                crossing = hand_line_crossings(rethrow, hand)
                if crossing and _matches_rethrow(track, rethrow, hand, crossing[0], *(radius / size)):
                    return t
                return None
        # A short decode or a later disappearing prop cannot establish a
        # terminal hold. A slip can follow even a convincing initial save.
        if (
            rethrow is not None
            or not reader.decoded_span
            or reader.decoded_span.frames < reader.info.frame_count
            or max(by_frame) >= reader.decoded_span.frames
        ):
            return None
    if not track or track[-1].t <= arc.t_end or not _saved(track, hand, cfg.resid_tol):
        return None
    if _falls_from_hold(track, arc.ay, *(radius / size)):
        return None
    return track[-1].t


def _rethrow_pair(group: list[Arc], hand: float, period: float) -> tuple[Arc, Arc] | None:
    """A single uncredited low arrival followed by a counted final flight."""
    _, catches = derive_events(group, hand)
    counted = {c.arc_id for c in catches}
    outgoing = max(group, key=lambda a: a.t_start)
    if outgoing.id not in counted or not outgoing.t_start < outgoing.apex_t() < outgoing.t_end:
        return None
    incoming = [a for a in group if a.id not in counted and a.y_at(a.t_end) > hand + FLOOR_MARGIN
                and 0 < outgoing.t_start - a.t_end <= 2 * period]
    if len(incoming) != 1:
        return None
    return incoming[0], outgoing


def recover_low_catches(
    video: str | Path,
    detections: list[Detection],
    result: SessionResult,
    cfg: AnalyzeConfig,
    *,
    floor_y: float | None = None,
) -> SessionResult:
    """Verify one low reception in the final run without moving prior reports."""
    if not result.runs:
        return result
    run = result.runs[-1]
    group = [a for a in result.arcs if a.id in run.arc_ids]
    if not run.period_s or not group:
        return result
    losses = [d for d in result.drops if d.arc_id in run.arc_ids]
    rethrow = None
    if run.end_reason == "drop":
        if len(losses) != 1 or "bounce" in losses[0].signals:
            return result
        drop = losses[0]
        end = flight_span_end(group, result.hand_line_y)
        if end is None or end > drop.t + run.period_s:
            return result
        arc = next(a for a in group if a.id == drop.arc_id)
    elif (floor_y is not None and run.end_reason == "stop" and not losses
          and run.catches < run.throws):
        pair = _rethrow_pair(group, result.hand_line_y, run.period_s)
        if not pair:
            return result
        arc, rethrow = pair
        end = run.end_t
    else:
        return result

    dets = cluster_detections(detections, merge_dist=cfg.cluster_merge_dist)
    confirmed = _verify(video, [d for d in dets if d.confidence > 0], arc, result.hand_line_y,
                        cfg, result.meta.get("analysis_to_s"), floor_y, rethrow=rethrow)
    if confirmed is None or (rethrow is None and confirmed < end):
        return result

    key = "low_rethrow_recovered" if rethrow else "low_catch_recovered"
    # Keep the fitted depth, even where it extends beyond the floor margin.
    # Nothing changed the release sequence, run membership or fitted clocks.
    saved = arc.model_copy(update={"returned_to_hand_t": confirmed})
    _, catches = derive_events([saved], result.hand_line_y, rules=3)
    if not catches:
        return result
    revised_run = run.model_copy(
        update={
            "event_rules": 3,
            "end_reason": "stop",
            "end_t": end,
            "catches": run.catches + 1,
        }
    )
    revised = result.model_copy(
        update={
            "arcs": [saved if a.id == arc.id else a for a in result.arcs],
            "runs": [*result.runs[:-1], revised_run],
            "drops": [d for d in result.drops if d.arc_id != arc.id],
            "catches": None,
            "meta": {**result.meta, key: arc.id},
        }
    )
    if cfg.estimate_contact_times:
        revised.catches = timed_catches(dets, revised)
    reports = {c.arc_id: c for c in reported_catches(revised)}
    if arc.id not in reports or any(reports.get(c.arc_id) != c for c in reported_catches(result)):
        return result
    return revised
