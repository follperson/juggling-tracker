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
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    choices = []
    for (_, _, w, h, area), center in zip(stats[1:], centers[1:]):
        if min(w, h) < radius or max(w, h) > 4 * radius or not radius**2 <= area <= 9 * radius**2:
            continue
        point = center + [left, top]
        if np.linalg.norm(point - predicted) <= 2 * radius:
            choices.append(point)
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


def _verify(
    video: str | Path,
    dets: list[Detection],
    arc: Arc,
    hand: float,
    cfg: AnalyzeConfig,
    to_s: float | None,
    floor_y: float | None,
) -> float | None:
    """Follow the same color past the low point through the end of the take."""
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
        for k, t, frame in reader.frames():
            if to_s is not None and t >= to_s:
                # A cut during a hold could hide a later slip. Only the
                # original end of the recording can establish a terminal save.
                return None
            if k < first.frame_idx:
                continue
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
                nxt = _follow(frame, point + velocity * dt, radius, color)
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
            if floor_y is not None and round(point[1]) >= round(floor_y * size[1]):
                return None
            centers = [size * [d.x, d.y] for d in by_frame[k]]
            distances = [np.linalg.norm(point - center) for center in centers]
            if sum(dist <= 4 * radius for dist in distances) > 1:
                return None
            # A lookalike can stay at the hand while the original slips
            # away behind it and first reappears outside the local search.
            below = _ball_below(frame, centers, point, radius, color, size)
            detected = any(dist <= radius for dist in distances)
            track.append(_Sample(t, *(point / size), detected, below))
        # A short decode or a later disappearing prop cannot establish a
        # terminal hold. A slip can follow even a convincing initial save.
        if (
            not reader.decoded_span
            or reader.decoded_span.frames < reader.info.frame_count
            or max(by_frame) >= reader.decoded_span.frames
        ):
            return None
    if not track or track[-1].t <= arc.t_end or not _saved(track, hand, cfg.resid_tol):
        return None
    if _falls_from_hold(track, arc.ay, *(radius / size)):
        return None
    return track[-1].t


def recover_low_catches(
    video: str | Path,
    detections: list[Detection],
    result: SessionResult,
    cfg: AnalyzeConfig,
    *,
    floor_y: float | None = None,
) -> SessionResult:
    """Try the final loss only. Do not rewrite an earlier interruption in a long run."""
    if not result.runs or result.runs[-1].end_reason != "drop":
        return result
    run = result.runs[-1]
    losses = [d for d in result.drops if d.arc_id in run.arc_ids]
    if len(losses) != 1 or not run.period_s or "bounce" in losses[0].signals:
        return result
    drop = losses[0]
    group = [a for a in result.arcs if a.id in run.arc_ids]
    end = flight_span_end(group, result.hand_line_y)
    if end is None or end > drop.t + run.period_s:
        return result
    arc = next(a for a in group if a.id == drop.arc_id)
    dets = cluster_detections(detections, merge_dist=cfg.cluster_merge_dist)
    confirmed = _verify(video, [d for d in dets if d.confidence > 0], arc, result.hand_line_y,
                        cfg, result.meta.get("analysis_to_s"), floor_y)
    if confirmed is None or confirmed < end:
        return result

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
            "meta": {**result.meta, "low_catch_recovered": arc.id},
        }
    )
    if cfg.estimate_contact_times:
        revised.catches = timed_catches(dets, revised)
    reports = {c.arc_id: c for c in reported_catches(revised)}
    if arc.id not in reports or any(reports.get(c.arc_id) != c for c in reported_catches(result)):
        return result
    return revised
