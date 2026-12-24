"""Experimental source check for a counted flight that continues to the floor."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from juggletrack.analyze import AnalyzeConfig
from juggletrack.detect.cluster import cluster_detections
from juggletrack.events import CATCH_EXTRAPOLATION_MARGIN, FLOOR_MARGIN
from juggletrack.events.catches import landing_catches
from juggletrack.types import Arc, ColorRecoveredRun, Detection, SessionResult
from juggletrack.video.reader import VideoReader


# Wait through brief bounces and require a stationary finish. A faster
# pickup gives no verdict. All time gates use the decoded source clock.
_FLOOR_WINDOW = 0.5
_SETTLING_TIME = 0.35
_CORE_COLOR_ERROR = 48
_POSITION_TOLERANCE = 0.01


def _distance(image: np.ndarray, color: np.ndarray) -> np.ndarray:
    return np.abs(image - color).max(axis=2)


def _new_core(delta: np.ndarray, previous: np.ndarray) -> np.ndarray:
    # Maximum difference across BGR channels in 8-bit source pixels.
    return ((delta < _CORE_COLOR_ERROR) & (delta * 1.5 < previous)).astype(np.uint8)


def _core_depth(mask: np.ndarray, radius: int) -> np.ndarray:
    width = 2 * max(1, round(radius / 5)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return cv2.distanceTransform(closed, cv2.DIST_L2, 5)


@dataclass
class _Core:
    center: np.ndarray | None = None
    depth: float = 0.0


def _locate(
    frame: np.ndarray, background: np.ndarray, predicted: np.ndarray, color: np.ndarray, radius: int
) -> _Core | None:
    """Return an empty core for absence and veto ambiguous or invalid searches with None."""
    x, y = np.rint(predicted).astype(int)
    if not 0 <= x < frame.shape[1] or not 0 <= y < frame.shape[0]:
        return None
    pad = 4 * radius
    left, top = max(x - pad, 0), max(y - pad, 0)

    def difference(image: np.ndarray) -> np.ndarray:
        roi = image[top : y + pad + 1, left : x + pad + 1]
        return _distance(roi, color)

    delta = difference(frame)
    # Keep the original color fixed. A similar patch on clothing or on the
    # ground that was already there is not evidence for this flight.
    mask = _new_core(delta, difference(background))
    distance = _core_depth(mask, radius)
    n, labels = cv2.connectedComponents((distance >= 0.6 * radius).astype(np.uint8))
    match = _Core()
    for i in range(1, n):
        region = labels == i
        depth = float(distance[region].max())
        rows, cols = np.nonzero(region & (distance >= 0.75 * depth))
        center = np.array([left + cols.mean(), top + rows.mean()])
        if np.linalg.norm(center - predicted) <= 2 * radius:
            if match.center is not None or depth > 2 * radius:
                return None
            match = _Core(center, depth)
    return match


@dataclass
class _Overlap:
    color: np.ndarray
    center: np.ndarray
    lowest_y: float
    before: np.ndarray
    t: float


@dataclass
class _ProjectedLanding:
    t: float
    region: tuple[slice, slice]

    def competing_prop(
        self, frame: np.ndarray, pos: np.ndarray, color: np.ndarray, radius: int
    ) -> bool:
        # A second prop can already be waiting in the reference image.
        # Subtracting the background here would hide an exchange.
        mask = (_distance(frame[self.region], color) < _CORE_COLOR_ERROR).astype(np.uint8)
        # The crop edge alone must not turn a sliver of clothing into
        # a full core. Count only the visible support inside the region.
        depth = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        y, x = np.nonzero(depth >= radius * 0.6)
        dx = x + self.region[1].start - pos[0]
        dy = y + self.region[0].start - pos[1]
        return bool(np.any(np.hypot(dx, dy) > 2 * radius))


@dataclass
class _Descent:
    arc: Arc
    crossing: float
    hand: tuple[slice, slice]
    before: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    color: np.ndarray
    radius: int
    t: float
    projected_landing: _ProjectedLanding | None = None
    steps: int = 0
    settled: bool = False
    impact: float | None = None
    background: np.ndarray | None = None
    incoming_error: float = 0.0
    separate_arrivals: bool = False
    other_center: np.ndarray | None = None
    competing_approach: bool = False
    overlap: _Overlap | None = None
    reappeared: bool = False

    def _color_error(self, frame: np.ndarray, pos: np.ndarray) -> float:
        x, y = np.rint(pos).astype(int)
        m = self.radius // 2
        patch = frame[max(0, y - m) : y + m + 1, max(0, x - m) : x + m + 1]
        return float(np.abs(np.median(patch, axis=(0, 1)) - self.color).max())

    def _hand_cores(self, frame: np.ndarray) -> np.ndarray:
        new = _new_core(_distance(frame[self.hand], self.color), self.before)
        return cv2.distanceTransform(new, cv2.DIST_L2, 5) >= self.radius * 0.6

    def _hand_points(self, mask: np.ndarray) -> np.ndarray:
        rows, cols = np.nonzero(mask)
        return np.column_stack((cols + self.hand[1].start, rows + self.hand[0].start))

    def _split_at_hand(self, frame: np.ndarray, pos: np.ndarray) -> bool:
        """Did a matching prop stay at the hand as this one fell past?"""
        if self.separate_arrivals:
            return False
        centers = self._hand_points(self._hand_cores(frame))
        diameter = 2 * self.radius
        if self.steps == 0:
            # A prop already separate in the first frame across the hand
            # line can pass nearby without ever joining this flight.
            self.separate_arrivals = bool(np.any(np.linalg.norm(centers - pos, axis=1) > diameter))
            return False
        if self.other_center is not None:
            # A single frame of matching color could be clutter. Require
            # the second core to remain visible as the fall continues.
            above = centers[centers[:, 1] < pos[1] - diameter]
            if np.any(np.linalg.norm(above - self.other_center, axis=1) <= diameter):
                return True
            self.other_center = None
        # Restrict the search to the original hand crop, within one
        # diameter of the crossing horizontally and clear of the fall.
        height, width = frame.shape[:2]
        x = self.arc.x_at(self.crossing) * width
        y = self.arc.y_at(self.crossing) * height
        cx, cy = centers.T
        between = (cy >= y) & (cy < pos[1] - diameter)
        hand = centers[between & (np.abs(cx - x) <= diameter)]
        if len(hand):
            # Ignore color differences already seen on the way into the
            # hand. A clearly better match on the descending branch still
            # supports the original loss.
            other = np.median(frame[hand[:, 1], hand[:, 0]], axis=0)
            hand_error = np.abs(other - self.color).max()
            fall_error = self._color_error(frame, pos)
            if hand_error <= max(self.incoming_error, 1.5 * fall_error):
                self.other_center = hand.mean(axis=0)
        return False

    def _covering_prop(
        self, frame: np.ndarray, previous: np.ndarray, predicted: np.ndarray, t: float
    ) -> _Overlap | None:
        """Require one compact, distinct color over the missing center."""
        x, y = np.rint(predicted).astype(int)
        if not (
            self.hand[0].start <= y < min(self.hand[0].stop, frame.shape[0])
            and self.hand[1].start <= x < min(self.hand[1].stop, frame.shape[1])
        ):
            return None
        color = frame[y, x].astype(np.int16)
        if np.abs(color - self.color).max() < 2 * _CORE_COLOR_ERROR:
            return None
        return _Overlap(color, predicted, -np.inf, _distance(previous[self.hand], color), t)

    def _crossing_prop(
        self,
        t: float,
        frame: np.ndarray,
        previous: np.ndarray,
        predicted: np.ndarray,
        target: np.ndarray | None,
    ) -> bool:
        """Follow both props through one overlap at the receiving hand."""
        if not self.crossing <= t <= self.crossing + CATCH_EXTRAPOLATION_MARGIN:
            return False
        other = self.overlap
        if other is None:
            if (
                self.reappeared
                or self.competing_approach
                or self.separate_arrivals
                or self.other_center is not None
            ):
                return False
            other = self._covering_prop(frame, previous, predicted, t)
            if other is None:
                return False

        # A compressed core can fragment. All its pixels must still fit
        # inside one ball, and its color must remain distinct from ours.
        mask = _new_core(_distance(frame[self.hand], other.color), other.before)
        points = self._hand_points(_core_depth(mask, self.radius) >= self.radius * 0.6)
        if not len(points):
            return False
        center = points.mean(axis=0)
        if np.any(np.linalg.norm(points - center, axis=1) > self.radius):
            return False
        if self.overlap is None:
            # Replace the single pixel seed once, then hold this color fixed.
            color = np.median(frame[points[:, 1], points[:, 0]], axis=0)
            if np.abs(color - self.color).max() < 2 * _CORE_COLOR_ERROR:
                return False
            other.color = color
            other.before = _distance(previous[self.hand], color)
        # At low frame rates a prop can travel more than a diameter per frame.
        travel = np.linalg.norm(self.velocity) * (t - other.t)
        if np.linalg.norm(center - other.center) > max(2 * self.radius, travel):
            return False
        other.center = center
        other.t = t
        other.lowest_y = max(other.lowest_y, center[1])
        self.overlap = other

        if target is None:
            return (
                not self.reappeared
                and not self._hand_cores(frame).any()
                and np.linalg.norm(center - predicted) <= self.radius
            )
        if not self.reappeared and np.linalg.norm(target - predicted) > self.radius:
            return False
        # Both paths must stay visible until the covering prop goes back
        # up and our ball is at least a diameter below it.
        centers = self._hand_points(self._hand_cores(frame))
        if np.any(np.linalg.norm(centers - target, axis=1) > 2 * self.radius):
            return False
        self.reappeared = True
        if other.lowest_y - center[1] >= self.radius and target[1] - center[1] > 2 * self.radius:
            self.overlap = None
        return True

    def _at_rest(self, frame: np.ndarray, pos: np.ndarray, floor: float) -> bool:
        # A held ball can also reappear after a longer occlusion.
        if self._hand_cores(frame).any():
            return False
        if not self.settled:
            self.position = pos
            self.settled = True
        return (
            abs(pos[1] - floor) <= self.radius
            and np.linalg.norm(pos - self.position) <= self.radius
        )

    def center_at(self, t: float, height: int, floor: float) -> np.ndarray:
        dt = t - self.t
        if dt == 0:
            return self.position
        predicted = self.position + self.velocity * dt + [0, self.arc.ay * height * dt * dt]
        predicted[1] = min(predicted[1], floor)
        return predicted

    def follow(self, t: float, frame: np.ndarray, previous: np.ndarray, floor: float) -> bool:
        dt = t - self.t
        if not 0 < dt <= CATCH_EXTRAPOLATION_MARGIN:
            return False
        gravity = self.arc.ay * frame.shape[0]
        if self.background is None:
            predicted = self.center_at(t, frame.shape[0], floor)
            match = _locate(frame, previous, predicted, self.color, self.radius)
            if match is None:
                return False
            if match.center is None or self.overlap is not None:
                if self.projected_landing is not None:
                    return False
                if not self._crossing_prop(t, frame, previous, predicted, match.center):
                    return False
                if match.center is None:
                    # Only actual observations advance the descent or its clock.
                    return True
        else:
            # Once on the floor, compare every frame with the same clear
            # patch from before impact. Allow settling within one diameter.
            match = _locate(frame, self.background, self.position, self.color, self.radius)
            if match is None or match.center is None:
                return False
        pos, depth = match.center, match.depth
        if self.t < self.crossing:
            # The detector may cover only the center of a dark or blurred prop.
            self.radius = max(self.radius, round(depth))
        # A caught ball can reappear at either height while the other
        # one settles. Keep checking until the last frame of confirmation.
        if self.projected_landing is not None:
            if self.projected_landing.competing_prop(frame, pos, self.color, self.radius):
                return False
        if self.impact is not None:
            self.t = t
            if abs(pos[1] - floor) > 2 * self.radius:
                return False
            return t - self.impact < _SETTLING_TIME or self._at_rest(frame, pos, floor)

        velocity = (pos - self.position) / dt
        if velocity[1] < 0.5 * self.velocity[1]:
            return False
        if t < self.crossing and self.projected_landing is None:
            self.incoming_error = max(self.incoming_error, self._color_error(frame, pos))
            # A second matching prop can enter the hand before contact,
            # then take the place of the original under the covering prop.
            centers = self._hand_points(self._hand_cores(frame))
            if np.any(np.linalg.norm(centers - pos, axis=1) > 2 * self.radius):
                self.competing_approach = True
        if t >= self.crossing:
            if abs(pos[0] - self.arc.x_at(t) * frame.shape[1]) > 2 * self.radius:
                return False
            if self.projected_landing is None and self._split_at_hand(frame, pos):
                return False
            self.steps += 1
        if abs(pos[1] - floor) <= 2 * self.radius:
            if self.steps < 4 or t <= self.arc.t_end or self.overlap is not None:
                return False
            if self.projected_landing is not None and t <= self.projected_landing.t:
                return False
            self.impact = t
            self.background = previous
            pos = np.array([pos[0], floor])
        self.velocity = velocity + [0, gravity * dt]
        self.position = pos
        self.t = t
        return True


def _starts(
    result: SessionResult,
    dets: list[Detection],
    ground_y: float,
) -> dict[int, list[tuple[Arc, float, Detection, float | None]]]:
    """Seed only distinct descending observations leading into a counted landing."""
    arcs = {a.id: a for a in result.arcs}
    primary = {
        i for run in result.runs if not isinstance(run, ColorRecoveredRun) for i in run.arc_ids
    }
    starts = defaultdict(list)
    dets = sorted(dets, key=lambda d: d.t)
    times = [d.t for d in dets]
    for catch in landing_catches(result):
        arc = arcs[catch.arc_id]
        if (
            arc.id not in primary
            or arc.returned_to_hand_t is not None
            or not arc.t_start < arc.apex_t() < catch.t
            or ground_y - result.hand_line_y < FLOOR_MARGIN
        ):
            continue
        crossing = catch.t
        projected = None
        if ground_y - result.hand_line_y < 2 * FLOOR_MARGIN:
            # A short selection can put the session hand line too close
            # to the floor. If the fit returned to its launch height well
            # above that line, watch the hand there instead. Keep the
            # original crossing for reporting and require impact after it.
            end_y = arc.y_at(arc.t_end)
            if not (
                0 < catch.t - arc.t_end <= CATCH_EXTRAPOLATION_MARGIN
                and arc.y_at(catch.t) - end_y > FLOOR_MARGIN
                and abs(end_y - arc.y_at(arc.t_start)) <= _POSITION_TOLERANCE
                and ground_y - end_y >= 2 * FLOOR_MARGIN
            ):
                continue
            crossing = arc.t_end
            projected = catch.t
        start = bisect_left(times, crossing - CATCH_EXTRAPOLATION_MARGIN)
        end = bisect_left(times, catch.t)
        anchors = [
            d
            for d in dets[start:end]
            if arc.apex_t() < d.t <= arc.t_end
            and d.confidence > 0
            and np.hypot(d.x - arc.x_at(d.t), d.y - arc.y_at(d.t)) <= _POSITION_TOLERANCE
        ]
        if len(anchors) >= 3 and len({d.frame_idx for d in anchors}) == len(anchors):
            starts[anchors[0].frame_idx].append((arc, crossing, anchors[0], projected))
    return starts


def _trace(
    video: str | Path,
    result: SessionResult,
    dets: list[Detection],
    floor_y: float,
) -> dict[int, float]:
    starts = _starts(result, dets, floor_y)
    if not starts:
        return {}
    by_frame = defaultdict(list)
    for d in dets:
        by_frame[d.frame_idx].append(d)
    found = {}
    # Two simultaneous fits can share one set of detections. Do not use
    # one resting spot to remove both credits.
    ambiguous = set()
    recent_landings = deque()
    # The boxes already showed these balls fall past the hand. A path that
    # meets one of them there follows a loss that counts for another flight.
    counted = {d.arc_id for d in result.drops}
    missed = [a for a in result.arcs if a.missed_fall_t is not None and a.id in counted]
    active: list[_Descent] = []
    with VideoReader(video) as reader:
        w, h = reader.info.width, reader.info.height
        # The prop can occupy overlapping pixels in consecutive frames.
        # Compare to two frames back when available, without retaining a video.
        recent = deque(maxlen=2)
        stop = result.meta.get("analysis_to_s")
        for k, t, frame in reader.frames():
            if stop is not None and t >= stop:
                break
            if any(abs(d.t - t) > 1e-6 for d in by_frame.get(k, ())):
                return {}
            falling = [
                np.array([a.missed_fall_x * w, a.missed_fall_y * h])
                for a in missed
                if abs(a.missed_fall_t - t) <= 1e-6
            ]
            tracks = []
            for path in active:
                # On impact, following the ball moves its position to the floor.
                expected = path.center_at(t, h, h * floor_y)
                if not path.follow(t, frame, recent[0], h * floor_y):
                    continue
                if any(np.linalg.norm(expected - ball) <= 2 * path.radius for ball in falling):
                    continue
                boxes = by_frame.get(k, ())
                if path.impact is None and len(boxes) > 1:
                    # During an overlap the last measured position is stale.
                    center = path.center_at(t, h, h * floor_y)
                    nearby = sum(
                        np.linalg.norm(center - [d.x * w, d.y * h]) <= 2 * path.radius
                        for d in boxes
                    )
                    if nearby > 1:
                        continue
                if path.impact is not None and t - path.impact >= _FLOOR_WINDOW:
                    while recent_landings and recent_landings[0][0] < path.impact:
                        recent_landings.popleft()
                    for _, other_id, center, radius in recent_landings:
                        if np.linalg.norm(path.position - center) <= path.radius + radius:
                            ambiguous.update((path.arc.id, other_id))
                    recent_landings.append((t, path.arc.id, path.position, path.radius))
                    found[path.arc.id] = t
                else:
                    tracks.append(path)
            active = tracks
            for arc, crossing, first, projected in starts.get(k, ()):
                radius = round(min(first.w * w, first.h * h) / 2)
                x, y = round(first.x * w), round(first.y * h)
                if not 3 <= radius <= min(h, w) / 10:
                    continue
                m = radius // 2
                if not m <= x < w - m or not m <= y < h - m:
                    continue
                patch = frame[y - m : y + m + 1, x - m : x + m + 1]
                color = np.median(patch, axis=(0, 1)).astype(np.int16)
                velocity = np.array([arc.bx * w, arc.vy_at(t) * h])
                cx, cy = round(arc.x_at(crossing) * w), round(arc.y_at(crossing) * h)
                side = 6 * radius
                if not 0 <= cx < w or not 0 <= cy < h:
                    continue
                hand = (slice(max(0, cy - side), cy + side), slice(max(0, cx - side), cx + side))
                # Include both possible hand heights in the exchange check.
                landing = None
                if projected is not None:
                    ex, ey = round(arc.x_at(projected) * w), round(arc.y_at(projected) * h)
                    region = (
                        slice(max(0, cy - side), ey + side),
                        slice(max(0, min(cx, ex) - side), max(cx, ex) + side),
                    )
                    landing = _ProjectedLanding(projected, region)
                before = _distance(frame[hand], color)
                active.append(
                    _Descent(
                        arc, crossing, hand, before, np.array([x, y]), velocity, color, radius, t,
                        projected_landing=landing,
                    )
                )
            recent.append(frame)
    return {key: t for key, t in found.items() if key not in ambiguous}


def check_floor(
    video: str | Path,
    detections: list[Detection],
    result: SessionResult,
    floor_y: float,
    cfg: AnalyzeConfig,
) -> SessionResult:
    """Remove only a witnessed loss, preserving every other fit and reported time."""
    from juggletrack.events.drops import detect_drops

    dets = cluster_detections(detections, merge_dist=cfg.cluster_merge_dist)
    found = _trace(video, result, dets, floor_y)
    if not found:
        return result
    arcs = [
        a.model_copy(update={"floor_rest_t": found[a.id]}) if a.id in found else a
        for a in result.arcs
    ]
    runs = []
    for run in result.runs:
        count = len(found.keys() & set(run.arc_ids))
        if count:
            run = run.model_copy(update={"catches": run.catches - count, "event_rules": 4})
        runs.append(run)
    drops, updated = detect_drops(arcs, runs, result.hand_line_y)
    if {d.arc_id for d in drops if d.arc_id in found} != found.keys():
        return result
    if [d for d in drops if d.arc_id not in found] != result.drops:
        return result
    catches = (
        None if result.catches is None else [e for e in result.catches if e.arc_id not in found]
    )
    return result.model_copy(
        update={
            "arcs": arcs,
            "runs": updated,
            "drops": drops,
            "catches": catches,
            "meta": {**result.meta, "floor_y": floor_y, "floor_misses": len(found)},
        }
    )
