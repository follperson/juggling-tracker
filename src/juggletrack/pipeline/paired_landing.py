"""Live color evidence for paired landings, low saves and slips."""
from __future__ import annotations

from collections import defaultdict, deque
from itertools import pairwise
from math import hypot

import cv2
import numpy as np

from juggletrack.analyze import _events_from_arcs
from juggletrack.arcs.extract import dedup_parallel_arcs
from juggletrack.arcs.fit import SupportedArc, fit_arc, record_members
from juggletrack.events.catches import hand_line_crossings
from juggletrack.pipeline.fall_through import FallThrough, bottom_exit
from juggletrack.pipeline.held_slip import slip_time
from juggletrack.pipeline.realtime import RealtimeConfig, _CatchObservation
from juggletrack.types import Arc, Detection, DropEvent, SessionResult

# OpenCV half-degree hue units, as in single-ball registration. Reserve a
# sentinel for pixels that are too dark or achromatic to supply evidence.
_BAND = 12
_UNKNOWN = 255


def _distance(a: int, b: int) -> int:
    return min(abs(a - b), 180 - abs(a - b))


def _sample(image: np.ndarray, arc: Arc, t: float) -> int:
    h, w = image.shape
    x, y = int(arc.x_at(t) * w), int(arc.y_at(t) * h)
    return int(image[y, x]) if 0 <= x < w and 0 <= y < h else _UNKNOWN


def _overlaps(a: Detection, b: Detection) -> bool:
    return abs(a.x - b.x) < (a.w + b.w) / 2 and abs(a.y - b.y) < (a.h + b.h) / 2


def _turn(path: list[Detection], hand: float, end: float, min_points: int) -> bool:
    """Require a smooth dip below the hand, braking before the bottom and lifting out."""
    bottom = max(path, key=lambda p: p.y)
    down = [p for p in path if p.t <= bottom.t]
    up = [p for p in path if p.t >= bottom.t]
    if (min(len(up), len(down)) < max(4, min_points)
            or bottom.t < end or bottom.y < hand + bottom.h
            or any(a.y >= b.y for a, b in pairwise(down))
            or any(a.y <= b.y for a, b in pairwise(up))):
        return False
    # A bounce changes direction sharply and slows on the way up.
    turn = down[-4:] + up[1:4]
    speeds = [(b.y - a.y) / (b.t - a.t) for a, b in pairwise(turn)]
    return all(a > b for a, b in pairwise(speeds))


def _lift_from_rest(
    path: list[Detection], arc: Arc, hand: float, min_points: int, duration: float, pixel: float,
) -> bool:
    """Check a low hold followed by a lift still in progress at confirmation."""
    bottom = max(path, key=lambda p: p.y)
    low = [i for i, p in enumerate(path) if p.y >= bottom.y - bottom.h / 2]
    first, last = low[0], low[-1]
    down, up = path[:first + 1], path[last:]
    # A free flight can spend at most 2 * sqrt(radius / ay) seconds
    # within a radius of its apex. Require a longer, stationary hold.
    if (min(len(down), len(low), len(up)) < max(4, min_points)
            or bottom.y < hand + bottom.h or bottom.t < arc.t_end
            or len(low) != last - first + 1
            or arc.ay * (up[0].t - down[-1].t)**2 <= 2 * bottom.h
            or any(abs(path[i].x - bottom.x) > bottom.w / 2 for i in low)
            or up[-1].t - up[0].t < duration or up[-1].y + bottom.h >= up[0].y
            or any(a.y >= b.y for a, b in pairwise(down))
            or any(a.y <= b.y for a, b in pairwise(up))):
        return False
    # Require braking into the hold and acceleration out. A rebound
    # instead slows on its way up.
    for side in (down[-4:], up[:4]):
        speeds = [(b.y - a.y) / (b.t - a.t) for a, b in pairwise(side)]
        if not speeds[0] > speeds[1] > speeds[2]:
            break
    else:
        return True

    # Rounding can make adjacent steps equal. Check the bend over
    # six steps instead of three on each side of the hold. With downward y,
    # both braking and lifting put the middle below the straight line.
    # Rounding both endpoints and the middle can account for one pixel.
    if min(len(down), len(up)) < 7:
        return False
    for side in (down[-7:], up[:7]):
        a, mid, b = side[0], side[3], side[-1]
        slope = (b.y - a.y) / (b.t - a.t)
        if mid.y <= a.y + slope * (mid.t - a.t) + pixel:
            return False
        if any(p.y < a.y + slope * (p.t - a.t) for p in side[1:-1]):
            return False
    return True


def _supported(
    image: np.ndarray, p: Detection, colors: np.ndarray, floor: float, *, held: bool, last: bool,
) -> bool:
    height, width = image.shape
    x, y = round(p.x * width), round(p.y * height)
    w, h = round(p.w * width), round(p.h * height)
    if min(w, h) < 2 or not (0 <= x < width and 0 <= y < height):
        return False
    if round(floor * height) <= y:
        return False
    mask = cv2.LUT(image[:round(floor * height)], colors)
    patch = mask[max(0, y - h):y + h + 1, max(0, x - w):x + w + 1]
    # Fingers can hide the color after the hold. Require it back at
    # confirmation and veto a second patch falling away below the hand.
    if (not held or last) and cv2.countNonZero(patch) < w * h / 8:
        return False
    patch[:] = 0
    return cv2.countNonZero(mask[y + h:] if held else mask) < w * h / 4


def _still_present(
    frames: dict[int, list[Detection]], samples: list[tuple[float, np.ndarray]],
    held: Detection, colors: np.ndarray, hand: float, floor: float,
) -> bool:
    """A slip can follow a short hold. Require support up to the decision."""
    prev = [held]
    for i, (t, image) in enumerate(samples, 1):
        # After the hold require the center to stay inside the previous
        # box. If duplicate proposals diverge, keep the drop.
        now = [p for p in frames[held.frame_idx + i] if any(
            abs(p.x - q.x) < q.w / 2 and abs(p.y - q.y) < q.h / 2 for q in prev
        )]
        last = i == len(samples)
        # At the last frame a new descent below the hand is unresolved.
        if (not now or not all(_overlaps(p, q) for p in prev + now for q in now)
                or any(p.y + p.h >= floor or abs(t - p.t) > .001 for p in now)
                or last and max(p.y for p in now) > max(hand, min(p.y for p in prev))
                or not all(_supported(image, p, colors, floor, held=True, last=last) for p in now)):
            return False
        prev = now
    return True


class PairedLanding:
    """Retain a bounded history of small hue maps, never full camera frames."""

    def __init__(self, config: RealtimeConfig):
        self.config = config
        self.fall = FallThrough(config)
        self.recovered: Arc | None = None
        self.history: deque[tuple[float, np.ndarray]] = deque()
        self.frame_idx = -1

    def observe(self, frame: np.ndarray, t: float, frame_idx: int | None = None) -> None:
        idx = self.frame_idx + 1 if frame_idx is None else frame_idx
        if idx != self.frame_idx + 1:
            self.history.clear()
        self.frame_idx = idx
        h, w = frame.shape[:2]
        scale = min(1., 480 / max(w, h))
        if scale < 1:
            frame = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))))
        if self.config.catch_matching == "paired":
            self.fall.observe(frame, t)
        hue, sat, value = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
        hue[(sat < 60) | (value < 40)] = _UNKNOWN
        if self.history and (t <= self.history[-1][0] or hue.shape != self.history[-1][1].shape):
            self.history.clear()
        self.history.append((t, hue))
        while (self.history[0][0] < t - self.config.window_s
               or len(self.history) * hue.nbytes > 32 * 1024**2):
            self.history.popleft()

    def fell_through(self, arc: Arc, crossing: float) -> bool:
        """A side exit can use contrast alone. A bottom exit needs the incoming color."""
        if self.fall.continues(arc, crossing):
            return True
        cfg = self.config.analyze
        # The last box can precede the crossing. Require a measured
        # descent and let bottom_exit check every intervening frame.
        if (not isinstance(arc, SupportedArc)
                or not arc.t_start < arc.apex_t() < min(arc.t_end, crossing)
                or abs(arc.t_end - crossing) >= cfg.min_duration):
            return False
        # Sample an actual center on the incoming flight, before a second
        # ball at the hand could supply the last points on the fit.
        start = crossing - cfg.min_duration
        anchors = sorted(p for p in arc._members if start <= p[0] < crossing)
        if len(anchors) < 2 or len({t for t, _, _ in anchors}) != len(anchors):
            return False
        first, x, y = anchors[0]
        samples = [(t, image) for t, image in self.history if t >= first - .001]
        if not samples or abs(samples[0][0] - first) > .001 or not (0 <= x < 1 and 0 <= y < 1):
            return False
        image = samples[0][1]
        h, w = image.shape
        color = int(image[int(y * h), int(x * w)])
        if color == _UNKNOWN:
            return False
        colors = np.zeros(256, dtype=np.uint8)
        colors[np.arange(color - _BAND, color + _BAND + 1) % 180] = 1
        for t, u, v in anchors[1:]:
            frame = next((im for when, im in samples if abs(when - t) <= .001), None)
            if frame is None or not (0 <= u < 1 and 0 <= v < 1) or not colors[frame[int(v * h), int(u * w)]]:
                return False
        return bottom_exit(samples, self.fall.frames, colors, arc, crossing, cfg)

    def slipped(
        self, fall: SupportedArc, catches: list[_CatchObservation], raw: list[Detection], floor: float,
    ) -> DropEvent | None:
        """Count a separate floor loss only after a confirmed, held reception."""
        cfg = self.config.analyze
        top = fall.apex_t()
        if (not fall.t_start < top < fall.t_end
                or abs(fall.y_at(fall.t_end) - floor) > cfg.link_max_dist):
            return None
        nearby = [c for c in catches if abs(c.event.t - fall.t_start) <= cfg.link_max_dt
                  and hypot(c.event.x - fall.x_at(top), c.hand_line - fall.y_at(top)) <= cfg.link_max_dist]
        if len(nearby) != 1:
            return None
        contact = nearby[0]
        arc = contact.arc
        # The turn must still link to the last observed point of the
        # incoming flight. A later apex can be a separate low toss.
        if not isinstance(arc, SupportedArc) or abs(top - arc.t_end) > cfg.link_max_dt:
            return None
        # Require another reception at the raised hand. A juggler
        # setting down the last ball need not have lost control.
        if not any(
            c.event.t > fall.t_end and abs(c.event.x - contact.event.x) <= cfg.link_max_dist
            and abs(c.hand_line - contact.hand_line) <= cfg.link_max_dist for c in catches
        ):
            return None
        path = self._through_hold(arc, raw)
        if not path or not fall._members.issubset({(p.t, p.x, p.y) for p in path}):
            return None
        t = slip_time([p for p in path if p.t >= contact.event.t], fall, arc.ay, floor, cfg)
        if t is None:
            return None
        return DropEvent(t=t, x=fall.x_at(t), arc_id=fall.id, signals=["floor_descent", "bounce"])

    def _through_hold(self, arc: SupportedArc, raw: list[Detection]) -> list[Detection]:
        """Follow the same color every frame. A gap or a competing ball breaks the link."""
        # Establish the hue before contact, so a spare replacing the
        # incoming ball on its last observation also breaks the match.
        start = max((p for p in raw if arc.apex_t() < p.t < arc.t_end
                     and (p.t, p.x, p.y) in arc._members), key=lambda p: p.t, default=None)
        if start is None:
            return []
        frames: dict[int, list[Detection]] = defaultdict(list)
        for p in raw:
            if p.t >= start.t and p.confidence > 0:
                frames[p.frame_idx].append(p)
        if not frames:
            return []
        first = min(frames)
        count = self.frame_idx - first + 1
        if not 2 <= count <= len(self.history):
            return []
        samples = list(self.history)[-count:]
        max_gap = min(self.config.analyze.link_max_dt,
                      1.5 * float(np.median(np.diff([t for t, _ in samples]))))
        x, y = start.x, start.y
        path: list[Detection] = []
        for i, (t, image) in enumerate(samples, first):
            boxes = frames[i]
            near = [p for p in boxes if hypot(p.x - x, p.y - y) <= self.config.analyze.link_max_dist]
            if len(near) != 1:
                return []
            p = near[0]
            if (abs(p.t - t) > .001 or not (0 <= p.x < 1 and 0 <= p.y < 1)
                    or any(q is not p and _overlaps(p, q) for q in boxes)
                    or path and not 0 < p.t - path[-1].t <= max_gap):
                return []
            h, w = image.shape
            x, y = p.x, p.y
            hue = int(image[int(y * h), int(x * w)])
            if p.t <= arc.t_end and (p.t, p.x, p.y) not in arc._members:
                return []
            if not path:
                color = hue
            if hue == _UNKNOWN or _distance(hue, color) > _BAND:
                return []
            for q in boxes:
                if q is p or not (0 <= q.x < 1 and 0 <= q.y < 1):
                    continue
                other = int(image[int(q.y * h), int(q.x * w)])
                if other != _UNKNOWN and _distance(other, color) <= _BAND:
                    return []
            path.append(p)
        return path

    def lifted(self, arc: SupportedArc, miss: float, raw: list[Detection], floor: float) -> bool:
        """Check one suspected miss from the descent through the confirmation frame."""
        if not arc.t_start < arc.apex_t() < miss < arc.t_end:
            return False
        cfg = self.config.analyze
        hand = arc.y_at(miss)
        # Start on the incoming fit a diameter above the crossing. A
        # different ball can start rising underneath the falling one.
        start = max((p for p in raw if arc.apex_t() < p.t < miss and p.y + p.h < hand
                     and (p.t, p.x, p.y) in arc._members), key=lambda p: p.t, default=None)
        if start is None:
            return False
        # Join by frame index. A clock offset of one whole frame could
        # otherwise pair every detection with the wrong image.
        count = self.frame_idx - start.frame_idx + 1
        if not max(2, cfg.min_points) <= count <= len(self.history):
            return False
        samples = list(self.history)[-count:]
        max_gap = min(cfg.link_max_dt, 1.5 * float(np.median(np.diff([t for t, _ in samples]))))
        frames: dict[int, list[Detection]] = defaultdict(list)
        for p in raw:
            if p.frame_idx >= start.frame_idx:
                frames[p.frame_idx].append(p)
        spares = [p for p in frames[start.frame_idx] if p.y + p.h >= floor]
        if any(p.y + p.h >= floor and not any(_overlaps(p, spare) for spare in spares)
               for p in raw if p.t >= start.t):
            return False

        if any(not 0 < v - u <= max_gap for (u, _), (v, _) in pairwise(samples)):
            return False
        path: list[Detection] = []
        prev = start
        returned = None
        for i, (t, image) in enumerate(samples):
            # Through the turn even two overlapping proposals are
            # ambiguous. Never merge them or jump to a different color.
            boxes = frames[start.frame_idx + i]
            matches = [p for p in boxes if _overlaps(prev, p)]
            if len(matches) != 1:
                return False
            p = matches[0]
            # Fail closed if replay boxes and the camera use different clocks.
            if (abs(p.t - t) > .001 or p.y + p.h >= floor
                    or any(q is not p and _overlaps(p, q) for q in boxes)
                    or not (0 <= p.x < 1 and 0 <= p.y < 1)
                    or i and p.t <= prev.t
                    or p.t <= arc.t_end and (p.t, p.x, p.y) not in arc._members):
                return False
            h, w = image.shape
            color = int(image[int(p.y * h), int(p.x * w)])
            if color == _UNKNOWN:
                return False
            if i == 0:
                colors = np.zeros(256, dtype=np.uint8)
                colors[np.arange(color - _BAND, color + _BAND + 1) % 180] = 1
            if not colors[color] or not _supported(image, p, colors, floor, held=False, last=False):
                return False
            if returned is None:
                path.append(p)
                if p.t > arc.t_end and p.y + p.h < hand:
                    if not _turn(path, hand, arc.t_end, cfg.min_points):
                        return False
                    returned = p
            elif not _overlaps(p, returned) or p.y >= hand:
                return False
            elif p.t - returned.t >= cfg.min_duration:
                if abs(p.y - returned.y) > returned.h / 2 or abs(p.x - returned.x) > returned.w / 2:
                    return False
                return _still_present(frames, samples[i + 1:], p, colors, hand, floor)
            prev = p
        return returned is None and _lift_from_rest(
            path, arc, hand, cfg.min_points, cfg.min_duration, pixel=1 / samples[0][1].shape[0],
        )

    def recover(self, result: SessionResult, rejected: Arc) -> Arc | None:
        """Retry only a fit with a single detached point on another ball's rise."""
        cfg = self.config.analyze
        if (not self.history or result.drops or len(result.runs) != 1
                or not isinstance(rejected, SupportedArc)
                or len(rejected._members) < 1 + max(3, cfg.min_points)
                or abs(result.meta["t_last"] - rejected.t_end) > 1e-6
                or self.history[-1][0] < rejected.t_end + self.config.freeze_s):
            return None
        first, *rest = sorted(rejected._members)
        if (rest[0][0] - first[0] <= cfg.link_max_dt
                or rest[-1][0] - rest[0][0] < cfg.min_duration
                or any(not 0 < b[0] - a[0] <= cfg.link_max_dt for a, b in pairwise(rest))):
            return None
        token = record_members.set(True)
        try:
            flight = fit_arc(np.array([(*p, 1.) for p in rest]), rejected.id)
        finally:
            record_members.reset(token)
        if (not cfg.g_range[0] <= 2 * flight.ay <= cfg.g_range[1]
                or flight.rmse > cfg.resid_tol
                or not flight.t_start < flight.apex_t() < flight.t_end):
            return None
        roots = hand_line_crossings(flight, result.hand_line_y)
        # Stay within one observed frame of the hand crossing. A lower
        # save or a continued descent needs its own contact evidence.
        if not roots or abs(flight.t_end - roots[1]) > rest[-1][0] - rest[-2][0]:
            return None
        neighbors = [
            a for a in result.arcs
            if 0 < a.t_start - first[0] <= cfg.link_max_dt
            and a.t_start < a.apex_t() < flight.apex_t() < a.t_end < flight.t_end
            and abs(a.x_at(first[0]) - first[1]) + abs(a.y_at(first[0]) - first[2]) < cfg.resid_tol
        ]
        if len(neighbors) != 1 or not self._distinct(neighbors[0], flight, roots[0]):
            return None
        arcs = sorted([*result.arcs, flight], key=lambda a: a.t_start)
        # The other flights can hold two balls thrown together, so only the new one is checked.
        if any(len(dedup_parallel_arcs(
            [a, flight], overlap_frac=cfg.arc_dedup_overlap_frac, traj_tol=cfg.arc_dedup_traj_tol,
        )) == 1 for a in result.arcs):
            return None
        candidate = _events_from_arcs(
            arcs, result.meta["t_last"], cfg, hand_line_override=result.hand_line_y,
        )
        old = result.runs[0]
        if (candidate.drops or len(candidate.runs) != 1
                or set(candidate.runs[0].arc_ids) != set(old.arc_ids) | {flight.id}
                or candidate.runs[0].catches != old.catches + 1):
            return None
        self.recovered = flight
        return flight

    def _distinct(self, neighbor: Arc, flight: Arc, launch: float) -> bool:
        # A delayed copy can be just as ballistic as a second ball. Demand
        # distinct colors on both rises *before* the second set of boxes,
        # through both apexes and down to the last measured position.
        cfg = self.config.analyze
        start = max(neighbor.t_start, launch)
        frames = [(t, im) for t, im in self.history if start <= t <= flight.t_end]
        early = [t for t, _ in frames if t < min(neighbor.apex_t(), flight.t_start)]
        if (len(early) < max(2, cfg.min_points) or early[-1] - early[0] < cfg.min_duration
                or any(b[0] - a[0] > cfg.link_max_dt for a, b in pairwise(frames))):
            return False
        t0, image = frames[0]
        hue, other = _sample(image, flight, t0), _sample(image, neighbor, t0)
        if _UNKNOWN in (hue, other) or _distance(hue, other) <= 2 * _BAND:
            return False
        for t, image in frames:
            primary = _sample(image, flight, t)
            if primary == _UNKNOWN or _distance(primary, hue) > _BAND:
                return False
            if t <= neighbor.t_end:
                second = _sample(image, neighbor, t)
                if second == _UNKNOWN or _distance(second, other) > _BAND:
                    return False
        return self._held(flight, hue)

    def _held(self, flight: Arc, hue: int) -> bool:
        # A fall continuing below the line, a parked spare or a disappearance
        # is insufficient. Look for the prop reversing sideways near the hand.
        cfg = self.config.analyze
        x, y = flight.x_at(flight.t_end), flight.y_at(flight.t_end)
        radius = cfg.resid_tol
        # Containers such as Matroska may round frame times to milliseconds
        # while replay rows preserve the original fractional frame clock.
        end = min((t for t, _ in self.history), key=lambda t: abs(t - flight.t_end))
        if abs(end - flight.t_end) > .001:
            return False
        positions = []
        held = False
        for t, image in self.history:
            if t < end - cfg.min_duration:
                continue
            h, w = image.shape
            px, py = positions[-1][1:] if positions else (x, y)
            left, right = round((px - radius) * w), round((px + radius) * w)
            top, bottom = round((py - radius) * h), round((py + radius) * h)
            if left < 0 or top < 0 or right > w or bottom > h:
                return False
            patch = image[top:bottom, left:right].astype(int)
            delta = abs(patch - hue)
            mask = (patch != _UNKNOWN) & (np.minimum(delta, 180 - delta) <= _BAND)
            if t < end - cfg.min_duration / 2 and mask.any():
                return False
            if t < end:
                continue
            # Follow one connected patch, including the final measured
            # frame. A stray pixel or a jump to a spare cannot anchor it.
            if not mask.size:
                return False
            _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            # Apply the same support requirement to every component. A
            # one-pixel speck neither establishes nor splits a track.
            visible = centers[1:][stats[1:, cv2.CC_STAT_AREA] >= 3]
            if held and not len(visible):
                break
            if len(visible) != 1:
                return False
            u, v = visible[0]
            cx, cy = (left + u + .5) / w, (top + v + .5) / h
            # A brush can look like a lateral hold before the ball falls.
            # Follow the visible component beyond that first change of
            # direction and veto a continued descent below the contact.
            if cy > y + radius:
                return False
            if positions:
                if (t - positions[-1][0] > cfg.link_max_dt or abs(cx - px) > radius / 2
                        or abs(cy - py) > radius):
                    return False
            elif t != end or abs(cx - x) + abs(cy - y) > radius / 2:
                return False
            positions.append((t, cx, cy))
            if not held and t >= end + cfg.min_duration:
                dx = cx - positions[0][1]
                if (len(positions) < 4 or dx * flight.bx >= 0
                        or abs(dx) < radius / 2 or abs(cx - positions[1][1]) < radius / 4):
                    return False
                held = True
        return held
