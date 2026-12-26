"""Source evidence for two distinct balls in a rejected parallel fit (live paired mode)."""
from __future__ import annotations

from collections import deque
from itertools import pairwise

import cv2
import numpy as np

from juggletrack.analyze import _events_from_arcs
from juggletrack.arcs.extract import dedup_parallel_arcs
from juggletrack.arcs.fit import SupportedArc, fit_arc, record_members
from juggletrack.events.catches import hand_line_crossings
from juggletrack.pipeline.fall_through import FallThrough
from juggletrack.pipeline.realtime import RealtimeConfig
from juggletrack.types import Arc, SessionResult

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


class PairedLanding:
    """Retain a bounded history of small hue maps, never full camera frames."""

    def __init__(self, config: RealtimeConfig):
        self.config = config
        self.fall = FallThrough(config)
        self.recovered: Arc | None = None
        self.history: deque[tuple[float, np.ndarray]] = deque()

    def observe(self, frame: np.ndarray, t: float) -> None:
        h, w = frame.shape[:2]
        scale = min(1., 480 / max(w, h))
        if scale < 1:
            frame = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))))
        self.fall.observe(frame, t)
        hue, sat, value = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
        hue[(sat < 60) | (value < 40)] = _UNKNOWN
        if self.history and (t <= self.history[-1][0] or hue.shape != self.history[-1][1].shape):
            self.history.clear()
        self.history.append((t, hue))
        while (self.history[0][0] < t - self.config.window_s
               or len(self.history) * hue.nbytes > 32 * 1024**2):
            self.history.popleft()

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
