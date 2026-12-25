"""Recognize a missed ball that touches the hand on its way down.

A touch changes the ball's velocity and leaves its gravity alone. The fit of
the flight therefore ends at the hand, like the fit of a catch, and the fall
after it belongs to no flight. The next few frames tell the two apart: a
caught ball stops in the hand, a missed ball keeps part of its speed and
falls on freely.

A ball that comes to rest inside the picture stays undecided here. The boxes
alone cannot tell a floor from a hand that reached down for a low save. A
ball passed across to a lower hand falls freely as well. It must fall past
that hand to count as missed.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import median

import numpy as np

from juggletrack.events import FLOOR_MARGIN
from juggletrack.events.catches import hand_line_crossings
from juggletrack.types import Arc, Detection

# The flight must have ended at the hand: at most this long before the hand line. A
# flight that was split at its top ends earlier.
_TOUCH_WINDOW_S = 0.25
# Seconds after the flight in which the fall must start, and in which it is followed.
_START_WINDOW_S = 0.18
_FOLLOW_WINDOW_S = 0.6
# How far from the flight's own continuation a touched ball may reappear.
_START_REACH = 0.12
# Seconds between the two boxes that propose a path.
_SEED_SPAN_S = (0.06, 0.24)
_MAX_DROPOUT_S = 0.11
_MIN_FRAMES = 5
_MIN_SPAN_S = 0.12
# Downward speed at the first box of the fall, as a share of the flight's own. A
# faster ball is taken as untouched: the fit of the flight ended too early.
_TOUCHED_SPEED = 0.7
# Downward speed kept over the whole fall, as a share of the speed before the touch.
# A ball that stopped in the hand can sink with it as fast as it would fall.
_SPEED_KEPT = 0.15
# Fitted gravity of the fall as a share of the session's. A hand that sinks
# with a caught ball reads low. The touch itself bends the first boxes of a
# short fall, which then reads high.
_GRAVITY_SHARE = (0.7, 2.0)
# A caught ball is seen after the fall, behind where a free ball would be. A hand
# takes longer to stop it in slow motion, where flights last longer than a second.
_STOP_WINDOW_S = 0.14
_STOP_SHARE = 0.6
# Distance in x that tells the two hands apart. A hand stays within it while it stops a ball.
_HAND_REACH = 0.1


@dataclass(frozen=True)
class _Fall:
    """A free fall, with the rows of the box table that show it."""

    rows: tuple[int, ...]
    times: tuple[float, ...]
    # Polynomials in t - times[0], highest power first.
    x: np.ndarray
    y: np.ndarray
    # Downward speed at its first box if it has the session's gravity.
    start_vy: float
    # Distance between its first box and the flight's own continuation.
    offset: float
    joined: bool = False

    def at(self, t: float) -> tuple[float, float]:
        dt = t - self.times[0]
        return float(np.polyval(self.x, dt)), float(np.polyval(self.y, dt))

    def is_fit_by(self, arc: Arc, tol: float) -> bool:
        """True if ``arc`` only descends and runs along this fall."""
        shared = [t for t in self.times if arc.t_start <= t <= arc.t_end]
        return arc.by > 0 and len(shared) >= 3 and all(
            abs(arc.x_at(t) - self.at(t)[0]) < tol and abs(arc.y_at(t) - self.at(t)[1]) < tol
            for t in shared
        )


def _path_from(boxes: np.ndarray, first: int, gravity: float, tol: float) -> np.ndarray:
    """Rows on the best supported descending path of known gravity from ``first``."""
    dt = boxes[:, 0] - boxes[first, 0]
    second = np.flatnonzero((dt > _SEED_SPAN_S[0]) & (dt <= _SEED_SPAN_S[1]))
    vx = (boxes[second, 1] - boxes[first, 1]) / dt[second]
    vy = (boxes[second, 2] - boxes[first, 2]) / dt[second] - gravity * dt[second]
    descends = vy > -0.15
    vx, vy = vx[descends, None], vy[descends, None]
    near = ((dt >= 0) & (np.abs(boxes[first, 1] + vx * dt - boxes[:, 1]) < tol)
            & (np.abs(boxes[first, 2] + vy * dt + gravity * dt**2 - boxes[:, 2]) < tol))
    best, frames = np.empty(0, dtype=int), 0
    for on_path in near[np.argsort(-near.sum(axis=1), kind="stable")]:
        rows = np.flatnonzero(on_path)
        if len(rows) <= frames:
            break
        times = np.unique(boxes[rows, 0])
        dropouts = np.flatnonzero(np.diff(times) > _MAX_DROPOUT_S)
        if len(dropouts):
            times = times[:dropouts[0] + 1]
            rows = rows[boxes[rows, 0] <= times[-1]]
        if len(times) > frames:
            best, frames = rows, len(times)
    return best


def _fall_after(arc: Arc, arcs: list[Arc], boxes: np.ndarray, gravity: float,
                tol: float, *, join_short_falls: bool = False) -> _Fall | None:
    """The best supported free fall that starts where ``arc`` ends."""
    x_end, y_end = arc.x_at(arc.t_end), arc.y_at(arc.t_end)
    lo, hi = np.searchsorted(
        boxes[:, 0], [arc.t_end + 1e-6, arc.t_end + _FOLLOW_WINDOW_S], side="right")
    after = boxes[lo:hi]
    free = after[:, 2] >= y_end - tol
    for other in arcs:
        # Boxes on a flight that was already under way show another ball.
        if other.id != arc.id and other.t_start <= arc.t_end - 0.1 and other.t_end >= arc.t_end:
            dt = after[:, 0] - other.t_start
            y = other.ay * dt**2 + other.by * dt + other.cy
            free &= ~((after[:, 0] <= other.t_end + 0.1)
                      & (np.abs(other.bx * dt + other.cx - after[:, 1]) < 2 * tol)
                      & (np.abs(y - after[:, 2]) < 2 * tol))
    source = lo + np.flatnonzero(free)
    after = after[free]
    dt = after[:, 0] - arc.t_end
    lead = after[:, 2] - y_end - arc.vy_at(arc.t_end) * dt - gravity * dt**2
    offset = np.hypot(after[:, 1] - x_end, np.maximum(0.0, lead))

    best, start, frames = np.empty(0, dtype=int), 0, _MIN_FRAMES - 1
    short: list[np.ndarray] = []
    for first in np.flatnonzero((dt <= _START_WINDOW_S) & (offset <= _START_REACH)):
        rows = _path_from(after, first, gravity, tol)
        seen = len(np.unique(after[rows, 0]))
        if join_short_falls and seen == len(rows) == _MIN_FRAMES - 1:
            short.append(rows)
        if seen > frames:
            best, start, frames = rows, first, seen
    # A deflection can take the last box outside the first seed's path.
    # Only join two short paths if they agree on every intervening detection.
    # Each must start near contact and have just one box per frame.
    joined = False
    if not len(best) and len(short) == 2:
        head, tail = short
        if np.array_equal(head[1:], tail[:-1]):
            best, start = np.append(head, tail[-1]), head[0]
            joined = True
    if not len(best):
        return None
    t, x, y, confidence = after[best].T
    dt = t - t[0]
    weight = np.maximum(confidence, 0.05)
    return _Fall(
        rows=tuple(source[best].tolist()), times=tuple(np.unique(t).tolist()),
        x=np.polyfit(dt, x, 1, w=weight), y=np.polyfit(dt, y, 2, w=weight),
        start_vy=float(np.polyfit(dt, y - gravity * dt**2, 1, w=weight)[0]),
        offset=float(offset[start]), joined=joined,
    )


def _ends_at_hand(arc: Arc, hand: float) -> bool:
    crossings = hand_line_crossings(arc, hand)
    return (crossings is not None and crossings[1] <= arc.t_end + _TOUCH_WINDOW_S
            and arc.vy_at(arc.t_end) > 0)


def _passes_hand(fall: _Fall, arc: Arc, hand: float, gravity: float) -> bool:
    """True if a touched ball fell freely past the hand."""
    t_end = fall.times[-1]
    before = arc.vy_at(fall.times[0])
    return (t_end - fall.times[0] >= _MIN_SPAN_S
            and fall.at(t_end)[1] > hand + FLOOR_MARGIN / 2
            and fall.y[1] <= _TOUCHED_SPEED * before
            and fall.start_vy >= _SPEED_KEPT * before
            and _GRAVITY_SHARE[0] <= fall.y[0] / gravity <= _GRAVITY_SHARE[1])


def _may_have_stopped(fall: _Fall, boxes: np.ndarray, gravity: float, window: float) -> bool:
    """True if a box within ``window`` shows the ball held, or the boxes end before that."""
    t_end = fall.times[-1]
    if boxes[-1, 0] < t_end + window:
        return True
    # A different ball can supply the last box of a joined path while the
    # first ball stays in the hand. Look for a stop at either endpoint.
    ends = fall.times[-2:] if fall.joined else fall.times[-1:]
    return any(_held_after(fall, boxes, gravity, t, t_end + window) for t in ends)


def _held_after(fall: _Fall, boxes: np.ndarray, gravity: float, t_end: float, until: float) -> bool:
    x, y = fall.at(t_end)
    lo, hi = np.searchsorted(boxes[:, 0], [t_end + 1e-6, until], side="right")
    dt = boxes[lo:hi, 0] - t_end
    moved = boxes[lo:hi, 2] - y
    speed = float(np.polyval(np.polyder(fall.y), t_end - fall.times[0]))
    held = ((moved > -0.05) & (moved < _STOP_SHARE * (speed * dt + gravity * dt**2))
            & (np.abs(boxes[lo:hi, 1] - x) < _HAND_REACH + 0.5 * abs(fall.x[0]) * dt))
    return bool(held.any())


def _hand_below(fall: _Fall, arc: Arc, arcs: list[Arc], hand: float) -> float:
    """Height the ball must fall past: the hand line, or the other hand if that is lower.

    A ball passed down to a lower hand crosses the hand line in free fall. The
    first box of a throw can come late, which puts that hand too high, so a
    ball that ends there must fall further.
    """
    x = fall.at(fall.times[-1])[0]
    if abs(x - arc.x_at(arc.t_end)) <= _HAND_REACH:
        return hand
    throws = [a.y_at(a.t_start) for a in arcs
              if a.by < 0 and abs(a.x_at(a.t_start) - x) <= _HAND_REACH]
    return max(hand, median(throws) + FLOOR_MARGIN / 2) if throws else hand


def mark_missed_flights(dets: list[Detection], arcs: list[Arc], hand: float,
                        tol: float, *, join_short_falls: bool = False) -> list[Arc]:
    """Mark each flight that ended at the hand while its ball fell on.

    A separate fit of the same fall is the end of that flight and not another
    throw, so it is left out.
    """
    whole = [a for a in arcs if a.t_start < a.apex_t() < a.t_end]
    if len(whole) < 3:
        return arcs
    gravity = median(a.ay for a in whole)
    stop_window = _STOP_WINDOW_S * max(1.0, median(a.t_end - a.t_start for a in whole))
    boxes = np.array(sorted((d.t, d.x, d.y, d.confidence) for d in dets))
    found = []
    for arc in arcs:
        if _ends_at_hand(arc, hand):
            fall = _fall_after(arc, arcs, boxes, gravity, tol, join_short_falls=join_short_falls)
            if (fall is not None
                    and _passes_hand(fall, arc, _hand_below(fall, arc, arcs, hand), gravity)
                    and not _may_have_stopped(fall, boxes, gravity, stop_window)):
                found.append((arc, fall))

    missed: dict[int, dict[str, float]] = {}
    tails: set[int] = set()
    claimed: set[int] = set()
    # One fall ends one flight, the one it continues most closely.
    for arc, fall in sorted(found, key=lambda pair: pair[1].offset):
        if arc.id in tails or not claimed.isdisjoint(fall.rows):
            continue
        claimed.update(fall.rows)
        missed[arc.id] = dict(zip(("missed_fall_t", "missed_fall_x", "missed_fall_y"),
                                  boxes[fall.rows[-1]].tolist()))
        tails.update(a.id for a in arcs if a.id != arc.id and fall.is_fit_by(a, 2 * tol))
    return [a.model_copy(update=missed[a.id]) if a.id in missed else a
            for a in arcs if a.id not in tails]
