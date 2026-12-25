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

from dataclasses import dataclass, replace
from statistics import median

import numpy as np

from juggletrack.arcs.fit import parabola_and_line, values_of
from juggletrack.events import FLOOR_MARGIN
from juggletrack.events.catches import hand_line_crossings
from juggletrack.step_memory import step_memory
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

# Most boxes times paths compared in one array operation.
_BLOCK_CELLS = 500_000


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


def _best_path(boxes: np.ndarray, firsts: np.ndarray, gravity: float, tol: float,
               min_frames: int = _MIN_FRAMES) -> tuple[np.ndarray, int] | None:
    """The best supported descending path of known gravity from one of ``firsts``:
    its rows and its first box. The first of equally good ones, and None if fewer
    than ``min_frames`` frames show it."""
    t, x, y = boxes[:, 0], boxes[:, 1], boxes[:, 2]
    frame_starts = np.flatnonzero(np.diff(t, prepend=-np.inf))
    best, frames = None, min_frames - 1
    # A first box has fewer second boxes than there are boxes.
    block = max(1, _BLOCK_CELLS // max(1, len(boxes)) ** 2)
    for begin in range(0, len(firsts), block):
        first = firsts[begin : begin + block]
        dt = t - t[first, None]
        # A path for each first box and each second box
        start, second = np.nonzero((dt > _SEED_SPAN_S[0]) & (dt <= _SEED_SPAN_S[1]))
        step = dt[start, second]
        first = first[start]
        vx = (x[second] - x[first]) / step
        vy = (y[second] - y[first]) / step - gravity * step
        descends = vy > -0.15
        first, vx, vy = first[descends, None], vx[descends, None], vy[descends, None]
        dt = dt[start[descends]]
        near = ((dt >= 0)
                & (np.abs(x[first] + vx * dt - x) < tol)
                & (np.abs(y[first] + vy * dt + gravity * dt**2 - y) < tol))
        seen = np.logical_or.reduceat(near, frame_starts, axis=1)
        support = seen.sum(axis=1)
        order = np.lexsort((-near.sum(axis=1), first[:, 0]))
        for path in order[support[order] > frames].tolist():
            if support[path] <= frames:
                continue
            shown = np.flatnonzero(seen[path])
            dropouts = np.flatnonzero(np.diff(t[frame_starts[shown]]) > _MAX_DROPOUT_S)
            if len(dropouts):
                shown = shown[:dropouts[0] + 1]
            if len(shown) > frames:
                frames = len(shown)
                end = np.searchsorted(t, t[frame_starts[shown[-1]]], side="right")
                best = np.flatnonzero(near[path, :end]), int(first[path, 0])
    return best


def _joined_path(boxes: np.ndarray, firsts: np.ndarray, gravity: float,
                 tol: float) -> tuple[np.ndarray, int] | None:
    """Two paths of one frame too few as one path, where no path is long enough.

    A deflection can take the last box outside the first seed's path. Only join
    two short paths if they agree on every intervening detection. Each must start
    near contact and have just one box per frame.
    """
    best = [_best_path(boxes, firsts[i : i + 1], gravity, tol, _MIN_FRAMES - 1)
            for i in range(len(firsts))]
    short = [path for path in best if path is not None and len(path[0]) == _MIN_FRAMES - 1]
    if len(short) != 2:
        return None
    (head, start), (tail, _) = short
    return (np.append(head, tail[-1]), start) if np.array_equal(head[1:], tail[:-1]) else None


def _fall_after(arc: Arc, arcs: list[Arc], boxes: np.ndarray, gravity: float,
                tol: float, *, join_short_falls: bool = False) -> _Fall | None:
    """The best supported free fall that starts where ``arc`` ends."""
    lo, hi = np.searchsorted(
        boxes[:, 0], [arc.t_end + 1e-6, arc.t_end + _FOLLOW_WINDOW_S], side="right")
    after = boxes[lo:hi]
    # Boxes on a flight that was already under way show another ball.
    others = [a for a in arcs
              if a.id != arc.id and a.t_start <= arc.t_end - 0.1 and a.t_end >= arc.t_end]
    memory = step_memory.get()
    if memory is None:
        fall = _find_fall(arc, others, after, gravity, tol, join_short_falls)
    else:
        paths = np.array([(a.t_start, a.t_end, a.ay, a.by, a.cy, a.bx, a.cx)
                          for a in [arc, *others]])
        fall = memory.recall(
            ("fall", paths.tobytes(), gravity, tol, join_short_falls, after.tobytes()),
            lambda: _find_fall(arc, others, after, gravity, tol, join_short_falls))
    return None if fall is None else replace(fall, rows=tuple(int(lo) + r for r in fall.rows))


def _find_fall(arc: Arc, others: list[Arc], after: np.ndarray, gravity: float,
               tol: float, join_short_falls: bool) -> _Fall | None:
    """`_fall_after` in the boxes ``after`` the flight, less those on ``others``."""
    x_end, y_end = arc.x_at(arc.t_end), arc.y_at(arc.t_end)
    free = after[:, 2] >= y_end - tol
    for other in others:
        dt = after[:, 0] - other.t_start
        y = other.ay * dt**2 + other.by * dt + other.cy
        free &= ~((after[:, 0] <= other.t_end + 0.1)
                  & (np.abs(other.bx * dt + other.cx - after[:, 1]) < 2 * tol)
                  & (np.abs(y - after[:, 2]) < 2 * tol))
    source = np.flatnonzero(free)
    after = after[free]
    dt = after[:, 0] - arc.t_end
    lead = after[:, 2] - y_end - arc.vy_at(arc.t_end) * dt - gravity * dt**2
    offset = np.hypot(after[:, 1] - x_end, np.maximum(0.0, lead))

    firsts = np.flatnonzero((dt <= _START_WINDOW_S) & (offset <= _START_REACH))
    path, joined = _best_path(after, firsts, gravity, tol), False
    if path is None and join_short_falls:
        path, joined = _joined_path(after, firsts, gravity, tol), True
    if path is None:
        return None
    best, start = path
    t, x, y, confidence = after[best].T
    dt = t - t[0]
    weight = np.maximum(confidence, 0.05)
    parabola, line = parabola_and_line(dt, x, y, weight)
    return _Fall(
        rows=tuple(source[best].tolist()), times=tuple(np.unique(t).tolist()),
        x=line, y=parabola,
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
    boxes = values_of(dets, "t", "x", "y", "confidence")
    boxes = boxes[np.lexsort(boxes.T[::-1])]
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
