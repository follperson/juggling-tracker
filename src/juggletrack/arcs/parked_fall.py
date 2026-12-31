"""Offline check for a descent interrupted by a static cell at the hand."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from juggletrack.arcs.extract import _EM_TIME_MARGIN, _GRAVITY_BAND, _is_static
from juggletrack.arcs.fit import values_of, x_residuals, y_residuals
from juggletrack.events import FLOOR_MARGIN
from juggletrack.events.catches import landing_catches
from juggletrack.types import Arc, Detection, SessionResult

if TYPE_CHECKING:
    from juggletrack.analyze import AnalyzeConfig


def consistent_box_size(points: list[Detection], tol: float) -> bool:
    """Allow box jitter but reject a change of a whole prop width or height."""
    for side in ([d.w for d in points if d.w > 0], [d.h for d in points if d.h > 0]):
        if side and max(side) - min(side) >= min(tol, min(side)):
            return False
    return True


def _same_size(*legs: np.ndarray) -> bool:
    """Dimensions must agree across contact when the detector supplies them."""
    for column in (3, 4):
        lo, hi = 0., float("inf")
        for leg in legs:
            side = leg[:, column]
            known = side[side > 0]
            if len(known):
                lo, hi = max(lo, known.min()), min(hi, known.max())
        if lo > hi:
            return False
    return True


def _on_path(arc: Arc, boxes: np.ndarray, tol: float) -> np.ndarray:
    return (x_residuals(arc, boxes) <= tol) & (y_residuals(arc, boxes) <= tol)


def _descent_to_bounce(
    flight: Arc, bounce: Arc, dets: list[Detection], result: SessionResult, cfg: AnalyzeConfig,
) -> np.ndarray | None:
    """Follow one uninterrupted path past the hand to the point of impact."""
    hand, tol = result.hand_line_y, cfg.resid_tol
    boxes = values_of([d for d in dets if d.confidence > 0], "t", "x", "y", "w", "h")
    hidden = _is_static(boxes[:, :3], cfg.static_cell, cfg.static_max_span_s)
    if not hidden.any():
        return None

    # Check above the hand too. A caught ball can reappear there while
    # another prop bounces below it. Count every box in this corridor.
    t, x, y = boxes[:, :3].T
    near = np.flatnonzero(
        (flight.t_end <= t) & (t <= bounce.t_end)
        & (np.abs(x - flight.x_at(flight.t_end)) <= cfg.link_max_dist)
        & (y >= min(hand - FLOOR_MARGIN, flight.y_at(flight.t_end) - tol))
    )
    # A save can move back towards the body, out of the corridor.
    # Through the bounce apex, every other box must belong to a ball
    # already in flight when the apparent catch occurred.
    elsewhere = (flight.t_end <= t) & (t <= bounce.apex_t())
    elsewhere[near] = False
    rivals = boxes[elsewhere]
    for other in result.arcs:
        if other.t_start < flight.t_end < other.t_end:
            rivals = rivals[~((rivals[:, 0] <= other.t_end) & _on_path(other, rivals, tol))]
    if len(rivals):
        return None

    near = near[np.argsort(t[near])]
    times = t[near]
    if (not len(times) or times[0] != flight.t_end or times[-1] != bounce.t_end
            or np.any(np.diff(times) <= 0) or np.any(np.diff(times) > _EM_TIME_MARGIN)):
        return None
    hit = np.searchsorted(times, bounce.t_start)
    if times[hit] != bounce.t_start:
        return None
    path = boxes[near[:hit + 1]]
    rebound = boxes[near[hit:]]
    if (path[-1, 2] <= hand + 2 * FLOOR_MARGIN or np.any(np.diff(path[:, 2]) <= 0)
            or not _on_path(flight, path, tol).all() or not _on_path(bounce, rebound, tol).all()):
        return None

    # The mask must actually interrupt the descent. Require at least three
    # moving observations after the gap, through the start of the rebound.
    masked = hidden[near[:hit + 1]]
    moving = path[~masked]
    if masked[0] or masked[-3:].any() or not np.any(np.diff(moving[:, 0]) > _EM_TIME_MARGIN):
        return None
    incoming = boxes[(flight.apex_t() <= t) & (t <= flight.t_end)]
    incoming = incoming[_on_path(flight, incoming, tol)]
    if not _same_size(incoming, path[masked], moving[1:], rebound[1:]):
        return None
    return path[-1, :3]


def mark_parked_fall(
    result: SessionResult, dets: list[Detection], cfg: AnalyzeConfig,
) -> list[Arc]:
    """Check a counted landing against an independently fitted low bounce.

    A ball held later can hide an earlier point at the hand from the linker.
    Keep the original fits. Only reverse a catch if the raw descent continues
    on that same parabola all the way to the bounce.
    """
    arcs = result.arcs
    hand, tol = result.hand_line_y, cfg.resid_tol
    bounces = [b for b in arcs if b.t_start < b.apex_t() < b.t_end
               and b.apex_y() > hand + FLOOR_MARGIN
               and min(b.cy, b.y_at(b.t_end)) > b.apex_y() + tol]
    if len(bounces) != 1:
        return arcs
    bounce = bounces[0]
    flights = [a for a in arcs if a.t_start < a.apex_t() < a.t_end
               and a.t_end < bounce.t_start
               and abs(a.ay - bounce.ay) <= _GRAVITY_BAND * a.ay
               and abs(a.x_at(bounce.t_start) - bounce.cx) <= tol
               and abs(a.y_at(bounce.t_start) - bounce.cy) <= tol]
    if len(flights) != 1 or flights[0].id not in {c.arc_id for c in landing_catches(result)}:
        return arcs
    flight = flights[0]
    impact = _descent_to_bounce(flight, bounce, dets, result, cfg)
    if impact is None:
        return arcs
    evidence = dict(zip(("missed_fall_t", "missed_fall_x", "missed_fall_y"), impact.tolist()))
    return [a.model_copy(update=evidence) if a.id == flight.id else a for a in arcs]
