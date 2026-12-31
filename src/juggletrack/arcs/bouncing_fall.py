"""Confirm an uncounted descent that visibly rebounds and comes to rest."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from math import hypot
from typing import TYPE_CHECKING

from juggletrack.arcs.extract import _GRAVITY_BAND
from juggletrack.arcs.fit import fit_arc, points_array, values_of
from juggletrack.arcs.parked_fall import _same_size
from juggletrack.events import FLOOR_MARGIN
from juggletrack.events.catches import hand_line_crossings, landing_catches
from juggletrack.events.drops import is_floor_bound
from juggletrack.types import Arc, Detection, SessionResult

if TYPE_CHECKING:
    from juggletrack.analyze import AnalyzeConfig


def _on(arc: Arc, point: Detection, tol: float) -> bool:
    return hypot(point.x - arc.x_at(point.t), point.y - arc.y_at(point.t)) <= tol


def _rebound(path: list[Detection], flight: Arc, cfg: AnalyzeConfig) -> Detection | None:
    """Find a gravity-consistent rise and fall immediately before stable rest."""
    tol = cfg.resid_tol
    last = path[-1]
    rest = len(path) - 1
    while rest and hypot(path[rest - 1].x - last.x, path[rest - 1].y - last.y) <= tol:
        rest -= 1
    if rest == len(path) - 1 or last.t - path[rest].t < cfg.static_max_span_s:
        return None

    # Locate the first impact independently of the bounce fit. Every
    # observation up to it must belong to the same descending flight.
    bottom = path[rest].y
    crossings = hand_line_crossings(flight, bottom)
    if crossings is None or crossings[1] < flight.t_end:
        return None
    impact = crossings[1]
    start = next((i for i, d in enumerate(path) if d.t > flight.t_end and d.t >= impact), rest)
    points = path[start:rest]
    if len(points) < 4 or not all(_on(flight, d, tol) for d in path[:start]):
        return None

    # Hold back the last moving observation and the start of rest.
    # A real rebound must rejoin the incoming path and lose speed.
    fit = fit_arc(points_array(points[:-1]))
    if (abs(fit.ay - flight.ay) > _GRAVITY_BAND * flight.ay
            or not fit.t_start < fit.apex_t() < points[-1].t
            or not all(_on(fit, d, tol) for d in points)
            or min(points[0].y, points[-1].y) - min(d.y for d in points) <= tol
            or bottom < max(points[0].y, points[-1].y) - tol
            or not 0 < -fit.vy_at(impact) < flight.vy_at(impact)
            or hypot(fit.x_at(impact) - flight.x_at(impact), fit.y_at(impact) - bottom) > tol
            or not _on(fit, path[rest], tol)):
        return None
    sizes = (values_of(leg, "t", "x", "y", "w", "h")
             for leg in (path[:start], points, path[rest:]))
    return path[rest] if _same_size(*sizes) else None


def _trace(
    arc: Arc, arcs: list[Arc], times: list[float], frames: dict[float, list[Detection]],
    hand: float, lowest_hand: float, cfg: AnalyzeConfig,
) -> Detection | None:
    crossing = hand_line_crossings(arc, hand)
    if crossing is None:
        return None
    start = bisect_left(times, crossing[1])
    if start == 0 or start == len(times) or times[start - 1] < arc.apex_t():
        return None
    start -= 1
    stop = bisect_left(times, arc.t_end + arc.duration() + cfg.static_max_span_s)
    if stop <= start:
        return None
    path: list[Detection] = []
    tol = cfg.resid_tol
    rivals = [a for a in arcs if a.id != arc.id and a.t_start <= times[stop - 1] and a.t_end >= times[start]]
    for t in times[start:stop]:
        if path and t - path[-1].t > cfg.link_max_dt:
            break
        if t <= arc.t_end:
            near = [d for d in frames[t] if _on(arc, d, tol)]
        else:
            if not path or path[-1].t < arc.t_end:
                return None
            previous = path[-1]
            near = [d for d in frames[t] if d.y > lowest_hand + FLOOR_MARGIN
                    and hypot(d.x - previous.x, d.y - previous.y) <= cfg.link_max_dist]
        if len(near) != 1:
            break
        point = near[0]
        if any(a.t_start <= t <= a.t_end and _on(a, point, tol) for a in rivals):
            return None
        path.append(point)
    if not path or path[-1].t <= arc.t_end:
        return None
    result = _rebound(path, arc, cfg)
    if result is None:
        return None
    before = bisect_left(times, times[start] - cfg.static_max_span_s)
    if any(hypot(d.x - result.x, d.y - result.y) <= tol
           for t in times[before:start + 1] for d in frames[t]):
        return None

    # While the candidate falls, a visible save could leave a second
    # unexplained detection at the receiving hand. Only already-tracked
    # competing flights can explain observations in that corridor.
    x = arc.x_at(crossing[1])
    for d in path:
        if d.t > result.t:
            break
        for other in frames[d.t]:
            if (other is not d and abs(other.x - x) <= cfg.link_max_dist
                    and other.y >= hand - FLOOR_MARGIN
                    and not any(a.t_start <= crossing[1] <= other.t <= a.t_end
                                and _on(a, other, tol) for a in rivals)):
                return None
    return result


def mark_bouncing_falls(result: SessionResult, dets: list[Detection], cfg: AnalyzeConfig) -> list[Arc]:
    """Mark a floor-bound flight only when one observed path leads to rest."""
    if cfg.static_max_span_s <= 0:
        return result.arcs
    hand = result.hand_line_y
    counted = {e.arc_id for e in landing_catches(result)}
    dropped = {e.arc_id for e in result.drops}
    members = {i for run in result.runs for i in run.arc_ids} - counted - dropped
    candidates = [a for a in result.arcs if a.id in members
                  and a.returned_to_hand_t is None and a.missed_fall_t is None
                  and a.ay > 0 and a.t_start < a.apex_t() < a.t_end and is_floor_bound(a, hand)]
    if not candidates:
        return result.arcs
    frames = defaultdict(list)
    for d in dets:
        if d.confidence > 0:
            frames[d.t].append(d)
    times = sorted(frames)
    hand_heights = [y for a in result.arcs if a.id in counted for y in a.peer_hand_heights()]
    lowest_hand = max(hand, max(hand_heights, default=hand))
    found = [(a, point) for a in candidates
             if (point := _trace(a, result.arcs, times, frames, hand, lowest_hand, cfg)) is not None]
    if len(found) != 1:
        return result.arcs
    arc, point = found[0]
    marked = arc.model_copy(update={
        "missed_fall_t": point.t, "missed_fall_x": point.x, "missed_fall_y": point.y,
    })
    return [marked if a.id == arc.id else a for a in result.arcs]
