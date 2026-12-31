"""Confirm an uncounted descent that visibly rebounds and comes to rest."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import pairwise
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


def _separated(a: Arc, b: Arc, first: float, last: float, gap: float) -> bool:
    """Certify that one coordinate separates the two residual tubes throughout."""
    xs = [a.x_at(t) - b.x_at(t) for t in (first, last)]
    if min(xs) > gap or max(xs) < -gap:
        return True
    ts = [first, last]
    curvature = a.ay - b.ay
    if curvature:
        extremum = first - (a.vy_at(first) - b.vy_at(first)) / (2 * curvature)
        if first < extremum < last:
            ts.append(extremum)
    ys = [a.y_at(t) - b.y_at(t) for t in ts]
    return min(ys) > gap or max(ys) < -gap


def _separate_return(
    rival: Arc, flight: Arc, crossing: float, path: list[Detection],
    times: list[float], frames: dict[float, list[Detection]], hand: float,
    lowest_hand: float, cfg: AnalyzeConfig,
) -> bool:
    """Verify a separately launched, observed flight into the receiving hand."""
    tol = cfg.resid_tol
    x = flight.x_at(crossing)
    if (abs(rival.ay - flight.ay) > _GRAVITY_BAND * flight.ay
            or not rival.t_start < rival.apex_t() < rival.t_end
            or rival.t_end < crossing):
        return False

    begin = bisect_left(times, rival.t_start)
    end = bisect_right(times, rival.t_end)
    observed = times[begin:end]
    if any(b - a > cfg.link_max_dt for a, b in pairwise(observed)):
        return False
    points = []
    for t in observed:
        matches = [d for d in frames[t] if _on(rival, d, tol)]
        if len(matches) != 1:
            return False
        points.append(matches[0])
    if len(points) < 4:
        return False
    launch, arrival = points[0], points[-1]
    if (launch.t != rival.t_start or arrival.t != rival.t_end
            or abs(launch.y - hand) > tol or abs(arrival.y - hand) > tol
            or abs(launch.x - x) <= cfg.link_max_dist or abs(arrival.x - x) > cfg.link_max_dist
            or min(d.y for d in points) >= min(launch.y, arrival.y) - tol
            or any(hypot(a.x - b.x, a.y - b.y) > cfg.link_max_dist for a, b in pairwise(points))):
        return False
    # A detector need not give the same box at both ends. Reject changes
    # as large as a whole prop or the path tolerance, whichever is smaller.
    for side in ([d.w for d in points if d.w > 0], [d.h for d in points if d.h > 0]):
        if side and max(side) - min(side) >= min(tol, min(side)):
            return False

    if rival.t_start > crossing:
        # An opposite-hand launch after the miss needs simultaneous evidence
        # of the target already below any observed reception height.
        if not any(d.t == rival.t_start and d.y > lowest_hand + FLOOR_MARGIN for d in path):
            return False
    elif not any(rival.apex_t() < d.t < crossing for d in points):
        return False

    # Exclude a hand-off between fits even if the nearest observations fall
    # on opposite sides of the crossing. After the target fit ends, _trace
    # already requires the continuation to stay below the hands.
    first, last = max(rival.t_start, flight.t_start), min(rival.t_end, flight.t_end)
    if first > last:
        return True
    spans = [(first, crossing), (crossing, last)] if first < crossing < last else [(first, last)]
    return all(_separated(flight, rival, start, stop, 2 * tol) for start, stop in spans)


def _trace(
    arc: Arc, arcs: list[Arc], times: list[float], frames: dict[float, list[Detection]],
    hand: float, lowest_hand: float, cfg: AnalyzeConfig,
) -> tuple[Detection, bool] | None:
    """Return the rest point and whether it relies on a separate return."""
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

    # A visible save could leave a second unexplained detection at the hand.
    # A tracked flight outside the original timing window needs independent
    # evidence that it launched separately before it can explain the box.
    x = arc.x_at(crossing[1])
    returns: dict[int, bool] = {}
    for d in path:
        if d.t > result.t:
            break
        for other in frames[d.t]:
            if other is d or abs(other.x - x) > cfg.link_max_dist or other.y < hand - FLOOR_MARGIN:
                continue
            matching = [a for a in rivals if a.t_start <= other.t <= a.t_end and _on(a, other, tol)]
            if any(a.t_start <= crossing[1] <= other.t for a in matching):
                continue
            if len(matching) != 1:
                return None
            rival = matching[0]
            if rival.id not in returns:
                returns[rival.id] = _separate_return(
                    rival, arc, crossing[1], path, times, frames, hand, lowest_hand, cfg,
                )
            if not returns[rival.id]:
                return None
    return result, bool(returns)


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
    found = []
    with_return = []
    for arc in candidates:
        trace = _trace(arc, result.arcs, times, frames, hand, lowest_hand, cfg)
        if trace is not None:
            point, needs_return = trace
            if needs_return:
                with_return.append((arc, point))
            else:
                found.append((arc, point))
    # Keep the original decision if one or more isolated falls already
    # qualify. A second run must not erase a previously confirmed drop.
    if not found:
        found = with_return
    if len(found) != 1:
        return result.arcs
    arc, point = found[0]
    marked = arc.model_copy(update={
        "missed_fall_t": point.t, "missed_fall_x": point.x, "missed_fall_y": point.y,
    })
    return [marked if a.id == arc.id else a for a in result.arcs]
