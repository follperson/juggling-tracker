"""A held catch can be followed by a separate loss outside the run's flights."""
from __future__ import annotations

from math import hypot, sqrt
from statistics import median

from juggletrack.analyze import AnalyzeConfig
from juggletrack.arcs.extract import _GRAVITY_BAND
from juggletrack.arcs.fit import fit_arc, points_array
from juggletrack.arcs.parked_fall import consistent_box_size
from juggletrack.events import FLOOR_MARGIN
from juggletrack.types import Arc, Detection


def slip_time(
    path: list[Detection], fall: Arc, gravity: float, floor: float, cfg: AnalyzeConfig,
) -> float | None:
    """Check a pause, free fall from rest, smaller bounce and stationary finish."""
    tol = cfg.resid_tol
    minimum = max(3, cfg.min_points)
    if (len(path) < 3 * minimum or gravity <= 0 or abs(fall.ay - gravity) > _GRAVITY_BAND * gravity
            or not consistent_box_size(path, tol)):
        return None
    rest_start = path[-1].t - cfg.static_max_span_s
    rest = [p for p in path if p.t >= rest_start]
    if rest_start <= fall.t_end or len(rest) < minimum:
        return None
    start_x = median(p.x for p in path[:minimum])
    y = median(p.y for p in path[:minimum])
    x = median(p.x for p in rest)
    if floor - y <= FLOOR_MARGIN or abs(median(p.y for p in rest) - floor) > tol:
        return None

    duration = sqrt((floor - y) / gravity)
    if duration < cfg.min_duration:
        return None

    # The low fit can include a sample on the way up. Find the turn
    # in the observations and work back from impact to zero speed.
    for i in range(minimum, len(path) - minimum):
        p = path[i]
        if (abs(p.t - fall.t_end) > cfg.link_max_dt or abs(p.y - floor) > tol
                or not path[i - 1].y < p.y > path[i + 1].y):
            continue
        t = p.t - duration
        if t < max(path[minimum - 1].t, path[0].t + cfg.min_duration):
            continue
        vx = (p.x - start_x) / duration
        for q in path[:i + 1]:
            dt = max(0., q.t - t)
            error = hypot(q.x - start_x - vx * dt, q.y - y - gravity * dt**2)
            if q.y < y - tol or error > 2 * tol:
                break
        else:
            if _settled_bounce(path[i:], floor, gravity, rest_start, x, y, cfg):
                return t
    return None


def _settled_bounce(
    path: list[Detection], floor: float, gravity: float, rest_start: float,
    rest_x: float, hand: float, cfg: AnalyzeConfig,
) -> bool:
    """A low save can stop below the hand. Require a smaller flight back to the floor."""
    tol = cfg.resid_tol
    for j in range(max(3, cfg.min_points) - 1, len(path)):
        if path[j].t > rest_start:
            break
        if abs(path[j].y - floor) > tol or path[j].t - path[0].t < cfg.min_duration:
            continue
        bounce = fit_arc(points_array(path[:j + 1]))
        if (abs(bounce.ay - gravity) <= _GRAVITY_BAND * gravity
                and bounce.t_start < bounce.apex_t() < bounce.t_end
                and tol < floor - bounce.apex_y() < floor - hand
                and bounce.rmse <= tol
                and all(hypot(q.x - rest_x, q.y - floor) <= 2 * tol for q in path[j:])):
            return True
    return False
