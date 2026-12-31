"""Separate a witnessed descending hand carry from an otherwise ballistic fit."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
import math
from statistics import median

from juggletrack.arcs.extract import _GRAVITY_BAND, _prune, picture_shape
from juggletrack.arcs.fit import SupportedArc, fit_arc, points_array, x_residuals
from juggletrack.events import FLOOR_MARGIN, catch_witness_margin
from juggletrack.events.catches import hand_line_crossings
from juggletrack.events.drops import is_floor_bound
from juggletrack.types import Arc, Detection


def _distance(a: Detection, b: Detection) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _continuous_witness(
    points: list[Detection],
    dets: list[Detection],
    times: list[float],
    arcs: list[Arc],
    candidate: Arc,
    tol: float,
    max_dt: float,
    *,
    verified_approach: bool = False,
    lift_start: float | None = None,
) -> bool:
    """Reject gaps, rising bounces and distinguishable competing ball paths.

    Multiple detector boxes within one compact residual-sized group can
    describe one ball. A second separated group near the turn is ambiguous.
    An overlapping fitted flight also vetoes a turn at its crossing.
    """
    for a, b in zip(points, points[1:]):
        if b.frame_idx != a.frame_idx + 1 or not 0 < b.t - a.t <= max_dt:
            return False
        if _distance(a, b) >= 2 * tol and not (verified_approach and b.t <= candidate.t_end):
            return False
        if b.y < a.y - tol / 2 and (lift_start is None or a.t < lift_start):
            return False
    for point in points:
        frame = dets[bisect_left(times, point.t) : bisect_right(times, point.t)]
        neighbors = [d for d in frame if _distance(d, point) < 4 * tol]
        if any(_distance(a, b) > 2 * tol for a in neighbors for b in neighbors):
            return False
        for other in arcs:
            if other.id == candidate.id or not other.t_start <= point.t <= other.t_end:
                continue
            if math.hypot(other.x_at(point.t) - point.x, other.y_at(point.t) - point.y) < 2 * tol:
                return False
    return True


def _smooth_descent(points: list[Detection], arc: Arc, tol: float) -> bool:
    """Each long step into the hand must continue an observed velocity."""
    steps = []
    for a, b in zip(points, points[1:]):
        dt = b.t - a.t
        dx, dy = b.x - a.x, b.y - a.y
        if dt <= 0 or dy <= 0 or dx * arc.bx <= 0:
            return False
        steps.append((dx / dt, dy / dt))
    for i, (a, b) in enumerate(zip(points, points[1:])):
        if _distance(a, b) < 2 * tol:
            continue
        vx, vy = steps[i]
        neighbors = steps[max(0, i - 1) : i] + steps[i + 1 : i + 2]
        if not any(math.hypot(vx - u, vy - v) * (b.t - a.t) < tol for u, v in neighbors):
            return False
    return True


def _lift_after_pause(points: list[Detection], tol: float, max_dt: float) -> float | None:
    """Find a level grip followed by a lift that is still speeding up.

    An airborne rebound slows on its way up. Work back from the last
    frame so a later slip or even a level finish ends the evidence.
    """
    start = len(points) - 1
    later_speed = math.inf
    while start > 0:
        a, b = points[start - 1], points[start]
        if b.t <= a.t:
            return None
        speed = (a.y - b.y) / (b.t - a.t)
        if not 0 < speed < later_speed:
            break
        later_speed = speed
        start -= 1

    # Share the transition sample. Require at least three positions
    # at rest and three rising steps, with time to see both phases.
    if start < 2 or len(points) - start < 4:
        return None
    pivot = points[start]
    if (min(pivot.t - points[0].t, points[-1].t - pivot.t) < max_dt / 2
            or pivot.y - points[-1].y <= tol):
        return None
    pause = [p.y for p in points[:start + 1]]
    return pivot.t if max(pause) - min(pause) <= tol / 2 else None


def held_after_loss(
    dets: list[Detection],
    arcs: list[Arc],
    arc: SupportedArc,
    losses: list[Arc],
    *,
    pending: list[SupportedArc],
    now: float,
    clock_eps_s: float,
    tol: float,
    max_dt: float,
) -> bool:
    """Did this ball level off and turn above a different ball's fall?

    When a run collapses, the rolling hand estimate can leave even the
    *caught* balls below the hands. A depth comparison alone cannot tell
    a low catch from a second ball headed for the floor.
    """
    if not (losses or pending) or not arc.bx or not arc._members:
        return False
    dets = sorted(dets, key=lambda d: (d.t, -d.confidence, d.x, d.y))
    times = [d.t for d in dets]
    frames: dict[int, list[Detection]] = defaultdict(list)
    for d in dets:
        frames[d.frame_idx].append(d)

    # Start on the observed descent. A projected endpoint could belong
    # to another ball or to an object already at rest.
    # The fit may extend into the hand. Include its last link interval
    # so a gap just before the fitted endpoint cannot hide a handoff.
    incoming = {}
    for d in dets:
        if 0 <= arc.t_end - d.t <= max_dt and (d.t, d.x, d.y) in arc._members:
            incoming.setdefault(d.frame_idx, d)
    approach = list(incoming.values())
    if len(approach) < 2 or approach[-1].t != arc.t_end or approach[-2].y >= approach[-1].y:
        return False
    # A slower camera can put successive points of the same descent
    # beyond the usual step limit. Require support on an adjacent interval.
    long_steps = any(_distance(a, b) >= 2 * tol for a, b in zip(approach, approach[1:]))
    if long_steps and not _smooth_descent(approach, arc, tol):
        return False
    end = approach[-1]
    direction = 1 if arc.bx > 0 else -1
    path = [end]
    # Follow through the turn. Stopping as soon as the ball levels out
    # can hide a slip just after the save.
    while path[-1].frame_idx + 1 in frames:
        last = path[-1]
        point = min(frames[last.frame_idx + 1], key=lambda d: _distance(d, last))
        if _distance(point, last) >= 2 * tol:
            break
        if not long_steps and point.t - end.t > arc.duration():
            break
        path.append(point)

    turn = max(path, key=lambda d: direction * d.x)
    last = path[-1]
    if (direction * (turn.x - end.x) < 2 * tol or direction * (turn.x - last.x) < 2 * tol
            or turn.y - end.y < tol or last.t - turn.t < max_dt):
        return False
    # A rebound or a sideways deflection can still be a miss.
    after_turn = path[path.index(turn):]
    level = [p.y for p in after_turn]
    if len(level) < 3 or arc.y_at(last.t) - last.y < FLOOR_MARGIN:
        return False
    lift_start = None
    if max(level) - min(level) > tol:
        # Only a shutdown with both losses pending can use the lift.
        # A nearby ball taking over after contact can mimic the rise.
        if (losses or not pending or abs(last.t - now) > clock_eps_s
                or any(len(frames[p.frame_idx]) != 1 for p in approach + path[1:])):
            return False
        lift_start = _lift_after_pause(after_turn, tol, max_dt)
        if lift_start is None:
            return False
    usual = median(level[:-1])
    sinking = last.y > min(level[-2], usual)
    current = last.t == now
    if long_steps:
        # File timestamps and the playback clock can round the same
        # frame differently (e.g. 140 / 25 versus 140 * 0.04).
        current = abs(last.t - now) <= clock_eps_s
        # Observe the hold for longer only to rule out a later slip.
        # The turn itself must still settle within one flight.
        if turn.t - end.t + max_dt > arc.duration():
            return False
        # A second ball could take over at contact while the first falls
        # away between frames. Require one visible path through the
        # current frame. Blank frames after the last detection count.
        if not current or any(len(frames[p.frame_idx]) != 1 for p in approach + path[1:]):
            return False
        # Reject rebounds and departures from the initial hold.
        if any(b.y < a.y for a, b in zip(path, path[1:]) if a.t < turn.t):
            return False
        # A small rebound can fit inside the usual height tolerance.
        # Only discount movement within the scatter of the same ball
        # in free flight. Exclude the approach, where the hand intervenes.
        if lift_start is None and max(level) - min(level) > tol / 2:
            return False
        if sinking:
            # At shutdown a single high center can make the return to
            # level look like a fall. Require the same height earlier
            # in the hold so a new wrist lift cannot hide a release.
            if not pending or len(level) < 5 or level[-2] < min(level[1:-2]):
                return False
            if last.y > min(level[-3], usual):
                return False
        if lift_start is None and max(level) > min(level[1:]):
            free = [d for d in dets if d.t < approach[0].t and (d.t, d.x, d.y) in arc._members]
            if len({d.t for d in free}) < 4:
                return False
            fit = fit_arc(points_array(free))
            errors = [d.y - fit.y_at(d.t) for d in free]
            scatter = max(errors) - min(errors)
            if max(level) - min(level[1:]) > scatter:
                return False
            if sinking:
                # Even allowing for the observed scatter, the final step
                # must be shorter than one frame of free fall from rest.
                # Use the shortest step so a slowdown cannot raise it.
                dt = min(b.t - a.t for a, b in zip(path, path[1:]))
                if last.y - level[-2] + scatter >= fit.ay * dt**2:
                    return False
                sinking = False
    if not _continuous_witness(
        approach + path[1:], dets, times, arcs, arc, tol, max_dt,
        verified_approach=long_steps, lift_start=lift_start,
    ):
        return False
    # If the grip disappears and a ball emerges lower on that side,
    # a slip is still possible.
    if any(last.t < d.t <= last.t + max_dt and abs(d.x - last.x) < 4 * tol
           and d.y > last.y + tol for d in dets):
        return False
    # A second object taking over at contact must not hide the fall.
    if any(arc.t_end < d.t <= last.t and d.y > turn.y + tol
           and math.hypot(d.x - arc.x_at(d.t), d.y - arc.y_at(d.t)) < 2 * tol for d in dets):
        return False
    if any(_lower_fall(frames, loss, turn, tol, max_dt) for loss in losses):
        return True

    # On shutdown both reports may still be pending. With no later
    # frames to reveal a slip, require the grip through the final frame
    # and reject a renewed descent even within the level band.
    if not pending or not current or sinking:
        return False
    # See both balls in the same frames. A projected fall or a second
    # fit of the same observations cannot establish a separate loss.
    above = {t: y for t, _, y in arc._members}
    for loss in pending:
        witnessed = {(t, x, y) for t, x, y in loss._members
                     if t in above and above[t] + FLOOR_MARGIN < y}
        if _lower_fall(frames, loss, turn, tol, max_dt, witnessed):
            return True
    return False


def _lower_fall(
    frames: dict[int, list[Detection]], loss: Arc, turn: Detection, tol: float, max_dt: float,
    witnessed: set[tuple[float, float, float]] | None = None,
) -> bool:
    """Require two consecutive descending observations below the turn on that side."""
    def below(d: Detection) -> bool:
        if witnessed is not None and (d.t, d.x, d.y) not in witnessed:
            return False
        return (abs(d.t - loss.t_end) <= max_dt and loss.vy_at(d.t) > 0
                and abs(d.x - loss.x_at(d.t)) < 2 * tol and abs(d.x - turn.x) < 4 * tol
                and d.y > turn.y + FLOOR_MARGIN)

    return any(b.y > a.y + tol and b.t > a.t and below(b)
               for frame in frames.values() for a in frame
               if below(a) and abs(a.y - loss.y_at(a.t)) < FLOOR_MARGIN
               for b in frames.get(a.frame_idx + 1, ()))


def _trim_candidate(
    arc: Arc,
    arcs: list[Arc],
    dets: list[Detection],
    times: list[float],
    hand: float,
    tol: float,
    link_max_dt: float,
    g_range: tuple[float, float],
    min_points: int,
    min_duration: float,
    shape: float,
) -> Arc:
    by_frame: dict[int, list[Detection]] = defaultdict(list)
    for d in dets[bisect_left(times, arc.t_start) : bisect_right(times, arc.t_end)]:
        residual = max(abs(d.x - arc.x_at(d.t)), abs(d.y - arc.y_at(d.t)))
        if residual < 2 * tol:
            by_frame[d.frame_idx].append(d)
    samples = [max(boxes, key=lambda d: d.confidence) for boxes in by_frame.values()]
    observed = len(samples)
    if observed < min_points:
        return arc

    # Extra consecutive observations corroborate the turn, without extending
    # the reported flight. Stop at the linker's existing time/distance budget.
    after: dict[int, list[Detection]] = defaultdict(list)
    for d in dets[bisect_right(times, arc.t_end) : bisect_right(times, arc.t_end + link_max_dt)]:
        after[d.frame_idx].append(d)
    previous = samples[-1]
    while previous.frame_idx + 1 in after:
        nearby = min(after[previous.frame_idx + 1], key=lambda d: _distance(d, previous))
        if _distance(nearby, previous) >= 2 * tol:
            break
        samples.append(nearby)
        previous = nearby

    direction = 1 if arc.bx > 0 else -1
    lateral = [
        direction * median(d.x for d in samples[max(0, i - 1) : i + 2]) for i in range(len(samples))
    ]
    possible = [
        i for i, d in enumerate(samples[:observed]) if d.t >= arc.apex_t() and d.y >= hand - 2 * tol
    ]
    if not possible:
        return arc
    pivot = max(possible, key=lateral.__getitem__)
    if pivot < 4 or pivot >= observed - 1 or pivot + 2 >= len(samples):
        return arc
    if samples[pivot].y > hand + FLOOR_MARGIN:
        return arc
    if lateral[pivot] - lateral[0] < 2 * tol:
        return arc
    # Two later samples must move back sideways while continuing down.
    returned = [
        j
        for j in range(pivot + 1, len(samples))
        if lateral[pivot] - lateral[j] >= tol and samples[j].y - samples[pivot].y >= tol
    ]
    if len(returned) < 2:
        return arc
    keep = [d for boxes in by_frame.values() for d in boxes if d.t <= samples[pivot].t]
    retained = points_array(keep)
    if retained[-1, 0] <= retained[0, 0]:
        return arc
    refit = fit_arc(retained, arc.id)
    if x_residuals(refit, retained).max() > 2 * tol:
        return arc
    if not _prune([refit], g_range, tol, min_points, min_duration, shape):
        return arc
    if abs(refit.ay - arc.ay) > arc.ay * _GRAVITY_BAND or is_floor_bound(refit, hand):
        return arc
    # A turn well after the predicted landing can be an ordinary movement
    # of a ball already held. Require the same time agreement we use when
    # relying on the last observed point to witness a catch.
    crossings = hand_line_crossings(refit, hand)
    if crossings is None:
        return arc
    release, landing = crossings
    if abs(samples[pivot].t - landing) > catch_witness_margin(landing - release):
        return arc
    # A sideways deflection alone is also consistent with a missed ball.
    # Catching must slow the descent relative to the incoming ballistic fit,
    # witnessed in two consecutive observations on the same continuous path.
    departed = [
        j for j in range(pivot + 1, len(samples)) if refit.y_at(samples[j].t) - samples[j].y >= tol
    ]
    pair_end = next((b for a, b in zip(departed, departed[1:]) if b == a + 1), None)
    if pair_end is None:
        return arc
    if not _continuous_witness(
        samples[pivot - 1 : max(returned[1], pair_end) + 1],
        dets,
        times,
        arcs,
        arc,
        tol,
        link_max_dt,
    ):
        return arc
    # The ball stayed in the hand through the original endpoint. Other
    # flights still need that height when distinguishing a catch from a miss.
    start_y, end_y = arc.peer_hand_heights()
    return refit.model_copy(update={"carry_fit_start_y": start_y, "carry_fit_end_y": end_y})


def trim_hand_carry(
    dets: list[Detection],
    arcs: list[Arc],
    hand: float,
    tol: float,
    *,
    link_max_dt: float = 0.18,
    g_range: tuple[float, float] = (0.1, 16.0),
    min_points: int = 6,
    min_duration: float = 0.15,
) -> list[Arc]:
    """Trim only unambiguous floor-bound flight tails carrying with a hand.

    Runs once after extraction. Caller preserves its pre-trim shared hand
    line so changing a candidate cannot shift unrelated events.
    """
    candidates = [a for a in arcs if is_floor_bound(a, hand) and a.t_start < a.apex_t() < a.t_end]
    if not candidates:
        return arcs
    dets = sorted(dets, key=lambda d: (d.t, -d.confidence, d.x, d.y))
    times = [d.t for d in dets]
    shape = picture_shape(dets)
    replacements = {
        a.id: _trim_candidate(
            a, arcs, dets, times, hand, tol, link_max_dt, g_range, min_points, min_duration, shape
        )
        for a in candidates
    }
    return [replacements.get(a.id, a) for a in arcs]
