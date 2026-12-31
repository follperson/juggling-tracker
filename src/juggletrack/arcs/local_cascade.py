"""Find self-supported local crossing-flight cohorts before global event gates.

The returned groups are proposals for the caller to reconcile with its existing
arcs. Each accepted flight needs observed upward and downward displacement.
Only the explicit parked-cell retry can bridge a missing apex.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from math import floor, hypot
from typing import TYPE_CHECKING

import numpy as np

from juggletrack.arcs.extract import (
    _USUAL_G_MAX, _pair_frame, _same_flight, assign_detections, crosses_too_fast,
    filter_static_detections, fit_gravity_range, picture_shape,
)
from juggletrack.arcs.fit import fit_arc, points_array, values_of, x_residuals, y_residuals
from juggletrack.arcs.parked_fall import _same_size, consistent_box_size
from juggletrack.arcs.recover import propose_apex_flights, stable_cohort
from juggletrack.events import CATCH_EXTRAPOLATION_MARGIN, FLOOR_MARGIN
from juggletrack.events.catches import derive_events, hand_line_crossings, landing_catches
from juggletrack.events.handline import estimate_hand_line
from juggletrack.events.runs import estimate_period
from juggletrack.tracking.offline import associate_detections
from juggletrack.types import Arc, Detection

if TYPE_CHECKING:
    from juggletrack.analyze import AnalyzeConfig
    from juggletrack.types import SessionResult


@dataclass(frozen=True)
class LocalFlightGroup:
    arcs: tuple[Arc, ...]
    hand_line: float
    # An interrupted launch explains detections but is never a reception.
    pending: Arc | None = None


def _verify(
    group: list[Arc], tol: float, *, allow_terminal_launch: bool = False,
) -> LocalFlightGroup | None:
    if len(group) < 4:
        return None
    # Far-below-hand endpoints are held objects or descending drops. Estimate
    # provisionally, trim those endpoints, then require a stable remaining line.
    hand = estimate_hand_line(group)
    group = [a for a in group if max(a.y_at(a.t_start), a.y_at(a.t_end))
             <= hand + FLOOR_MARGIN]
    if len(group) < 4:
        return None
    hand = estimate_hand_line(group)
    gravity = float(np.median([a.ay for a in group]))
    height = float(np.median([hand - a.apex_y() for a in group]))
    if gravity <= 0 or height <= 2 * tol:
        return None
    if any(abs(a.ay - gravity) > .2 * gravity for a in group):
        return None
    endpoints = [a.y_at(t) for a in group for t in (a.t_start, a.t_end)]
    # A changing camera/hand-height cohort cannot borrow one shared line.
    if float(np.median(np.abs(np.asarray(endpoints) - hand))) > .5 * height:
        return None
    accepted = []
    for a in group:
        roots = hand_line_crossings(a, hand)
        if roots is None:
            continue
        launch, landing = roots
        if launch < a.t_start - CATCH_EXTRAPOLATION_MARGIN:
            continue
        if landing > a.t_end + CATCH_EXTRAPOLATION_MARGIN:
            continue
        if a.y_at(a.t_end) > hand + FLOOR_MARGIN:
            continue
        if derive_events([a], hand)[1]:
            accepted.append(a)
    # When every catch needs a later rethrow, the last launch can
    # corroborate a previous catch even if its own landing is cut off.
    # _rethrown_prefix cannot credit that last ball. Otherwise require
    # a terminal descent to reach the hand within the fit tolerance.
    if not allow_terminal_launch:
        last_observation = max((a.t_end for a in accepted), default=0.)
        accepted = [a for a in accepted if hand_line_crossings(a, hand)[1] <= last_observation
                    or a.y_at(a.t_end) >= hand - tol]
    # Both directions must have repeated independent observations. This is a
    # crossing pattern witness, not an inference from an expected catch clock.
    if (len(accepted) < 4 or sum(a.bx > .02 for a in accepted) < 2
            or sum(a.bx < -.02 for a in accepted) < 2):
        return None
    right = [a.x_at(hand_line_crossings(a, hand)[1]) for a in accepted if a.bx > .02]
    left = [a.x_at(hand_line_crossings(a, hand)[1]) for a in accepted if a.bx < -.02]
    if float(np.median(right)) - float(np.median(left)) < 2 * tol:
        return None
    directions = [a.bx > 0 for a in accepted]
    if sum(a != b for a, b in zip(directions, directions[1:])) < .75 * (len(accepted) - 1):
        return None
    return LocalFlightGroup(tuple(accepted), hand)


def _different_sizes(first: list[Detection], second: list[Detection]) -> bool:
    """Disjoint ranges of box area suggest a switch to another prop."""
    a, b = ([d.w * d.h for d in leg if d.w > 0 and d.h > 0] for leg in (first, second))
    return bool(a and b) and (min(a) > max(b) or min(b) > max(a))


def _rethrown_prefix(
    group: LocalFlightGroup, tracks: dict[int, list[Detection]], tol: float, *, sparse: bool,
) -> LocalFlightGroup | None:
    """A cut at the hand looks just like a catch. Stop before unverified landings."""
    by_id = {a.id: a for a in group.arcs}
    throws, catches = derive_events(list(group.arcs), group.hand_line)
    beat = estimate_period(throws)
    lowest_launch = max(a.y_at(a.t_start) for a in group.arcs)
    landing_limit = lowest_launch + (1e-9 if sparse else tol)
    descent_limit = float("inf")
    if sparse:
        # A low launch elsewhere can hide a miss. Gravity makes the
        # two legs symmetric. Require repeated support on each leg:
        # this landing cannot be its own only example of a long descent.
        ascent = sorted(a.apex_t() - a.t_start for a in group.arcs)
        descent = sorted(a.t_end - a.apex_t() for a in group.arcs)
        descent_limit = min(ascent[-2], descent[-2]) + 1e-9
    previous = -1
    confirmed = []
    for catch in catches:
        a = by_id[catch.arc_id]
        i = bisect_right(throws, max(catch.t, a.t_end), key=lambda e: e.t)
        if i <= previous or i == len(throws):
            break
        launch = throws[i]
        b = by_id[launch.arc_id]
        if (launch.t - catch.t > beat or abs(launch.x - catch.x) > tol
                or a.bx * b.bx >= 0 or b.t_start <= a.t_end
                or a.y_at(a.t_end) > landing_limit or a.t_end - a.apex_t() > descent_limit
                or _different_sizes(tracks[a.id], tracks[b.id])):
            break
        confirmed.append(a)
        previous = i
    return LocalFlightGroup(tuple(confirmed), group.hand_line) if confirmed else None


def _bridge_apex(
    track: list[Detection], idx: int, shape: float, cfg: AnalyzeConfig,
) -> Arc | None:
    """Require one gap, with at least three observations on each side of the turn."""
    if len(track) < max(6, cfg.min_points):
        return None
    rows = points_array(track)
    gaps = np.flatnonzero(np.diff(rows[:, 0]) > cfg.link_max_dt)
    if len(gaps) != 1:
        return None
    split = gaps[0] + 1
    if min(split, len(track) - split) < 3 or _different_sizes(track[:split], track[split:]):
        return None
    a = fit_arc(rows, idx)
    if (a.duration() < cfg.min_duration or not cfg.g_range[0] <= 2 * a.ay <= cfg.g_range[1]
            or crosses_too_fast(a, shape) or not track[split - 1].t < a.apex_t() < track[split].t
            or np.max(np.hypot(x_residuals(a, rows), y_residuals(a, rows))) > cfg.resid_tol):
        return None
    return a


def recover_parked_cascade(
    dets: list[Detection], cfg: AnalyzeConfig,
) -> tuple[LocalFlightGroup, list[Detection]] | None:
    """Retry an empty recording when one stationary cell hid the tops of the throws.

    Use only observations outside the cell, including for contact timing.
    One unexplained track vetoes the retry, even a short one near the hand.
    """
    def cell(x: float, y: float) -> tuple[int, int]:
        return floor(x / cfg.static_cell), floor(y / cfg.static_cell)

    seen = [d for d in dets if d.confidence > 0]
    moving = filter_static_detections(seen, cell=cfg.static_cell, max_span_s=cfg.static_max_span_s)
    if not moving or len(moving) == len(seen):
        return None
    hidden = {cell(d.x, d.y) for d in seen} - {cell(d.x, d.y) for d in moving}
    if len(hidden) != 1:
        return None

    # A fast launch can lose its second point before velocity is known.
    # Try the ordinary radius first, then twice that. Allow up to three
    # link intervals only across the missing top of each flight.
    moving.sort(key=lambda d: (d.t, d.x, d.y, d.confidence))
    shape = picture_shape(moving)
    # With sparse sampling only three points may precede a hidden
    # apex. A linear prediction can send that ball into another track.
    # Retry that gap only after the ordinary assignments fail. Every
    # proposed link still needs three observations on the way down.
    wide = 2 * cfg.link_max_dist
    for distance, turn_gap in ((cfg.link_max_dist, None), (wide, None), (wide, cfg.link_max_dt)):
        try:
            points = associate_detections(
                moving, max_gap_s=3 * cfg.link_max_dt, max_distance=distance, turn_gap_s=turn_gap,
            )
        except ValueError:
            return None  # no consistent frame clock for motion association
        tracks: dict[int, list[Detection]] = defaultdict(list)
        for point in points:
            tracks[point.track_id].append(point.detection)
        flights = []
        for idx, track in tracks.items():
            a = _bridge_apex(track, idx, shape, cfg)
            if a is None or cell(a.x_at(a.apex_t()), a.apex_y()) not in hidden:
                break
            flights.append(a)
        else:
            flights.sort(key=lambda a: a.t_start)
            if any(a.bx * b.bx >= 0 for a, b in pairwise(flights)):
                continue
            # Do not revisit dense cascades just to relax the terminal check.
            if turn_gap is not None and not any(
                track[3].t - track[2].t > turn_gap for track in tracks.values()
            ):
                continue
            group = _verify(flights, cfg.resid_tol, allow_terminal_launch=turn_gap is not None)
            if group is not None and len(group.arcs) == len(flights):
                prefix = _rethrown_prefix(group, tracks, cfg.resid_tol, sparse=turn_gap is not None)
                if prefix is not None:
                    return prefix, moving
    return None


def recover_held_cascade(
    original: SessionResult, dets: list[Detection], cfg: AnalyzeConfig,
    relink: Callable[[], list[Arc]],
) -> LocalFlightGroup | None:
    """Revisit a sparse crossing when every arrival can be checked against a visible hold."""
    if not original.drops and (len(original.runs) != 1
                               or set(original.runs[0].arc_ids) != {a.id for a in original.arcs}):
        return None
    if any(set(d.signals) != {"floor_descent", "periodicity_collapse"} for d in original.drops):
        return None
    frames: dict[float, list[Detection]] = defaultdict(list)
    for d in dets:
        frames[d.t].append(d)
    times = sorted(frames)
    if (any(len(frame) > 3 for frame in frames.values())
            or any(not cfg.link_max_dt / 2 < b - a <= cfg.link_max_dt for a, b in pairwise(times))):
        return None

    arcs = relink()
    tol = cfg.resid_tol
    group = _verify(arcs, tol)
    terminal = None
    descent = None
    if group is None or len(group.arcs) != len(arcs):
        # A flight cut off in midair can explain the last few frames, but
        # cannot establish the hand line or earn a catch. Only remove that
        # final fit from the check, never an unexplained interior gap.
        if original.drops or not arcs or arcs[-1].t_end != times[-1]:
            return None
        group = _verify(arcs[:-1], tol, allow_terminal_launch=True)
        if group is None or len(group.arcs) != len(arcs) - 1:
            return None
        terminal = arcs[-1]
        if terminal.y_at(terminal.t_end) >= group.hand_line - tol:
            return None
        ending = original.runs[0].end_reason
        if derive_events([terminal], group.hand_line)[1]:
            # A descent can project a catch beyond the cut. Require a
            # distinct later launch alongside it through the last frame.
            crossing = hand_line_crossings(terminal, group.hand_line)
            if crossing is None or crossing[1] <= times[-1]:
                return None
            last = max(original.arcs, key=lambda a: a.t_start)
            if ending != "video_end":
                # If both passes missed the launch, the original run can
                # look like a normal stop. Check the remaining centers.
                if ending != "stop" or last.t_start >= terminal.t_start:
                    return None
                launch = _last_rethrow(arcs, frames, times, group.hand_line, cfg)
                if launch is None:
                    return None
                last = launch
            if (last.t_start <= terminal.t_start or last.t_end != times[-1]
                    or last.y_at(last.t_end) >= group.hand_line - tol
                    or derive_events([last], group.hand_line)[1]):
                return None
            descent = terminal
            terminal = last.model_copy(update={"id": max(a.id for a in arcs) + 1})
            arcs = [*arcs, terminal]
        elif ending != "video_end":
            return None
    hand = group.hand_line
    if (any(d.y > hand + tol for d in dets)
            or stable_cohort(arcs, hand, tol) is None
            or any(a.bx * b.bx >= 0 for a, b in pairwise(arcs))):
        return None

    # All three balls must stay visible from the third launch until the
    # last landing. A missing prop could be the very drop under review.
    end = bisect_left(times, arcs[-1].t_end) if terminal is None else len(times)
    if any(len(frames[t]) != 3 for t in times[bisect_left(times, arcs[2].t_start):end]):
        return None

    if not original.drops:
        return _restore_held_arrivals(
            original, arcs, hand, frames, times, cfg, terminal=terminal, descent=descent,
        )
    if hand <= original.hand_line_y + FLOOR_MARGIN:
        return None

    # Require a distinct observation for each flight at every sample.
    # Only the hands can explain observations outside the fitted flights.
    owners = assign_detections(dets, arcs, resid_tol=tol, time_margin=0.)
    assigned = {id(d): owner for d, owner in zip(dets, owners, strict=True)}
    tracks: dict[int, dict[float, Detection]] = defaultdict(dict)
    for d, owner in zip(dets, owners, strict=True):
        if owner < 0:
            if abs(d.y - hand) > tol:
                return None
        elif d.t in tracks[owner]:
            return None
        else:
            tracks[owner][d.t] = d

    witnessed = []
    for a in arcs:
        track = tracks[a.id]
        first = bisect_left(times, a.t_start)
        last = bisect_right(times, a.t_end)
        if len(track) != last - first:
            return None
        _, landing = hand_line_crossings(a, hand)
        x = a.x_at(landing)
        i = bisect_right(times, landing)
        if not first + 3 <= i <= last or i + 1 >= len(times):
            return None
        # An earlier hold can outlast the incoming ball, even if the
        # holder moves just before contact. Watch the whole approach
        # and require three distinct centers through the hold.
        approach = times[i - 3:i]
        occupied = any(d is not track[t] and hypot(d.x - x, d.y - hand) <= cfg.link_max_dist
                       for t in approach for d in frames[t])
        if occupied or any(len(frames[t]) != 3 for t in times[i:i + 2]):
            if a is arcs[-1]:
                break
            return None
        held = []
        for t in times[i:i + 2]:
            near = [d for d in frames[t] if hypot(d.x - x, d.y - hand) <= tol]
            if len(near) != 1 or assigned[id(near[0])] not in (-1, a.id):
                return None
            held.append(near[0])
        if not consistent_box_size([track[t] for t in approach] + held, tol):
            return None
        witnessed.append(a)

    # A later attempt elsewhere must not replace an earlier arrival or
    # explain away a drop. Match both kinds of event to distinct flights.
    old = {a.id: a for a in original.arcs}
    arrivals = {c.arc_id: c.t for c in derive_events(witnessed, hand)[1]}
    taken = set()
    for event in [*landing_catches(original), *original.drops]:
        if event.arc_id is None:
            return None
        prior = old[event.arc_id]
        matches = [a.id for a in witnessed
                   if abs(arrivals[a.id] - event.t) <= CATCH_EXTRAPOLATION_MARGIN and a.bx * prior.bx > 0
                   and _same_flight(a, prior, cfg.arc_dedup_overlap_frac, cfg.link_max_dist, 5)]
        if len(matches) != 1 or matches[0] in taken:
            return None
        taken.add(matches[0])
    return LocalFlightGroup(tuple(witnessed), hand)


def _last_rethrow(
    arcs: list[Arc], frames: dict[float, list[Detection]], times: list[float],
    hand: float, cfg: AnalyzeConfig,
) -> Arc | None:
    """Look for a final launch interrupted before its apex."""
    previous, arriving, falling = arcs[-3:]
    tol = cfg.resid_tol
    _, held_at = hand_line_crossings(previous, hand)
    _, arrived = hand_line_crossings(arriving, hand)
    tail = []
    for t in times[bisect_right(times, previous.t_end):]:
        frame = frames[t]
        if len(frame) != 3 or t < max(arriving.t_start, falling.t_start):
            return None
        # The other two balls must account for distinct observations at
        # every sample, including the arrival at the opposite hand.
        predictions = [(falling.id, falling.x_at(t), falling.y_at(t))]
        if t <= arriving.t_end:
            predictions.append((arriving.id, arriving.x_at(t), arriving.y_at(t)))
        else:
            predictions.append((arriving.id, arriving.x_at(arrived), hand))
        used = _pair_frame(values_of(frame, "x", "y"), predictions, tol)
        if len(used) != 2:
            return None
        tail.extend(d for i, d in enumerate(frame) if i not in used)

    # See the same ball at rest and then rising. Keep the held samples
    # out of the ballistic fit, since the ball takes off between frames.
    x = previous.x_at(held_at)
    first = next((i for i, d in enumerate(tail) if d.y < hand - tol), len(tail))
    rise = tail[first:]
    if (first < 2 or len(rise) < max(6, cfg.min_points)
            or any(hypot(d.x - x, d.y - hand) > tol for d in tail[:first])
            or any(b.y >= a.y for a, b in pairwise(rise))
            or _size_step(tail) or not consistent_box_size(tail, tol)):
        return None
    rows = points_array(rise)
    path = fit_arc(rows)
    # A late sideways motion can look like a launch. Require the same
    # gravity and height as the completed flights and a path between hands.
    cohort = stable_cohort(arcs[:-1], hand, tol)
    if cohort is None or path.ay <= 0 or path.duration() < cfg.min_duration:
        return None
    gravity, apex, _, _ = cohort
    if (abs(path.ay - gravity) > .2 * gravity or abs(path.apex_y() - apex) > tol
            or path.apex_t() < path.t_end or not cfg.g_range[0] <= 2 * path.ay <= cfg.g_range[1]
            or np.max(np.hypot(x_residuals(path, rows), y_residuals(path, rows))) > tol):
        return None
    start, end = hand_line_crossings(path, hand)
    if (not tail[first - 1].t < start < path.t_start or abs(path.x_at(start) - x) > tol
            or abs(path.x_at(end) - arriving.x_at(arrived)) > tol):
        return None
    return path


def _observed_flights(
    arcs: list[Arc], frames: dict[float, list[Detection]], times: list[float], hand: float, tol: float,
    *, check_rethrows: bool,
) -> dict[int, dict[float, Detection]] | None:
    """Match a distinct center to each fitted flight at every sample."""
    tracks: dict[int, dict[float, Detection]] = defaultdict(dict)
    predictions = defaultdict(list)
    apexes = {a.id: a.apex_t() for a in arcs}
    holds = defaultdict(list)
    for i, a in enumerate(arcs):
        for t in times[bisect_left(times, a.t_start):bisect_right(times, a.t_end)]:
            predictions[t].append((a.id, a.x_at(t), a.y_at(t)))
        # A spare can enter while a different held ball is occluded, then
        # replace a missed catch. Account for the whole hold, even before
        # the next approach begins. Each ball is rethrown three beats later.
        release = arcs[i + 3].t_start if i + 3 < len(arcs) else float("inf")
        if release <= a.t_end:
            return None
        _, landing = hand_line_crossings(a, hand)
        for t in times[bisect_right(times, a.t_end):bisect_left(times, release)]:
            holds[t].append((a.id, a.x_at(landing), hand))
    held = defaultdict(list)
    for t, frame in frames.items():
        active = predictions[t]
        pairs = _pair_frame(values_of(frame, "x", "y"), active, 2 * tol) if active else {}
        if len(pairs) != len(active):
            return None
        for row, (owner, x, y) in pairs.items():
            d = frame[row]
            # Held samples at launch can skew the vertical fit. On descent
            # require the full fit tolerance so a nearby spare cannot supply
            # the final point of an otherwise well-supported flight.
            if abs(d.x - x) > tol or (t >= apexes[owner] and hypot(d.x - x, d.y - y) > tol):
                return None
            tracks[owner][t] = d
        remaining = [d for i, d in enumerate(frame) if i not in pairs]
        if remaining:
            if len(remaining) > len(holds[t]):
                return None
            waiting = _pair_frame(values_of(remaining, "x", "y"), holds[t], tol)
            if len(waiting) != len(remaining):
                return None
            if check_rethrows:
                for row, (owner, _, _) in waiting.items():
                    held[owner].append(remaining[row])
    if check_rethrows:
        # A spare can take over during a hold whose boxes lack sizes.
        # Compare the neighboring descent and launch across that gap.
        for i, a in enumerate(arcs):
            contact = sorted(tracks[a.id].values(), key=lambda d: d.t)[-3:]
            contact.extend(sorted(held[a.id], key=lambda d: d.t))
            if i + 3 < len(arcs):
                launch = tracks[arcs[i + 3].id]
                contact.extend(sorted(launch.values(), key=lambda d: d.t)[:3])
            # One oversized detection on approach can otherwise supply
            # the only overlap between two different balls.
            if _size_step(contact) or any(
                _size_step(contact[:j] + contact[j + 1:])
                for j, d in enumerate(contact) if d.w > 0 or d.h > 0
            ):
                return None
    return tracks


def _size_step(points: list[Detection]) -> bool:
    """Look for a change of prop anywhere from launch through the hold."""
    # Two distinct regimes can be hidden by pooling the whole track.
    # A switch could precede the apex or follow a brief touch. At every
    # possible split require overlapping ranges, including the last
    # sample. A rotating prop can trade width for height, so check area too.
    for sizes in ([d.w for d in points if d.w > 0], [d.h for d in points if d.h > 0],
                  [d.w * d.h for d in points if d.w > 0 and d.h > 0]):
        for i in range(1, len(sizes)):
            before, after = sizes[:i], sizes[i:]
            if min(after) > max(before) or max(after) < min(before):
                return True
    return False


def _observed_hold(
    a: Arc, track: dict[float, Detection], frames: dict[float, list[Detection]],
    times: list[float], hand: float, cfg: AnalyzeConfig, owners: dict[int, Arc],
    *, interrupted: bool,
) -> tuple[int, int] | None:
    """See a distinct descent arrive at a previously empty hand and stay there."""
    _, landing = hand_line_crossings(a, hand)
    x = a.x_at(landing)
    i = bisect_right(times, landing)
    # The first held sample can precede the analytic crossing if the ball
    # stopped slightly above the estimated hand line.
    for first in (i - 1, i):
        contact = times[first:first + 2]
        if first < 3 or len(contact) < 2 or any(len(frames[t]) != 3 for t in contact):
            continue
        approach = times[first - 3:first]
        if approach[0] <= a.apex_t() or any(t not in track for t in approach):
            continue
        if any(d is not track[t] and hypot(d.x - x, d.y - hand) <= cfg.link_max_dist
               for t in approach for d in frames[t]):
            continue
        held = [[d for d in frames[t] if hypot(d.x - x, d.y - hand) <= cfg.resid_tol]
                for t in contact]
        if any(len(near) != 1 for near in held):
            continue
        arrival, held_still = (near[0] for near in held)
        # A held ball may already be the first sample of its next launch.
        arrival_owner, hold_owner = owners.get(id(arrival)), owners.get(id(held_still))
        if arrival_owner is not None and arrival_owner is not a:
            continue
        if (hold_owner is not None and hold_owner is not a
                and (held_still.t != hold_owner.t_start or hold_owner.bx * a.bx >= 0)):
            continue
        descent = [track[t] for t in approach]
        if interrupted:
            flight = [track[t] for t in sorted(track) if t < arrival.t]
            if _size_step([*flight, arrival, held_still]):
                continue
        if (hypot(arrival.x - held_still.x, arrival.y - held_still.y) <= cfg.resid_tol / 2
                and all(b.y - prev.y > cfg.resid_tol / 2 for prev, b in pairwise([*descent, arrival]))
                and consistent_box_size([*descent, arrival, held_still], cfg.resid_tol)):
            return id(arrival), id(held_still)
    return None


def _restore_held_arrivals(
    original: SessionResult, proposals: list[Arc], hand: float,
    frames: dict[float, list[Detection]], times: list[float], cfg: AnalyzeConfig,
    *, terminal: Arc | None = None, descent: Arc | None = None,
) -> LocalFlightGroup | None:
    """Extend cut-off flights without moving any previously counted catch."""
    prior = landing_catches(original)
    # Keep the line that produced the existing reports. A recording cut
    # short can also have no reports at all and an unusable original line.
    if prior:
        if abs(hand - original.hand_line_y) > cfg.resid_tol:
            return None
    elif terminal is None:
        return None
    event_hand = original.hand_line_y if prior else hand
    caught = {c.arc_id for c in prior}
    matches: dict[int, Arc] = {}
    for a in original.arcs:
        possible = [
            b.id for b in proposals
            if a.bx * b.bx > 0
            and _same_flight(a, b, cfg.arc_dedup_overlap_frac, cfg.arc_dedup_traj_tol, 5)
        ]
        if len(possible) != 1 or possible[0] in matches:
            return None
        matches[possible[0]] = a

    inferred = descent is not None and original.runs[0].end_reason == "stop"
    tracks = _observed_flights(proposals, frames, times, hand, cfg.resid_tol, check_rethrows=inferred)
    if tracks is None:
        return None
    if descent is not None and terminal is not None:
        # The last launch must start at the previous hold of that ball,
        # three beats back. Both balls must still be aloft at the cut.
        falling = [tracks[descent.id][t] for t in sorted(tracks[descent.id])]
        rising = [tracks[terminal.id][t] for t in sorted(tracks[terminal.id])]
        previous = proposals[-4]
        _, landing = hand_line_crossings(previous, hand)
        if (len(falling) < 2 or not rising or falling[-1].y - falling[-2].y <= cfg.resid_tol / 2
                or max(falling[-1].y, rising[-1].y) >= hand - cfg.resid_tol
                or _size_step(falling) or _size_step(rising)):
            return None
        # The original fit starts at the hand. A newly fitted rethrow
        # already passed the hold check just before its first point.
        if (not inferred
                and hypot(rising[0].x - previous.x_at(landing), rising[0].y - hand) > cfg.resid_tol):
            return None
    owners = {id(d): a for a in proposals for d in tracks[a.id].values()}
    used_holds: set[int] = set()
    next_id = max(a.id for a in original.arcs) + 1
    flights = []
    pending = None
    # Normally the last report bounds the retry. Two distinct flights
    # still in the air can instead witness a later boundary.
    boundary = prior[-1].t if prior else None
    if descent is not None:
        boundary = times[-1]
    for trial in proposals:
        old = matches.get(trial.id)
        trial_id = old.id if old is not None else next_id
        if trial is descent:
            # Its path accounted for the third ball but its catch lies
            # outside the recording. Never discard an existing fit.
            if old is not None:
                return None
            continue
        if trial is terminal:
            if trial_id in caught:
                return None
            pending = trial.model_copy(update={"id": trial_id})
            continue
        if old is not None and old.id in caught:
            flights.append(old)
            continue
        crossing = hand_line_crossings(trial, event_hand)
        if crossing is None or (boundary is not None and crossing[1] >= boundary):
            return None
        hold = _observed_hold(
            trial, tracks[trial.id], frames, times, hand, cfg, owners,
            interrupted=terminal is not None,
        )
        # The penultimate ball may have reached the hand only in the
        # final frame. One held sample cannot confirm another reception.
        if (hold is None and terminal is not None and trial is proposals[-2]
                and bisect_right(times, hand_line_crossings(trial, hand)[1]) == len(times) - 1):
            continue
        if hold is None or used_holds.intersection(hold):
            return None
        if prior and old is not None and old.t_end >= trial.t_end:
            return None
        used_holds.update(hold)
        flights.append(trial.model_copy(update={"id": trial_id}))
        if old is None:
            next_id += 1
    if len(flights) <= len(prior):
        return None
    return LocalFlightGroup(tuple(flights), event_hand, pending=pending)


def _sparse_tracks(
    dets: list[Detection], cfg: AnalyzeConfig,
) -> dict[int, list[Detection]] | None:
    """Revisit crossings only when one missed sample would break the link."""
    times = sorted({d.t for d in dets})
    if any(not cfg.link_max_dt / 2 < b - a <= cfg.link_max_dt for a, b in pairwise(times)):
        return None
    try:
        points = associate_detections(
            dets, max_gap_s=cfg.link_max_dt, max_distance=2 * cfg.link_max_dist,
        )
    except ValueError:
        return None  # no consistent frame clock
    tracks: dict[int, list[Detection]] = defaultdict(list)
    for point in points:
        tracks[point.track_id].append(point.detection)

    # Two centers predict a straight line. That can swap the next box
    # with a crossing ball. Reassign once with both sides of the turn.
    # Every track must still own exactly one box in each of its frames.
    frames: dict[float, list[tuple[Arc, Detection]]] = defaultdict(list)
    for i, track in tracks.items():
        if len(track) < max(6, cfg.min_points):
            return None
        seed = fit_arc(points_array(track), i)
        for d in track:
            frames[d.t].append((seed, d))
    revised: dict[int, list[Detection]] = defaultdict(list)
    for t in times:
        arcs, boxes = zip(*frames[t], strict=True)
        owners = assign_detections(list(boxes), list(arcs), resid_tol=cfg.resid_tol)
        if set(owners) != {a.id for a in arcs}:
            return None
        for i, d in zip(owners, boxes, strict=True):
            revised[i].append(d)
    return revised


def _spliced(a: Arc, tracks: dict[int, list[Detection]], cfg: AnalyzeConfig) -> bool:
    """Several balls contributed near this fit, none with enough points to explain it."""
    sources = 0
    for track in tracks.values():
        if track[-1].t < a.t_start or track[0].t > a.t_end:
            continue
        near = sum(a.t_start <= d.t <= a.t_end and abs(d.x - a.x_at(d.t)) <= cfg.resid_tol
                   and abs(d.y - a.y_at(d.t)) <= cfg.resid_tol for d in track)
        if near >= cfg.min_points:
            return False
        if near:
            sources += 1
    return sources > 1


def recover_sparse_cascade(
    result: SessionResult, dets: list[Detection], cfg: AnalyzeConfig,
) -> LocalFlightGroup | None:
    """Check every visible flight before crediting rethrows in a sparse cascade."""
    tracks = _sparse_tracks(dets, cfg)
    if not tracks:
        return None
    flights = []
    vertical_error = 0.
    shape = picture_shape(dets)
    for i, track in tracks.items():
        rows = points_array(track)
        a = fit_arc(rows, i)
        if (a.duration() < cfg.min_duration or not cfg.g_range[0] <= 2 * a.ay <= cfg.g_range[1]
                or crosses_too_fast(a, shape) or not rows[2, 0] < a.apex_t() < rows[-3, 0]
                or np.max(np.hypot(x_residuals(a, rows), y_residuals(a, rows))) > cfg.resid_tol
                or _different_sizes(track[:3], track[-3:])):
            return None
        vertical_error = max(vertical_error, float(np.max(y_residuals(a, rows))))
        flights.append(a)
    # A change in throw height can put a raised hand above the line
    # inferred from its neighbors. A miss then looks like a rethrow
    # even inside the usual reach. Require level tops within the
    # observed vertical fit error before sharing a hand line.
    if np.ptp([a.apex_y() for a in flights]) > vertical_error + 1e-9:
        return None
    if any(a.t_start >= b.t_start or a.bx * b.bx >= 0 for a, b in pairwise(flights)):
        return None
    group = _verify(flights, cfg.resid_tol, allow_terminal_launch=True)
    if group is None or len(group.arcs) != len(flights):
        return None
    # The next two throws must already be in flight before this ball
    # comes down. Its own rethrow must start afterwards.
    # A ball can pass a raised hand without reaching the usual depth.
    # Neither side's farthest box can establish hand reach by itself.
    edges = sorted(d.x for track in tracks.values() for d in (track[0], track[-1]))
    for i, a in enumerate(flights[:-3]):
        x = a.x_at(a.t_end)
        error = max(abs(d.x - a.x_at(d.t)) for d in tracks[a.id]) + 1e-9
        if not edges[1] - error <= x <= edges[-2] + error:
            return None
        rethrow = flights[i + 3]
        if not flights[i + 2].t_start <= a.t_end < rethrow.t_start:
            return None
        # Equal box areas can hide a different prop. Check width
        # and height separately on either side of the reception.
        incoming, outgoing = tracks[a.id][-3:], tracks[rethrow.id][:3]
        if not _same_size(*(values_of(leg, "t", "x", "y", "w", "h") for leg in (incoming, outgoing))):
            return None

    old, hand = result.arcs, result.hand_line_y
    # Replace only if every old fit mixed balls, with incompatible
    # gravity, and all the tracks continue well past the old hand line.
    replace = (all(min(a.y_at(a.t_start), a.y_at(a.t_end)) > hand + FLOOR_MARGIN for a in flights)
               and max(a.ay for a in old) < .5 * min(a.ay for a in flights)
               and all(_spliced(a, tracks, cfg) for a in old))
    if replace:
        # Sparse endpoints usually stop early. Require a depth
        # independently reached twice on each leg.
        hand = min(sorted(a.y_at(a.t_start) for a in flights)[-2],
                   sorted(a.y_at(a.t_end) for a in flights)[-2])
    prefix = _rethrown_prefix(LocalFlightGroup(group.arcs, hand), tracks, cfg.resid_tol, sparse=True)
    if prefix is None or prefix.arcs != group.arcs[:len(prefix.arcs)]:
        return None
    if replace:
        # Keep the verified prefix when a later exchange has insufficient
        # evidence. The final three launches still need later rethrows.
        if result.runs[0].catches < len(prefix.arcs) <= len(group.arcs) - 3:
            return prefix
        return None

    # Keep all old fits and their hand line, including a terminal catch
    # without a rethrow. Each fit must occupy a different track.
    if len(old) != result.runs[0].catches:
        return None
    used = set()
    for a in old:
        matches = [b.id for b in flights if a.bx * b.bx > 0
                   and _same_flight(a, b, cfg.arc_dedup_overlap_frac, cfg.resid_tol, 5)]
        if len(matches) != 1 or matches[0] in used:
            return None
        used.add(matches[0])
    first = max(a.id for a in old) + 1
    extra = [a.model_copy(update={"id": first + i}) for i, a in enumerate(prefix.arcs)
             if a.id not in used]
    return LocalFlightGroup(tuple(old + extra), hand) if extra else None


def recover_local_flights(
    dets: list[Detection], *, resid_tol: float = .02, min_points: int = 6,
    min_duration: float = .15, link_max_dt: float = .18,
    link_max_dist: float = .08, static_cell: float = .03,
    static_max_span_s: float = 1.5, g_range: tuple[float, float] = (.1, 16.),
    alternating_subgroups: bool = False,
) -> list[LocalFlightGroup]:
    """Return observed local cohorts; caller owns duplicate/event reconciliation.

    Input is the entire image-derived detection stream. Groups are separated by
    gaps longer than the linker's observation-gap budget. An interrupted flight
    or a single direction never establishes a recovery cohort.
    """
    proposed = propose_apex_flights(
        dets, resid_tol=resid_tol, link_max_dt=link_max_dt,
        link_max_dist=link_max_dist, static_cell=static_cell,
        static_max_span_s=static_max_span_s,
    )
    shape = picture_shape(dets)
    plausible = [
        a for a in sorted(proposed, key=lambda a: a.t_start)
        if a.n_points >= min_points and a.duration() >= min_duration
        and g_range[0] <= 2 * a.ay <= g_range[1]
        and not crosses_too_fast(a, shape) and a.rmse <= resid_tol
        and min(a.y_at(a.t_start), a.y_at(a.t_end)) - a.apex_y() >= 2 * resid_tol
    ]
    found = []
    for stretch in _split_at_gaps(plausible, link_max_dt):
        fitted = fit_gravity_range(
            g_range, [a.ay for a in stretch], [a.duration() for a in stretch],
        )[1]
        # `_verify` rejects a whole group for one flight with the wrong gravity,
        # so a higher limit counts only where it finds more flights.
        trials = [
            _verified_groups([a for a in stretch if 2 * a.ay <= top],
                             resid_tol, link_max_dt, alternating_subgroups)
            for top in (_USUAL_G_MAX, fitted)
        ]
        found.extend(max(trials, key=lambda groups: sum(len(g.arcs) for g in groups)))
    return found


def _split_at_gaps(flights: list[Arc], max_dt: float) -> list[list[Arc]]:
    """Cut flights, in order of start, wherever none is seen for ``max_dt``."""
    groups: list[list[Arc]] = []
    end = -float("inf")
    for a in flights:
        if a.t_start > end + max_dt:
            groups.append([])
        groups[-1].append(a)
        end = max(end, a.t_end)
    return groups


def _verified_groups(
    flights: list[Arc], resid_tol: float, link_max_dt: float, alternating_subgroups: bool,
) -> list[LocalFlightGroup]:
    """Group ``flights``, in order of start, and keep the groups that pass `_verify`."""
    candidates: list[Arc] = []
    for a in flights:
        apex = a.apex_t()
        # Reject repeated proposals for one apex/trajectory before they can
        # supply a false quorum. Distinct crossing flights disagree in x(t).
        if any(b.t_start <= apex <= b.t_end
               and abs(b.x_at(apex) - a.x_at(apex)) < 2 * resid_tol
               and abs(b.y_at(apex) - a.apex_y()) < 2 * resid_tol for b in candidates):
            continue
        candidates.append(a)
    verified_groups = []
    for group in _split_at_gaps(candidates, link_max_dt):
        verified = _verify(group, resid_tol)
        if verified is not None:
            verified_groups.append(verified)
        elif alternating_subgroups:
            # User-enrolled recovery only: preserve each maximal contiguous
            # observed sequence, splitting at consecutive same-direction launches.
            # Every subgroup must establish its own complete physical quorum.
            sequence = []
            for arc in group:
                if sequence and (sequence[-1].bx > 0) == (arc.bx > 0):
                    if (verified := _verify(sequence, resid_tol)) is not None:
                        verified_groups.append(verified)
                    sequence = []
                sequence.append(arc)
            if (verified := _verify(sequence, resid_tol)) is not None:
                verified_groups.append(verified)
    return verified_groups
