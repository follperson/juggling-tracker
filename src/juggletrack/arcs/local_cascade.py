"""Find self-supported local crossing-flight cohorts before global event gates.

The returned groups are proposals for the caller to reconcile with its existing
arcs. No missing flight is synthesized. Each accepted flight has an observed
apex and observed upward and downward displacement.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from juggletrack.arcs.extract import (
    _USUAL_G_MAX, crosses_too_fast, fit_gravity_range, picture_shape,
)
from juggletrack.arcs.recover import propose_apex_flights
from juggletrack.events import CATCH_EXTRAPOLATION_MARGIN, FLOOR_MARGIN
from juggletrack.events.catches import derive_events, hand_line_crossings
from juggletrack.events.handline import estimate_hand_line
from juggletrack.types import Arc, Detection


@dataclass(frozen=True)
class LocalFlightGroup:
    arcs: tuple[Arc, ...]
    hand_line: float


def _verify(group: list[Arc], tol: float) -> LocalFlightGroup | None:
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
    # A projection beyond the last observed flight in a group has no following
    # exchange to corroborate it. Count a terminal reception only if the
    # descending ball actually reached the estimated hand height, within the
    # same localization tolerance as the fit.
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
