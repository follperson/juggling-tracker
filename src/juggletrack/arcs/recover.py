"""Recover witnessed flights from stable runs and cascades obscured by hand lifts."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable
from itertools import groupby, pairwise
from math import hypot
from typing import TYPE_CHECKING

import numpy as np

from juggletrack.arcs.extract import (
    _GRAVITY_BAND, _Moments, _exact_margin, _flights_distorted_by_two_apex_merge, _link_fragments, _same_flight,
    _shared_gravity, assign_detections, crosses_too_fast, dedup_parallel_arcs, filter_static_detections, picture_shape,
)
from juggletrack.arcs.fit import fit_arc, points_array
from juggletrack.events import CATCH_EXTRAPOLATION_MARGIN, catch_witness_margin
from juggletrack.events.catches import derive_events, hand_line_crossings, landing_catches
from juggletrack.types import Arc, Detection, Run, SessionResult

if TYPE_CHECKING:
    from juggletrack.analyze import AnalyzeConfig


def _apexes(ys: np.ndarray, swing: float) -> list[int]:
    top = low = 0
    climbing = None
    found = []
    for i, y in enumerate(ys):
        if y < ys[top]:
            top = i
        if y > ys[low]:
            low = i
        if climbing is not False and y - ys[top] >= swing:
            if climbing:
                found.append(top)
            climbing, low = False, i
        elif climbing is not True and ys[low] - y >= swing:
            climbing, top = True, i
    return found


def _grow(rows: np.ndarray, apex: int, tol: float, *, exact: bool = False) -> Arc | None:
    lo = hi = apex
    ceiling = rows[apex, 2] + 2 * tol
    while lo > 0 and rows[lo - 1, 2] <= ceiling:
        lo -= 1
    while hi + 1 < len(rows) and rows[hi + 1, 2] <= ceiling:
        hi += 1
    if hi - lo < 3:
        return None
    margin = _exact_margin(rows)
    moments = _Moments.of(rows[lo:hi + 1])
    try:
        fit = moments.solve()
        grew = True
        while grew:
            grew = False
            for nxt in (hi + 1, lo - 1):
                if not 0 <= nxt < len(rows):
                    continue
                t, x, y, _ = rows[nxt]
                if fit is not None and not exact:
                    ay, by, cy, bx, cx = fit
                    dt = t - moments.t0
                    ry = abs((ay * dt + by) * dt + cy - y)
                    rx = abs(bx * dt + cx - x)
                else:
                    ry = rx = float("nan")
                # Borderline or ill-conditioned fast decisions defer to the
                # existing exact weighted fit, including extreme-clock inputs.
                if exact or fit is None or abs(ry - tol) <= margin or abs(rx - 2 * tol) <= margin:
                    fitted = fit_arc(rows[lo:hi + 1])
                    ry, rx = abs(fitted.y_at(t) - y), abs(fitted.x_at(t) - x)
                if ry > tol or rx > 2 * tol:
                    continue
                lo, hi = min(lo, nxt), max(hi, nxt)
                moments.add(*rows[nxt])
                fit = moments.solve()
                grew = True
        # Stored geometry always comes from fit_arc on the accepted samples.
        arc = fit_arc(rows[lo:hi + 1])
    except ValueError:
        return None
    if arc.ay <= 0:
        return None
    reach = min(arc.apex_t() - arc.t_start, arc.t_end - arc.apex_t())
    if reach <= 0 or arc.ay * reach**2 < 2 * tol:
        return None
    if any(abs(arc.x_at(t) - x) > 2 * tol for t, x, _, _ in rows[lo:hi + 1]):
        return None
    return arc


def propose_apex_flights(
    dets: list[Detection], *, resid_tol: float, link_max_dt: float,
    link_max_dist: float, static_cell: float, static_max_span_s: float,
) -> list[Arc]:
    """Grow observed rising/falling turns, independently of baseline seed splitting."""
    kept = filter_static_detections(dets, cell=static_cell, max_span_s=static_max_span_s)
    arr = points_array(kept)
    if len(arr) < 4:
        return []
    arr = arr[np.lexsort((arr[:, 3], arr[:, 2], arr[:, 1], arr[:, 0]))]
    proposals = []
    for fragment in _link_fragments(arr, link_max_dt, link_max_dist):
        rows = arr[fragment]
        for apex in _apexes(rows[:, 2], 2 * resid_tol):
            arc = _grow(rows, apex, resid_tol)
            if arc is not None:
                proposals.append(arc)
    return proposals


def stable_cohort(
    arcs: list[Arc], hand_line: float, resid_tol: float, *, earlier: tuple[Arc, ...] = (),
) -> tuple[float, float, float, float] | None:
    _, catches = derive_events(arcs, hand_line)
    catch_ids = {c.arc_id for c in catches}
    cohort = [a for a in arcs if a.id in catch_ids and a.t_start < a.apex_t() < a.t_end]
    if len(cohort) < 12:
        # Only fill a short sample. Never dilute a failed stability check.
        # Prior fits have window-local IDs, so check each one separately.
        cohort.extend(
            a for a in earlier if a.t_start < a.apex_t() < a.t_end and derive_events([a], hand_line)[1]
        )
        if len(cohort) < 12:
            return None
    gravity = float(np.median([a.ay for a in cohort]))
    apex_y = float(np.median([a.apex_y() for a in cohort]))
    height = hand_line - apex_y
    if gravity <= 0 or height <= 4 * resid_tol:
        return None
    g_mad = float(np.median([abs(a.ay - gravity) for a in cohort]))
    apex_mad = float(np.median([abs(a.apex_y() - apex_y) for a in cohort]))
    if g_mad > .1 * gravity or apex_mad > .08 * height:
        return None
    typical_duration = 2 * np.sqrt(height / gravity)
    return gravity, apex_y, apex_mad, typical_duration


def accept_stable_flights(
    arcs: list[Arc], proposals: list[Arc], hand_line: float, *,
    resid_tol: float, min_points: int, min_duration: float,
    cohort: tuple[float, float, float, float] | None, shape: float,
) -> list[Arc]:
    """Append only complete, independent flights supported by a stable existing cohort."""
    if cohort is None:
        return arcs
    gravity, apex_y, apex_mad, typical_duration = cohort
    accepted = list(arcs)
    next_id = max((a.id for a in arcs), default=-1) + 1
    for trial in sorted(proposals, key=lambda a: (-a.n_points, a.t_start, a.apex_y())):
        if (trial.n_points < min_points or trial.t_end - trial.t_start < min_duration
                or abs(trial.ay - gravity) > .3 * gravity
                or abs(trial.apex_y() - apex_y) > max(3 * apex_mad, resid_tol)
                or crosses_too_fast(trial, shape) or trial.rmse > resid_tol):
            continue
        crossings = hand_line_crossings(trial, hand_line)
        if crossings is None:
            continue
        launch, landing = crossings
        # Both ends need observed support within 150 ms, the smallest
        # extrapolation the counter allows; this stage never widens it.
        if (launch < trial.t_start - CATCH_EXTRAPOLATION_MARGIN
                or landing > trial.t_end + CATCH_EXTRAPOLATION_MARGIN):
            continue
        if abs((landing - launch) - typical_duration) > .2 * typical_duration:
            continue
        if trial.y_at(trial.t_end) > hand_line + 2 * resid_tol:
            continue
        # An existing trajectory at this apex is evidence we preserve, even
        # if a different fit might improve its reported catch timestamp.
        if any(a.t_start <= trial.apex_t() <= a.t_end
               and np.hypot(a.x_at(trial.apex_t()) - trial.x_at(trial.apex_t()),
                            a.y_at(trial.apex_t()) - trial.apex_y()) <= 2 * resid_tol
               for a in accepted):
            continue
        _, current_catches = derive_events(accepted, hand_line)
        if any(abs(c.t - landing) < .2 * typical_duration
               and abs(c.x - trial.x_at(landing)) < 2 * resid_tol for c in current_catches):
            continue
        trial = trial.model_copy(update={"id": next_id})
        if not derive_events([trial], hand_line)[1]:
            continue
        accepted.append(trial)
        next_id += 1
    return accepted


def _hand_witnesses(
    trial: Arc, hand: float, landing: float, period: float, dets: list[Detection],
    owners: list[int], by_id: dict[int, Arc], cfg: AnalyzeConfig,
    *, restart: Run | None = None, observations: list[Detection] | None = None,
) -> set[int]:
    """Return IDs showing a hold (-1) or a rethrow after this landing."""
    x = trial.x_at(landing)
    falling = set()
    # Check contradictory evidence before trusting a launch. For restarts
    # keep stationary props and allow a fall to reappear past the next beat.
    for d in dets if observations is None else observations:
        if restart is not None and landing - CATCH_EXTRAPOLATION_MARGIN <= d.t <= landing:
            if (hypot(d.x - x, d.y - hand) <= cfg.link_max_dist
                    and max(abs(d.x - trial.x_at(d.t)), abs(d.y - trial.y_at(d.t))) > 2 * cfg.resid_tol):
                return set()
        if d.t <= landing or (restart is None and d.t >= landing + period):
            continue
        if (d.y > hand + 2 * cfg.resid_tol
                and abs(d.y - trial.y_at(d.t)) < cfg.resid_tol
                and abs(d.x - trial.x_at(d.t)) < cfg.resid_tol):
            falling.add(d.t)
    if any(b - a <= cfg.link_max_dt for a, b in pairwise(sorted(falling))):
        return set()

    near: dict[int, list[Detection]] = defaultdict(list)
    for d, owner in zip(dets, owners):
        if not landing < d.t < landing + period:
            continue
        if d.t <= trial.t_end or hypot(d.x - x, d.y - hand) > cfg.link_max_dist:
            continue
        if restart is not None and (owner not in restart.arc_ids or d.t >= restart.end_t):
            continue
        if owner != -1:
            other = by_id[owner]
            if other.t_start < landing or d.t >= other.apex_t():
                continue
            if restart is not None:
                roots = hand_line_crossings(other, hand)
                if (not roots or not landing < roots[0] <= d.t
                        or abs(other.x_at(roots[0]) - x) > cfg.resid_tol):
                    continue
        if trial.y_at(d.t) - d.y > 2 * cfg.resid_tol:
            near[owner].append(d)
    return {
        owner for owner, points in near.items() if any(
            0 < b.t - a.t <= cfg.link_max_dt and hypot(a.x - b.x, a.y - b.y) <= cfg.link_max_dist
            and (restart is None or b.y < a.y) for a in points for b in points
        )
    }


def recover_relinked_flights(
    arcs: list[Arc], proposals: list[Arc], dets: list[Detection], hand: float,
    run: Run, cfg: AnalyzeConfig, cohort: tuple[float, float, float, float],
    *, require_rethrow: bool = False,
) -> list[Arc]:
    """Keep relinked flights supported by unused points and a break in the fall."""
    accepted, _ = _relink(arcs, proposals, dets, hand, run, cfg, cohort, require_rethrow=require_rethrow)
    return accepted


def _relink(
    arcs: list[Arc], proposals: list[Arc], dets: list[Detection], hand: float,
    run: Run, cfg: AnalyzeConfig, cohort: tuple[float, float, float, float],
    *, require_rethrow: bool, extend_after: float | None = None,
) -> tuple[list[Arc], set[int]]:
    """Return the revised flights and the launches that witnessed their landings."""
    if not run.period_s or not proposals:
        return arcs, set()
    observed = [d for d in dets if d.confidence > 0]
    dets = filter_static_detections(observed, cell=cfg.static_cell, max_span_s=cfg.static_max_span_s)
    shape = picture_shape(dets)
    if require_rethrow:
        _, existing = derive_events([a for a in arcs if a.id in run.arc_ids], hand)
        # Assign only this attempt's points, still checking all competing arcs.
        dets = [d for d in dets if run.start_t <= d.t <= run.end_t]
    used_rethrows: set[int] = set()
    owners = assign_detections(dets, arcs, resid_tol=cfg.resid_tol)
    by_id = {a.id: a for a in arcs}
    free = {i: d for i, d in enumerate(dets) if owners[i] == -1}
    accepted = arcs
    # Check each proposal before it can suppress another candidate for that flight.
    for trial in sorted(proposals, key=lambda a: (-a.n_points, a.t_start, a.apex_y())):
        augmented = accept_stable_flights(
            accepted, [trial], hand, resid_tol=cfg.resid_tol, min_points=cfg.min_points,
            min_duration=cfg.min_duration, cohort=cohort, shape=shape,
        )
        if len(augmented) == len(accepted):
            continue
        # Veto duplicates in one direction only. Standard deduplication can
        # otherwise prefer a longer new fit over an already counted one.
        if any(_same_flight(trial, a, cfg.arc_dedup_overlap_frac, cfg.arc_dedup_traj_tol, 5)
               for a in accepted):
            continue
        roots = hand_line_crossings(trial, hand)
        if roots is None or roots[0] < run.start_t or roots[1] > run.end_t:
            continue
        support = [i for i, d in free.items() if trial.t_start <= d.t <= trial.t_end
                   and max(abs(d.x - trial.x_at(d.t)), abs(d.y - trial.y_at(d.t))) < 2 * cfg.resid_tol]
        times = sorted({free[i].t for i in support})
        if (len(times) < max(2, cfg.min_points) or not times[0] < trial.apex_t() < times[-1]
                or times[0] - roots[0] > CATCH_EXTRAPOLATION_MARGIN
                or roots[1] - times[-1] > CATCH_EXTRAPOLATION_MARGIN
                or any(b - a > cfg.link_max_dt for a, b in pairwise(times))):
            continue

        if extend_after is not None:
            # The longer fit must add observations on the way down, not just
            # extrapolate a different landing from the same noisy apex.
            start = max(extend_after, trial.apex_t())
            tail = {
                d.t for i in support if (d := free[i]).t > start
                and max(abs(d.x - trial.x_at(d.t)), abs(d.y - trial.y_at(d.t))) <= cfg.resid_tol
            }
            if len(tail) < 2:
                continue
        witnesses = _hand_witnesses(
            trial, hand, roots[1], run.period_s, dets, owners, by_id, cfg,
            restart=run if require_rethrow else None, observations=observed if require_rethrow else None,
        )
        if not witnesses:
            continue
        if require_rethrow:
            # Don't choose between competing landings on the strength of
            # one launch. Leave this attempt alone if attribution is unclear.
            if len(witnesses) != 1 or witnesses & used_rethrows:
                return arcs, set()
            witness = by_id[next(iter(witnesses))]
            launch, _ = hand_line_crossings(witness, hand)
            if any(0 < launch - c.t < run.period_s
                   and abs(c.x - witness.x_at(launch)) <= cfg.resid_tol for c in existing):
                continue
            used_rethrows.update(witnesses)
        accepted = augmented
        for i in support:
            del free[i]
    return accepted, used_rethrows


def complete_descents(
    result: SessionResult, dets: list[Detection], run: Run, cfg: AnalyzeConfig,
    relink: Callable[[], list[Arc]],
) -> dict[int, Arc]:
    """Finish uncounted flights inside a steady run, preserving their original IDs."""
    hand = result.hand_line_y
    if run.catches < 2 or run.catches == len(run.arc_ids):
        return {}
    ids = set(run.arc_ids)
    own = [a for a in result.arcs if a.id in ids]
    _, counted = derive_events(own, hand)
    if len(counted) != run.catches:
        return {}
    reported = {c.arc_id for c in counted}
    cohort = stable_cohort(own, hand, cfg.resid_tol)
    if cohort is None:
        return {}
    first, last = counted[0].t, counted[-1].t
    tolerance = min(cfg.arc_dedup_traj_tol, 2 * cfg.resid_tol)

    def witness(arcs: list[Arc], old: Arc, longer: Arc) -> int | None:
        remaining = [a for a in arcs if a.id != old.id]
        _, launches = _relink(
            remaining, [longer], dets, hand, run, cfg, cohort,
            require_rethrow=True, extend_after=old.t_end,
        )
        return next(iter(launches), None)

    candidates = []
    for old in own:
        if old.id in reported:
            continue
        roots = hand_line_crossings(old, hand)
        if (not roots or not old.t_start < old.apex_t() < old.t_end
                or roots[1] <= old.t_end + catch_witness_margin(roots[1] - roots[0])
                or not first < roots[1] < last):
            continue
        matches = [
            a for a in relink() if a.t_end > old.t_end
            and _same_flight(a, old, cfg.arc_dedup_overlap_frac, tolerance, 5)
            and (crossing := hand_line_crossings(a, hand)) and first < crossing[1] < last
        ]
        if len(matches) == 1:
            launch = witness(result.arcs, old, matches[0])
            if launch is not None:
                candidates.append((old, matches[0].model_copy(update={"id": old.id}), launch))

    # Don't let two landings claim one rethrow, or let two repairs prove each other.
    uses = Counter(launch for _, _, launch in candidates)
    changing = {old.id for old, _, _ in candidates}
    changes = {old.id: new for old, new, launch in candidates
               if uses[launch] == 1 and launch not in changing}
    if len(changes) > 1:
        # Recheck ownership of the observations with all replacements in place.
        combined = [changes.get(a.id, a) for a in result.arcs]
        for old, new, launch in candidates:
            if old.id in changes and witness(combined, old, new) != launch:
                return {}
    return changes


def _one_descent(
    whole: Arc, tail: Arc, joint: Arc, gap: float, hand: float,
    dets: list[Detection], owners: list[int], by_id: dict[int, Arc], cfg: AnalyzeConfig,
) -> bool:
    """Do the two fits alternate on one observed path all the way to the hand?"""
    tol = cfg.resid_tol
    path = [(d, owner) for d, owner in zip(dets, owners) if owner in (whole.id, tail.id)]
    if len(path) != whole.n_points + tail.n_points:
        return False
    if any(max(abs(d.x - joint.x_at(d.t)), abs(d.y - joint.y_at(d.t))) > tol for d, _ in path):
        return False
    # The falling fragment must trade places with the original fit
    # more than once in one uninterrupted sequence of observations.
    fall = [(d, i) for d, i in path if d.t >= tail.t_start]
    if (len(fall) < 2 or fall[0][0].t != tail.t_start
            or any(b.frame_idx != a.frame_idx + 1 or not 0 < b.t - a.t <= cfg.link_max_dt
                   for (a, _), (b, _) in pairwise(fall))
            or sum(a == tail.id and b == whole.id for (_, a), (_, b) in pairwise(fall)) < 2):
        return False
    # One other ball can cross on its way up. Repeated pairs of
    # centers, or even one unexplained box, could be two landings.
    others = [(d.t, by_id.get(i)) for d, i in zip(dets, owners)
              if tail.t_start <= d.t <= tail.t_end and i not in (whole.id, tail.id)
              and max(abs(d.x - joint.x_at(d.t)), abs(d.y - joint.y_at(d.t))) <= tol]
    if len(others) > 1 or any(a is None or not t < a.apex_t() < a.t_end for t, a in others):
        return False
    # Both crossings are within a frame of the same ball at hand height.
    end = fall[-1][0]
    return end.t == tail.t_end and abs(hand - end.y) <= tol and gap <= end.t - fall[-2][0].t


def split_descents(
    result: SessionResult, dets: list[Detection], cfg: AnalyzeConfig, relink: Callable[[], list[Arc]],
) -> set[int]:
    """Find falling fragments counted a second time on the same descent."""
    redundant = set()
    runs = {i: run for run in result.runs for i in run.arc_ids}
    hand = result.hand_line_y
    by_id = {a.id: a for a in result.arcs}
    tol = cfg.resid_tol
    owners = None
    for first, second in pairwise(landing_catches(result)):
        whole, tail = by_id[first.arc_id], by_id[second.arc_id]
        # The last observation lies between the two predicted landings.
        # Only the earlier fit saw the ball pass its peak.
        if not (whole.t_start < whole.apex_t() < tail.t_start < whole.t_end
                < first.t < tail.t_end < second.t
                and tail.apex_t() < tail.t_start and abs(first.x - second.x) <= tol):
            continue
        run = runs[first.arc_id]
        if run is not runs[second.arc_id] or not run.period_s:
            continue
        if stable_cohort([by_id[i] for i in run.arc_ids], hand, tol) is None:
            continue
        # Changing the linker must produce one continuous flight covering
        # both pieces. Use it as evidence only, never to move the catch.
        matches = [a for a in relink() if a.t_start == whole.t_start and a.t_end == tail.t_end
                   and whole.t_start < a.apex_t() < tail.t_start
                   and all(_same_flight(a, part, cfg.arc_dedup_overlap_frac,
                                        min(cfg.arc_dedup_traj_tol, tol), 5) for part in (whole, tail))]
        if len(matches) != 1:
            continue
        joint = matches[0]
        # Use the original boxes here. Clustering can combine two nearby
        # props before either trajectory is fitted.
        if owners is None:
            dets = sorted((d for d in dets if d.confidence > 0), key=lambda d: d.t)
            owners = assign_detections(dets, result.arcs, resid_tol=tol, time_margin=0.)
        if not _one_descent(whole, tail, joint, second.t - first.t, hand, dets, owners, by_id, cfg):
            continue
        launches = _hand_witnesses(tail, hand, second.t, run.period_s, dets, owners, by_id, cfg, restart=run)
        if len(launches) == 1:
            redundant.add(tail.id)
    return redundant


def recover_flat_stitch(
    result: SessionResult, before_stitch: list[Arc], dets: list[Detection], cfg: AnalyzeConfig,
) -> list[Arc] | None:
    """Revisit a missed reception when joining two flights flattened both tops."""
    # A fit can pass the stitch residual check yet fail the gravity floor
    # that both of its constituents had to clear before stitching.
    flat = [a for a in result.arcs if 2 * a.ay < cfg.g_range[0]]
    if len(flat) != 1:
        return None
    union = flat[0]
    run = next((r for r in result.runs if union.id in r.arc_ids), None)
    if not run or not run.period_s or run.end_reason == "drop":
        return None
    landings = [c.t for c in landing_catches(result) if c.arc_id in run.arc_ids]
    if len(landings) < 2:
        return None

    # A long stitch can also suppress another prop during parallel-arc
    # deduplication. Start with all of the original fits inside its span.
    parts = [a for a in before_stitch if union.t_start <= a.t_start and a.t_end <= union.t_end]
    if len(parts) < 2:
        return None
    first, last = parts[0], max(parts, key=lambda a: a.t_end)
    if (first.t_start != union.t_start or last.t_end != union.t_end
            or len(_flights_distorted_by_two_apex_merge(union, first, last, cfg.resid_tol)) != 2):
        return None
    kept = [a for a in result.arcs if a.id != union.id]
    added = []
    next_id = max(a.id for a in result.arcs) + 1
    for part in parts:
        if not cfg.g_range[0] <= 2 * part.ay <= cfg.g_range[1]:
            return None
        if any(_same_flight(part, a, cfg.arc_dedup_overlap_frac, cfg.arc_dedup_traj_tol, 5)
               for a in kept + added):
            return None
        added.append(part.model_copy(update={"id": next_id + len(added)}))

    dets = filter_static_detections(
        [d for d in dets if d.confidence > 0], cell=cfg.static_cell, max_span_s=cfg.static_max_span_s,
    )
    arcs = sorted(kept + added, key=lambda a: a.t_start)
    hand = result.hand_line_y
    owners = assign_detections(dets, arcs, resid_tol=cfg.resid_tol)
    by_id = {a.id: a for a in arcs}
    for arc in added:
        times = sorted({d.t for d, owner in zip(dets, owners) if owner == arc.id})
        if (len(times) < max(2, cfg.min_points) or not times[0] < arc.apex_t() < times[-1]
                or any(b - a > cfg.link_max_dt for a, b in pairwise(times))):
            return None
        roots = hand_line_crossings(arc, hand)
        if (not roots or not landings[0] < roots[1] < landings[-1]
                or not _hand_witnesses(arc, hand, roots[1], run.period_s, dets, owners, by_id, cfg)):
            return None
    return arcs


def crossing_flights(fits: list[Arc], result: SessionResult, cfg: AnalyzeConfig) -> list[Arc]:
    """Look for a cascade discarded by the first gravity vote.

    A ball lifted in one hand can top out like a flight. If only those
    short lifts survived, check the gravity of the longer throws across
    the body. Never replace a reported drop or an existing moving fit.
    """
    tol = cfg.resid_tol
    if not fits or result.drops or any(abs(a.bx * a.duration()) > 2 * tol for a in result.arcs):
        return []
    moving = [
        a for a in fits if a.t_start < a.apex_t() < a.t_end
        and abs(a.bx * a.duration()) > 2 * tol
    ]
    original = _shared_gravity([a.ay for a in fits])
    if not moving or any(abs(a.ay - original) <= _GRAVITY_BAND * original for a in moving):
        return []

    gravity = float(np.median([a.ay for a in moving]))
    mid = float(np.median([a.x_at(a.apex_t()) for a in moving]))
    crossing = [
        a for a in moving if abs(a.ay - gravity) <= _GRAVITY_BAND * gravity
        and min(a.cx, a.x_at(a.t_end)) < mid - tol
        and max(a.cx, a.x_at(a.t_end)) > mid + tol
    ]
    flights = dedup_parallel_arcs(
        crossing, overlap_frac=cfg.arc_dedup_overlap_frac, traj_tol=cfg.arc_dedup_traj_tol,
    )
    # Lifts can outnumber throws. Require throws in both directions
    # accounting for more observed time than all other fits combined.
    if (not flights or 2 * sum(a.duration() for a in flights) <= sum(a.duration() for a in fits)
            or not min(a.bx for a in flights) < 0 < max(a.bx for a in flights)):
        return []
    flights.sort(key=lambda a: a.t_start)
    return [a.model_copy(update={"id": i}) for i, a in enumerate(flights)]


def witnessed_cascade(
    original: SessionResult, candidate: SessionResult, dets: list[Detection], cfg: AnalyzeConfig,
) -> bool:
    """Only replace low lifts when every counted landing has a visible return."""
    if len(candidate.runs) != 1 or candidate.drops:
        return False
    run = candidate.runs[0]
    if not run.period_s or run.catches <= sum(r.catches for r in original.runs):
        return False
    arcs, hand = candidate.arcs, candidate.hand_line_y
    if len(run.arc_ids) != len(arcs) or stable_cohort(arcs, hand, cfg.resid_tol) is None:
        return False
    # A separate attempt or a high vertical throw is not a hand carry.
    below = max(a.apex_y() for a in arcs) + 2 * cfg.resid_tol
    if any(a.apex_y() < below or not arcs[0].t_start <= a.apex_t() <= arcs[-1].t_end
           for a in original.arcs):
        return False
    points = sorted((d for d in dets if d.confidence > 0), key=lambda d: (d.t, d.x, d.y))
    owners = assign_detections(points, arcs, resid_tol=cfg.resid_tol)
    return all(
        _lift_after_landing(arcs[c.arc_id], c.t, hand, run.period_s, points, owners, cfg)
        for c in landing_catches(candidate)
    )


def _lift_after_landing(
    arc: Arc, landing: float, hand: float, period: float,
    points: list[Detection], owners: list[int], cfg: AnalyzeConfig,
) -> bool:
    """Follow the ball into a lift. A later visit to the same spot is insufficient."""
    x = arc.x_at(landing)
    step, tol = cfg.link_max_dt, cfg.resid_tol
    start = bisect_left(points, min(arc.t_end, landing - step), key=lambda d: d.t)
    end = bisect_left(points, landing + period, lo=start, key=lambda d: d.t)
    previous = None
    low = None
    for t, frame in groupby(range(start, end), key=lambda i: points[i].t):
        # Follow the fit to the hand. After contact, look for an upward
        # turn at the same spot, allowing close duplicate boxes.
        cx, cy = (arc.x_at(t), arc.y_at(t)) if t <= landing else (x, hand)
        near = [i for i in frame if hypot(points[i].x - cx, points[i].y - cy) <= cfg.link_max_dist]
        if not near:
            continue
        d = points[near[0]]
        if any(owners[i] not in (-1, arc.id) or hypot(points[i].x - d.x, points[i].y - d.y) > 2 * tol
               for i in near):
            return False
        if previous is None:
            if t > landing or owners[near[0]] != arc.id:
                return False
        elif (d.frame_idx != previous.frame_idx + 1 or t - previous.t > step
              or hypot(d.x - previous.x, d.y - previous.y) > cfg.link_max_dist):
            return False
        previous = d
        if t > landing:
            if low is not None and low - d.y > tol and arc.y_at(t) - d.y > 2 * tol:
                return True
            low = max(low, d.y) if low is not None else d.y
    return False
