"""Conservative supplementary recovery from witnessed apexes in stable cohorts.

Unlike replacing extraction seeds, this stage preserves all existing fitted
arcs and the existing hand line. Proposals may be noisy; acceptance is separate.
No reference labels or recording identities enter either stage.
"""
from __future__ import annotations

import numpy as np

from juggletrack.arcs.extract import (
    _Moments, _exact_margin, _link_fragments, filter_static_detections,
)
from juggletrack.arcs.fit import fit_arc, points_array
from juggletrack.events.catches import derive_events, hand_line_crossings
from juggletrack.types import Arc, Detection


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


def stable_cohort(arcs: list[Arc], hand_line: float, resid_tol: float
                  ) -> tuple[float, float, float, float] | None:
    _, catches = derive_events(arcs, hand_line)
    catch_ids = {c.arc_id for c in catches}
    cohort = [a for a in arcs if a.id in catch_ids and a.t_start < a.apex_t() < a.t_end]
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
    cohort: tuple[float, float, float, float] | None,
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
                or abs(trial.bx) > .6 or trial.rmse > resid_tol):
            continue
        crossings = hand_line_crossings(trial, hand_line)
        if crossings is None:
            continue
        launch, landing = crossings
        # Both ends need observed support within the counter's existing
        # 150 ms extrapolation allowance; this stage never widens it.
        if launch < trial.t_start - .15 or landing > trial.t_end + .15:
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
