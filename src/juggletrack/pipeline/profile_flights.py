"""Reconcile observed flights from alternate fits inside an accepted profile-motion run."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict

from juggletrack.analyze import AnalyzeConfig, _events_from_arcs
from juggletrack.arcs.local_cascade import _verify
from juggletrack.events import CATCH_EXTRAPOLATION_MARGIN, FLOOR_MARGIN
from juggletrack.events.catches import hand_line_crossings, reported_catches
from juggletrack.events.contact_motion import timed_catches
from juggletrack.types import Arc, ColorRecoveredRun, Detection, SessionResult


def _same_flight(a: Arc, b: Arc, cfg: AnalyzeConfig) -> bool:
    """Compare three positions within both observed spans, including horizontal direction."""
    lo, hi = max(a.t_start, b.t_start), min(a.t_end, b.t_end)
    return (a.bx * b.bx > 0 and hi - lo >= cfg.min_duration
            and all(abs(a.x_at(t) - b.x_at(t)) <= 2 * cfg.resid_tol
                    and abs(a.y_at(t) - b.y_at(t)) <= 2 * cfg.resid_tol
                    for t in (lo, (hi + lo) / 2, hi)))


def _near_apex(a: Arc, b: Arc, tol: float) -> bool:
    t = a.apex_t()
    return (b.t_start <= t <= b.t_end and abs(a.x_at(t) - b.x_at(t)) < 2 * tol
            and abs(a.y_at(t) - b.y_at(t)) < 2 * tol)


def _slots(run, observed, donor, cfg):
    """Anchor two runs with uniquely shared flights, then locate distinct alternatives."""
    matches = {a.id: [b.id for b in donor if _same_flight(a, b, cfg)] for a in observed}
    shared = {i: ids[0] for i, ids in matches.items() if len(ids) == 1}
    if len(shared) < 2 or len(set(shared.values())) != len(shared):
        return {}
    times = [hand_line_crossings(a, run.hand_line_y)[1] for a in observed]
    slots = defaultdict(list)
    for b in donor:
        if any(_same_flight(a, b, cfg) or _near_apex(a, b, cfg.resid_tol)
               or _near_apex(b, a, cfg.resid_tol) for a in observed):
            continue
        launch, land = hand_line_crossings(b, run.hand_line_y)
        if (not run.start_t <= land < times[-1] or b.apex_y() >= run.hand_line_y
                or launch < b.t_start - CATCH_EXTRAPOLATION_MARGIN
                or land > b.t_end + CATCH_EXTRAPOLATION_MARGIN
                or b.y_at(b.t_end) > run.hand_line_y + FLOOR_MARGIN):
            continue
        slot = bisect_left(times, land)
        if b.bx * observed[slot].bx >= 0:
            continue
        if slot and (observed[slot].id not in shared or observed[slot - 1].id not in shared
                     or b.bx * observed[slot - 1].bx >= 0):
            continue
        slots[slot].append(b)
    return {slot: group[0] for slot, group in slots.items() if len(group) == 1}


def _overlapping_flights(session, run):
    arcs = {a.id: a for a in session.arcs}
    return [[arcs[i] for i in other.arc_ids] for other in session.runs
            if other.start_t < run.end_t and run.start_t < other.end_t]


def _span(run, arcs):
    return (min([run.start_t, *(arcs[i].t_start for i in run.arc_ids)]),
            max([run.end_t, *(arcs[i].t_end for i in run.arc_ids)]))


def _corroborates(required, flights, cfg):
    """Each requested trajectory must have its own unambiguous match in this run."""
    matches = [[b.id for b in flights if _same_flight(a, b, cfg)] for a in required]
    return all(len(ids) == 1 for ids in matches) and len({ids[0] for ids in matches}) == len(required)


def complete_profile_runs(
    combined: SessionResult, accepted: SessionResult, motion_fit: SessionResult,
    temporal_fit, motion: list[Detection], cfg: AnalyzeConfig,
) -> SessionResult:
    """Add witnessed flights only to newly accepted combined-stream runs.

    A third fit with witnessed duplicate suppression must corroborate both
    neighbors of an interior landing, or the leading landing itself and its
    following flight. It is computed only when the motion fit offers a candidate.
    """
    result = combined
    arcs = {a.id: a for a in combined.arcs}
    for run in combined.runs:
        if run in accepted.runs:
            continue
        observed = sorted((arcs[i] for i in run.arc_ids),
                          key=lambda a: hand_line_crossings(a, run.hand_line_y)[1])
        options = [_slots(run, observed, flights, cfg)
                   for flights in _overlapping_flights(motion_fit, run)]
        options = [slots for slots in options if slots]
        if len(options) != 1:
            continue
        confirmation = _overlapping_flights(temporal_fit(), run)
        slots = {}
        for slot, arc in options[0].items():
            anchors = [observed[slot - 1] if slot else arc, observed[slot]]
            if sum(_corroborates(anchors, flights, cfg) for flights in confirmation) == 1:
                slots[slot] = arc
        if not slots:
            continue
        next_id = max(arcs) + 1
        extras = [a.model_copy(update={"id": next_id + i})
                  for i, (_, a) in enumerate(sorted(slots.items()))]
        union = sorted(observed + extras, key=lambda a: a.t_start)
        verified = _verify(union, cfg.resid_tol)
        if verified is None or any(a not in verified.arcs for a in extras):
            continue
        trial = _events_from_arcs(union, motion[-1].t, cfg, hand_line_override=run.hand_line_y)
        if len(trial.runs) != 1 or trial.drops or trial.runs[0].catches != len(union):
            continue
        updated = ColorRecoveredRun(**trial.runs[0].model_dump(), hand_line_y=run.hand_line_y)
        updated_arcs = {**arcs, **{a.id: a for a in extras}}
        lo, hi = _span(updated, updated_arcs)
        neighbors = (_span(other, arcs) for other in result.runs if other != run)
        if any(lo <= end and start <= hi for start, end in neighbors):
            continue

        events = None
        if cfg.estimate_contact_times or result.catches is not None:
            clock = timed_catches(motion, trial) if cfg.estimate_contact_times else reported_catches(trial)
            new = [e for e in clock if e.arc_id >= next_id]
            events = sorted([*reported_catches(result), *new], key=lambda e: (e.t, e.arc_id))
        runs = sorted((updated if r == run else r for r in result.runs), key=lambda r: r.start_t)
        result = result.model_copy(update={
            "arcs": [*result.arcs, *extras], "runs": runs, "catches": events,
            "meta": {**result.meta, "color_recovered_catches":
                     sum(r.catches for r in runs if isinstance(r, ColorRecoveredRun))},
        })
        arcs = updated_arcs
    return result
