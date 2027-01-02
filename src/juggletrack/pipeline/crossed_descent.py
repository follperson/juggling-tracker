"""Recover the incoming flight when a window joins two crossing balls."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import pairwise
from math import hypot

import numpy as np

from juggletrack.analyze import AnalyzeConfig, _events_from_arcs, _restore_truncated_flights
from juggletrack.arcs.extract import _GRAVITY_BAND, _turns_in_x, extract_arcs
from juggletrack.arcs.fit import SupportedArc, fit_arc, points_array, record_members
from juggletrack.arcs.recover import recover_relinked_flights, stable_cohort
from juggletrack.detect.cluster import cluster_detections
from juggletrack.events.catches import derive_events, hand_line_crossings
from juggletrack.events.missed import mark_missed_flights
from juggletrack.types import Arc, CatchEvent, Detection, Run, SessionResult


def refit_crossed_descent(
    arc: Arc, hand: float, gravity: float, detections: list[Detection],
    earliest: float, cfg: AnalyzeConfig, *, confirmed: Sequence[Arc] = (),
) -> tuple[CatchEvent, Arc] | None:
    """Keep the observed landing and trace its ball back across the intersection."""
    if not isinstance(arc, SupportedArc) or arc.ay <= (1 + _GRAVITY_BAND) * gravity:
        return None
    # A wrong join can turn back sideways and put two centers into one
    # flight on several frames. Neither a fast throw nor jitter alone suffices.
    members = sorted(arc._members)
    counts = Counter(t for t, _, _ in members)
    if (sum(n > 1 for n in counts.values()) < 2
            or not _turns_in_x([list(p) for p in members], cfg.resid_tol)):
        return None

    frames: dict[float, list[Detection]] = defaultdict(list)
    for p in detections:
        if earliest <= p.t <= arc.t_end and p.confidence > 0:
            frames[p.t].append(p)
    # Start at the hand. Stop before the first ambiguous frame in the fit.
    path: list[Detection] = []
    times = sorted(frames, reverse=True)
    for t in times:
        hits = [p for p in frames[t] if (t, p.x, p.y) in arc._members]
        if t <= arc.apex_t() or len(hits) != 1:
            break
        path.append(hits[0])
    minimum = max(3, cfg.min_points)
    if (len(path) < minimum or path[0].t != arc.t_end
            or not path[1].y < hand <= path[0].y + cfg.resid_tol):
        return None

    radius = 2 * cfg.resid_tol
    for p in path[:2]:
        if any(q is not p and hypot(q.x - p.x, q.y - p.y) <= radius for q in frames[p.t]):
            return None

    # Subtract the shared gravity so both coordinates are linear. Refit
    # after each unique observation, skipping frames with competing balls.
    for t in times:
        if t >= path[-1].t:
            continue
        if path[-1].t - t > cfg.link_max_dt:
            break
        ts, xs, ys, weights = points_array(path).T
        dt = ts - t
        _, (x, y) = np.polyfit(dt, np.column_stack((xs, ys - gravity * dt**2)), 1, w=weights)
        near = [p for p in frames[t] if hypot(p.x - x, p.y - y) <= radius]
        if len(near) == 1:
            path.append(near[0])

    # Let the recovered points determine their own gravity. Require a
    # better fit and a witnessed rise before correcting a hand crossing.
    if (path[-1].t >= arc.t_start or arc.t_end - path[-1].t < cfg.min_duration
            or any(a.t - b.t > cfg.link_max_dt for a, b in pairwise(path))):
        return None
    token = record_members.set(True)
    try:
        trial = fit_arc(points_array(path), arc.id)
    finally:
        record_members.reset(token)
    if (abs(trial.ay - gravity) > _GRAVITY_BAND * gravity
            or trial.rmse >= min(arc.rmse, cfg.resid_tol)
            or not path[-minimum].t < trial.apex_t() < path[minimum - 1].t
            or any(hypot(p.x - trial.x_at(p.t), p.y - trial.y_at(p.t)) > radius for p in path)):
        return None
    _, catches = derive_events([trial], hand)
    if not catches:
        return None
    event = catches[0]
    prev, last = path[1], path[0]
    if last.y >= hand:
        return (event, trial) if prev.t <= event.t <= last.t else None

    # The last center can be just above the hand between camera frames.
    # Only bridge that interval if a separate confirmed flight accounts
    # for the rise in the mixed fit and continues past this reception.
    split = min(t for t, n in counts.items() if n > 1)
    rise = {p for p in members if p[0] < split}
    if (len(rise) < minimum or last.frame_idx != prev.frame_idx + 1 or last.y <= prev.y
            or not last.t <= event.t <= last.t + (last.t - prev.t)):
        return None
    others = [a for a in confirmed if isinstance(a, SupportedArc)
              and a.t_end > last.t and a.bx * trial.bx < 0 and rise <= a._members]
    if len(others) != 1:
        return None

    # Both fits may include the same center at a crossing. The other
    # ball must have its own observation on every frame of the descent.
    separate = {t for t, _, _ in others[0]._members - trial._members}
    if any(t not in separate for t in counts if t >= split):
        return None

    # Seeing a ball continue here could mean a miss or a second arrival.
    following = [d for d in detections if d.frame_idx == last.frame_idx + 1 and d.confidence > 0]
    if not any((d.t, d.x, d.y) in others[0]._members for d in following):
        return None
    for d in following:
        if (not last.t < d.t <= last.t + cfg.link_max_dt or d.t < event.t
                or hypot(d.x - trial.x_at(d.t), d.y - trial.y_at(d.t)) <= radius):
            return None
    return event, trial


def opening_descent(
    arc: Arc, hand: float, launches: list[Arc], detections: list[Detection], cfg: AnalyzeConfig,
) -> tuple[CatchEvent, Arc] | None:
    """Check whether a new fit joined the second launch to the first landing."""
    if (len(launches) < 2 or not isinstance(arc, SupportedArc)
            or not all(isinstance(a, SupportedArc) for a in launches)):
        return None
    first, second = launches[:2]
    if not (first.t_start < second.t_start == arc.t_start < first.apex_t()
            < arc.apex_t() < second.apex_t() < arc.t_end == first.t_end < second.t_end
            and first.bx * second.bx < 0 and first.rmse < arc.rmse
            and first._members.isdisjoint(second._members)):
        return None

    # Every sample must belong to one of the two throws, with a single
    # switch from the rising second ball to the descending first one.
    rise = arc._members & second._members
    descent = arc._members & first._members
    if (rise | descent != arc._members
            or min(len({t for t, _, _ in leg}) for leg in (rise, descent)) < max(3, cfg.min_points)
            or max(rise)[0] >= min(descent)[0]
            or not _turns_in_x([list(p) for p in sorted(arc._members)], cfg.resid_tol)):
        return None

    # Require both balls through the crossing. The fits may assign both
    # centers to one throw for a frame, so check their combined support.
    known = set().union(*(a._members for a in launches))
    pair = {p for p in first._members | second._members if p[0] <= first.t_end}
    counts = Counter(t for t, _, _ in pair)
    path = []
    for d in detections:
        if not first.t_start <= d.t <= first.t_end or d.confidence <= 0:
            continue
        key = (d.t, d.x, d.y)
        if key not in known or counts[d.t] != (2 if d.t >= second.t_start else 1):
            return None
        if key in pair:
            path.append(d)
    if (len(path) != len(pair)
            or any(b.frame_idx > a.frame_idx + 1 or b.t - a.t > cfg.link_max_dt
                   for a, b in pairwise(path))):
        return None

    landing = [d for d in path if (d.t, d.x, d.y) in descent]
    if (len(landing) != len(descent) or not landing[-2].y < hand <= landing[-1].y
            or any(b.frame_idx != a.frame_idx + 1 for a, b in pairwise(landing))):
        return None
    for p in landing[-2:]:
        if any(d.t == p.t and d is not p and d.confidence > 0
               and hypot(d.x - p.x, d.y - p.y) <= 2 * cfg.resid_tol for d in detections):
            return None

    trial = first.model_copy(update={"id": arc.id})
    _, catches = derive_events([trial], hand)
    if catches and landing[-2].t <= catches[0].t <= landing[-1].t:
        return catches[0], trial
    return None


def relink_crossing_gap(
    session: SessionResult, raw: list[Detection], start: float, end: float, cfg: AnalyzeConfig,
    *, run: Run, earlier: tuple[Arc, ...] = (),
) -> list[Arc]:
    """Look for complete unclaimed paths in a bracketed gap in a cascade."""
    hand = session.hand_line_y
    cohort = stable_cohort(session.arcs, hand, cfg.resid_tol, earlier=earlier)
    if cohort is None:
        return []
    # A missed ball can deflect away from the extrapolated descent while
    # a spare leaves the same hand. Reject even off-path motion below it.
    if any(p.t >= start and p.y > hand + 2 * cfg.resid_tol for p in raw):
        return []

    # Greedy linking can exchange two balls at a crossing. Match the whole
    # frame together and omit ambiguous samples from each replacement fit.
    points = cluster_detections(raw, merge_dist=cfg.cluster_merge_dist)
    proposals = extract_arcs(
        points, g_range=cfg.g_range, resid_tol=cfg.resid_tol,
        min_points=cfg.min_points, min_duration=cfg.min_duration,
        link_max_dt=cfg.link_max_dt, link_max_dist=cfg.link_max_dist,
        em_iters=cfg.em_iters, static_cell=cfg.static_cell,
        static_max_span_s=cfg.static_max_span_s,
        recovery_mode="streaming", frame_assignment=True,
    )
    claimed = {p for a in session.arcs if isinstance(a, SupportedArc) for p in a._members}
    frames = defaultdict(list)
    for p in points:
        frames[p.t].append(p)
    gap = []
    for arc in proposals:
        if not isinstance(arc, SupportedArc) or not start < arc.t_end < end:
            continue
        support = []
        for t, frame in frames.items():
            if arc.t_start <= t <= arc.t_end:
                near = [p for p in frame if hypot(p.x - arc.x_at(t), p.y - arc.y_at(t)) <= 2 * cfg.resid_tol]
                if len(near) == 1:
                    p = near[0]
                    if (t, p.x, p.y) in arc._members and (t, p.x, p.y) not in claimed:
                        support.append(p)
        if len(support) >= max(3, cfg.min_points):
            gap.append(fit_arc(points_array(support)))

    # Each addition needs unused observations through the apex and a
    # separate rethrow from the receiving hand. Retain all existing fits.
    arcs = recover_relinked_flights(
        session.arcs, gap, points, hand, run, cfg, cohort, require_rethrow=True,
    )
    added = arcs[len(session.arcs):]
    if not added or mark_missed_flights(raw, arcs, hand, cfg.resid_tol, join_short_falls=True) != arcs:
        return []
    combined = _events_from_arcs(arcs, session.meta["t_last"], cfg, hand_line_override=hand)
    expected = set(run.arc_ids) | {a.id for a in added}
    if (len(combined.runs) != 1 or combined.drops
            or set(combined.runs[0].arc_ids) != expected):
        return []
    return added


def finish_short_descent(
    session: SessionResult, raw: list[Detection], arc: SupportedArc, cfg: AnalyzeConfig,
) -> Arc | None:
    """Follow a previously launched ball through unclaimed frames to its hand."""
    hand = session.hand_line_y
    roots = hand_line_crossings(arc, hand)
    if roots is None:
        return None
    points = cluster_detections(raw, merge_dist=cfg.cluster_merge_dist)
    path = [p for p in points if (p.t, p.x, p.y) in arc._members]
    if len({p.t for p in path}) != arc.n_points or len(path) != arc.n_points:
        return None
    path.sort(key=lambda p: p.t)
    used = {m for a in session.arcs if isinstance(a, SupportedArc) for m in a._members}
    # Keep the original launch and apex. Follow only a single free
    # center per frame up to the original prediction of hand contact.
    for p in points:
        if not arc.t_end < p.t <= roots[1]:
            continue
        if hypot(p.x - arc.x_at(p.t), p.y - arc.y_at(p.t)) > 2 * cfg.resid_tol:
            continue
        if (p.frame_idx != path[-1].frame_idx + 1 or not 0 < p.t - path[-1].t <= cfg.link_max_dt
                or (p.t, p.x, p.y) in used):
            return None
        path.append(p)
    # Stop on the near side of the hand line. Even one more low
    # observation can be a slip followed by the launch of a spare.
    last = path[-1]
    if last.t <= arc.t_end or not hand - cfg.resid_tol <= last.y < hand:
        return None
    # The final observation must be furthest down and across toward
    # the receiving hand. Leave a reversal to ordinary tracking.
    if any(p.y >= last.y or (last.x - p.x) * arc.bx <= 0 for p in path[arc.n_points - 1:-1]):
        return None
    if any(last.t < p.t <= last.t + cfg.link_max_dt
           and (p.y >= hand - cfg.resid_tol or hypot(p.x - last.x, p.y - last.y) <= cfg.link_max_dist)
           for p in raw):
        return None
    # A brief occlusion can hide the first part of a fall. As with a
    # vanished approach, even one deep observation vetoes the repair.
    if any(p.t > last.t and p.y > hand + 2 * cfg.resid_tol for p in raw):
        return None
    trial = fit_arc(points_array(path), arc.id)
    # Reuse the offline checks for a distinct rethrow, stable geometry and no fall.
    result = _restore_truncated_flights(
        session, points, session.meta["t_last"], cfg, lambda: [trial], join_short_falls=True,
    )
    if result is session or not any(a.id == arc.id and a == trial for a in result.arcs):
        return None
    return trial
