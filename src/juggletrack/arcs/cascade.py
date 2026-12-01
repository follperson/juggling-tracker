"""Recover a fragmented alternating cascade from continuously observed ball paths."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

import numpy as np

from juggletrack.arcs.fit import fit_arc, points_array, x_residuals
from juggletrack.events.catches import derive_events
from juggletrack.tracking.offline import associate_detections
from juggletrack.types import Arc, Detection, SessionResult


def _sustained(samples: list[Detection], qualifies: Callable[[Detection], bool],
               duration: float) -> bool:
    """Witness a motion over at least three consecutive source observations."""
    count = 0
    start = 0.0
    for point in samples:
        if not qualifies(point):
            count = 0
            continue
        if count == 0:
            start = point.t
        count += 1
        if count >= 3 and point.t - start >= duration:
            return True
    return False


def _flight(track: list[Detection], start: int, end: int, midline: float,
            hand: float, height: float, tol: float) -> tuple[Arc, float, bool] | None:
    """Fit the free flight between observed crossings, then verify reception below it."""
    rows = points_array(track[start:end + 1])
    arc = fit_arc(rows)
    if not (arc.t_start < arc.apex_t() < arc.t_end and midline - arc.apex_y() > 2 * tol):
        return None
    if (arc.rmse > tol or np.mean(x_residuals(arc, rows)**2)**.5 > tol
            or np.max(np.diff(rows[:, 0])) > .25 * arc.duration()):
        return None

    # A crossing alone also occurs on a drop. Follow this same ID to a turn
    # back upward or a sustained hold in the existing receiving-hand band.
    half = arc.t_end - arc.apex_t()
    last_supported = end
    following = [track[end]]
    for idx in range(end + 1, len(track)):
        point = track[idx]
        if point.t - arc.t_end > 1.8 * half or point.t - following[-1].t > .2 * half:
            break
        following.append(point)
        if (idx == last_supported + 1 and abs(point.y - arc.y_at(point.t)) <= tol
                and abs(point.x - arc.x_at(point.t)) <= 1.5 * tol):
            last_supported = idx
    bottom = max(following, key=lambda d: d.y)
    if abs(bottom.y - hand) > .22 * height:
        return None
    # A single upward box can be jitter or an ID switch at contact.
    returned = _sustained(following, lambda p: p.t > bottom.t and bottom.y - p.y >= tol,
                          .1 * half)
    settled = _sustained(following, lambda p: abs(p.y - bottom.y) <= .5 * tol, .25 * half)
    endpoint = track[last_supported]
    return arc.model_copy(update={"t_end": endpoint.t}), endpoint.y, returned or settled


def recover_cascade(detections: list[Detection], base: SessionResult, *, tol: float,
                    min_points: int, min_duration: float, g_range: tuple[float, float],
                    max_gap: float, max_distance: float) -> tuple[list[Arc], float] | None:
    """Return a complete observed sequence only when it bridges fragmented runs."""
    if len(base.runs) < 2 or base.drops or sum(r.catches for r in base.runs) < 12:
        return None
    kept = {i for r in base.runs for i in r.arc_ids}
    anchors = [a for a in base.arcs if a.id in kept and a.t_start < a.apex_t() < a.t_end]
    if len(anchors) < 12:
        return None
    hand = base.hand_line_y
    apex = float(np.median([a.apex_y() for a in anchors]))
    height = hand - apex
    if height < 6 * tol or np.median([abs(a.apex_y() - apex) for a in anchors]) > .1 * height:
        return None
    # Inside the flight a ball is still free on both crossings. Its fitted
    # parabola can then be followed into the receiving hand independently.
    midline = hand - .35 * height
    tracks: dict[int, list[Detection]] = defaultdict(list)
    try:
        assigned = associate_detections(detections, max_gap_s=max_gap, max_distance=max_distance)
    except ValueError:
        # Offline analysis also accepts legacy streams without a usable frame clock.
        return None
    for point in assigned:
        tracks[point.track_id].append(point.detection)

    _, old_catches = derive_events([a for a in base.arcs if a.id in kept], hand)
    counted_ids = {c.arc_id for c in old_catches}
    counted = [a for a in base.arcs if a.id in counted_ids]
    # A partial arc can count without a witnessed apex. Its identity cannot
    # safely be reconciled with another trajectory by comparing fitted apexes.
    if any(not a.t_start < a.apex_t() < a.t_end for a in counted):
        return None
    flights = []
    for track in tracks.values():
        track.sort(key=lambda d: d.t)
        start = None
        for end in range(1, len(track)):
            if track[end - 1].y >= midline > track[end].y:
                start = end - 1
            elif start is not None and track[end - 1].y < midline <= track[end].y:
                if end - start + 1 >= max(8, min_points) and track[end].t - track[start].t >= min_duration:
                    flight = _flight(track, start, end, midline, hand, height, tol)
                    if flight and g_range[0] <= 2 * flight[0].ay <= g_range[1]:
                        arc, y, reception = flight
                        # If the recording cuts off at the hands, retain a flight
                        # the original run already counted at this same apex.
                        t = arc.apex_t()
                        if reception or any(
                            abs(t - a.apex_t()) < .1 * arc.duration()
                            and np.hypot(arc.x_at(t) - a.x_at(t), arc.y_at(t) - a.y_at(t)) < 2 * tol
                            for a in counted
                        ):
                            flights.append((arc, y))
                start = None
    if len(flights) <= sum(r.catches for r in base.runs):
        return None
    flights.sort(key=lambda flight: flight[0].apex_t())
    arcs = [a.model_copy(update={"id": i}) for i, (a, _) in enumerate(flights)]
    gaps = np.diff([a.apex_t() for a in arcs])
    beat = float(np.median(gaps))
    # A second copy of a ball, a missing beat, a pause, or a non-alternating
    # pattern invalidates the whole reconstruction. Never fill a gap from cadence.
    if (beat <= 0 or np.any(np.abs(gaps - beat) > .35 * beat)
            or any(a.bx * b.bx >= 0 for a, b in zip(arcs, arcs[1:]))):
        return None
    # Never discard another established run outside the reconstructed passage.
    observed_start = max(min(r.start_t for r in base.runs), min(d.t for d in detections))
    observed_end = min(max(r.end_t for r in base.runs), max(d.t for d in detections))
    if observed_start < arcs[0].t_start - beat or observed_end > arcs[-1].t_end + beat:
        return None
    # A recording can start or end mid-flight. Keep previously witnessed
    # boundary receptions even though their opposite midline crossing is absent.
    first, last = arcs[0].apex_t(), arcs[-1].apex_t()
    matched = set()
    for old in anchors:
        t = old.apex_t()
        nearby = [a for a in arcs if abs(a.apex_t() - t) <= .35 * beat
                  and np.hypot(a.x_at(t) - old.x_at(t), a.y_at(t) - old.y_at(t)) <= 3 * tol]
        if nearby:
            if old.id in counted_ids:
                if len(nearby) != 1 or nearby[0].id in matched:
                    return None
                matched.add(nearby[0].id)
        elif old.id in counted_ids:
            # A distinct partial flight can sit one beat beyond either end.
            # Ambiguous boundary events veto the replacement.
            if min(abs(t - (first - beat)), abs(t - (last + beat))) > .35 * beat:
                return None
            matched.add(len(arcs))
            arcs.append(old.model_copy(update={"id": len(arcs)}))
        elif first <= t <= last:
            return None
    return sorted(arcs, key=lambda a: a.t_start), float(np.median([y for _, y in flights]))
