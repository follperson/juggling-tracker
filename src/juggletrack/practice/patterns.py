"""Recognize regular alternating throw geometry in a front-facing recorded run."""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Sequence
from math import ceil, floor, isfinite
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, SerializeAsAny, computed_field

from juggletrack.events.catches import hand_line_crossings
from juggletrack.types import Arc, Run, SessionResult, run_hand_line


class PatternFlight(BaseModel):
    arc_id: int
    launch_t: float
    landing_t: float
    launch_x: float
    landing_x: float
    geometry: Literal["crossing", "same-side", "unresolved", "not-assessed"] = "not-assessed"


class RunPattern(BaseModel):
    run_number: int
    start_t: float
    end_t: float
    family: Literal["cascade-like", "asynchronous fountain-like", "alternating landings",
                    "undetermined"] = "undetermined"
    reason: str = ""
    run_arcs: int
    usable_flights: int
    crossing: int = 0
    same_side: int = 0
    beat_s: float | None = None
    hand_line_y: float | None = None
    midpoint_x: float | None = None
    side_margin_x: float | None = None
    adjacent_pairs: int = 0
    regular_launch_pairs: int = 0
    alternating_landing_pairs: int = 0
    overlapping_pairs: int = 0
    duration_ratio: float | None = None
    flights: list[PatternFlight] = Field(default_factory=list)


class PatternPair(BaseModel):
    """Evidence between successive usable fitted flights, not detected transitions."""

    first_arc_id: int
    second_arc_id: int
    first_launch_t: float
    second_launch_t: float
    first_landing_t: float
    second_landing_t: float
    launch_gap_s: float
    launch_rhythm: Literal["regular", "irregular", "unknown"]
    landing_order: Literal["in-order", "out-of-order", "unknown"]
    landing_sides: Literal["alternating", "same-side", "unknown"]
    overlap: Literal["overlapping", "not-overlapping"]


class RunPatternTimeline(RunPattern):
    pairs: list[PatternPair] = Field(default_factory=list)
    excluded_arc_ids: list[int] = Field(default_factory=list)


class BallCountEvidence(BaseModel):
    """Conditional steady-pattern arithmetic; never observed object identity."""

    median_flight_s: float | None = None
    flight_to_beat: float | None = None
    ratio_variability_interval: tuple[float, float] | None = None
    dwell_beats: tuple[float, float] = (0.0, 2.0)
    candidates: list[int] | None = None
    reason: str
    qualification: str = (
        "Conditional on steady single-height throws, one release per observed beat, "
        "no missed releases, and dwell within two beats. Times are fitted hand-line "
        "crossings, not observed contacts. The variability interval is not a confidence "
        "interval and excludes unknown fit/hand-line error. Candidates are not verified ball counts."
    )


class RunPatternBallCount(RunPattern):
    ball_count: BallCountEvidence


class RunPatternTimelineBallCount(RunPatternTimeline):
    ball_count: BallCountEvidence


class PatternWindow(BaseModel):
    window_index: int
    start_t: float
    end_t: float
    partial: bool
    assigned_arc_ids: list[int]
    boundary_excluded_arc_ids: list[int]
    observed_boundary_arc_ids: list[int] = Field(default_factory=list)
    unusable_arc_ids: list[int]
    evidence: SerializeAsAny[RunPattern]


class PatternWindowReview(BaseModel):
    window_seconds: float
    alignment: Literal["run-start"] = "run-start"
    start_t: float
    end_t: float
    windows: list[PatternWindow]
    unassigned_arc_ids: list[int]
    gap_semantics: str = (
        "Only windows containing an assigned observed-span midpoint are listed. "
        "Skipped indices have unknown pattern evidence, not verified inactivity. "
        "Usable flights require their complete recorded observation span and fitted "
        "launch-to-landing interval inside the assigned window. Observed-boundary "
        "IDs are a subset of boundary exclusions. "
        "Windows describe fitted evidence, not exact change points or verified ball counts."
    )

    def window_at(self, t: float, starts: Sequence[float]) -> PatternWindow | None:
        """Return occupied evidence for a source time, allowing the run's final frame."""
        index = bisect_right(starts, t) - 1
        if index >= 0:
            window = self.windows[index]
            if window.start_t <= t < window.end_t or t == window.end_t == self.end_t:
                return window
        return None


class WindowedRunPattern(RunPattern):
    window_review: PatternWindowReview


class WindowedRunPatternTimeline(RunPatternTimeline):
    window_review: PatternWindowReview


class WindowedRunPatternBallCount(RunPatternBallCount):
    window_review: PatternWindowReview


class WindowedRunPatternTimelineBallCount(RunPatternTimelineBallCount):
    window_review: PatternWindowReview


class PatternRangeGap(BaseModel):
    start_t: float
    end_t: float


class PatternRangeRun(BaseModel):
    run_number: int
    start_t: float
    end_t: float
    source_start_t: float
    source_end_t: float
    assigned_arc_ids: list[int]
    boundary_excluded_arc_ids: list[int]
    observed_boundary_arc_ids: list[int]
    unusable_arc_ids: list[int]
    unlocated_arc_ids: list[int]
    evidence: SerializeAsAny[RunPattern]

    @computed_field
    @property
    def flight_gaps(self) -> list[PatternRangeGap]:
        spans = ((f.launch_t, f.landing_t) for f in self.evidence.flights)
        return _complement_gaps(self.start_t, self.end_t, spans)


class PatternRangeReview(BaseModel):
    start_t: float
    end_t: float
    status: Literal["evidence", "insufficient-evidence", "no-runs"]
    runs: list[PatternRangeRun]
    gaps: list[PatternRangeGap]
    gap_semantics: str = (
        "Gaps have no intersecting detected run; pattern evidence there is unknown, "
        "not verified inactivity. Each run is assessed separately using only fitted "
        "flights and their complete recorded observation spans fully contained in its selected "
        "extent. Observed-boundary IDs are a subset of boundary exclusions. Overlapping observed spans, "
        "including unusable and boundary flights, remain in the local coverage denominator. "
        "Unlocated run arc IDs may or may not belong to the selection; they are reported "
        "separately and conservatively retained in the coverage denominator. "
        "This reviews previously fitted arcs and the detected run's hand line; it does not rerun "
        "detection, fit arcs to a clipped recording, or establish a counterfactual independent "
        "of surrounding footage. Even a full-run selection can exclude observation spans beyond "
        "the run edges that whole-run recognition accepts. No pattern is extrapolated through gaps. "
        "Per-run flight gaps are portions of the selected run extent outside the union of usable "
        "fitted launch-to-landing intervals. Missing fitted coverage does not establish idle time, "
        "an actual interruption, a pattern change, or continuous correctness."
    )


def recognize_pattern_range(session: SessionResult, *, from_s: float, to_s: float,
                            timeline: bool = False,
                            ball_count: bool = False) -> PatternRangeReview:
    """Review an explicit source-time selection without changing whole-run recognition."""
    if not (isfinite(from_s) and isfinite(to_s) and 0 <= from_s < to_s):
        raise ValueError("range requires finite seconds with 0 <= --from-s < --to-s")
    arcs = {arc.id: arc for arc in session.arcs}
    reports = []
    extents = []
    for number, run in enumerate(session.runs, 1):
        if not (isfinite(run.start_t) and isfinite(run.end_t) and run.start_t <= run.end_t):
            raise ValueError("range review requires finite ordered run times")
        left, right = max(from_s, run.start_t), min(to_s, run.end_t)
        if left >= right:
            continue
        hand_y = run_hand_line(run, session.hand_line_y)
        assigned, boundary, observed_boundary, unusable, unlocated = [], [], [], [], []
        available = {}
        for arc_id in sorted(set(run.arc_ids)):
            arc = arcs.get(arc_id)
            if arc is None or not (isfinite(arc.t_start) and isfinite(arc.t_end)
                                   and arc.t_start <= arc.t_end):
                unlocated.append(arc_id)
                continue
            flight = _flight(arc, run, hand_y)
            observed_overlap = arc.t_start < right and arc.t_end > left
            fitted_overlap = flight is not None and flight[0] < right and flight[0] + flight[1] > left
            if not (observed_overlap or fitted_overlap):
                continue
            assigned.append(arc_id)
            if not (left <= arc.t_start and arc.t_end <= right):
                boundary.append(arc_id)
                observed_boundary.append(arc_id)
            elif flight is None:
                unusable.append(arc_id)
            elif not (left <= flight[0] and flight[0] + flight[1] <= right):
                boundary.append(arc_id)
            else:
                available[arc_id] = arc
        local = run.model_copy(update=dict(start_t=left, end_t=right,
                                           arc_ids=assigned + unlocated))
        evidence = _decorate(_run_pattern(number, local, available, hand_y),
                             local, timeline, ball_count, beat_scope="selected-range")
        reports.append(PatternRangeRun(
            run_number=number, start_t=left, end_t=right,
            source_start_t=run.start_t, source_end_t=run.end_t,
            assigned_arc_ids=assigned, boundary_excluded_arc_ids=boundary,
            observed_boundary_arc_ids=observed_boundary,
            unusable_arc_ids=unusable, unlocated_arc_ids=unlocated, evidence=evidence))
        extents.append((left, right))
    gaps = _complement_gaps(from_s, to_s, extents)
    status = ("no-runs" if not reports else "evidence" if any(
        r.evidence.family != "undetermined" for r in reports) else "insufficient-evidence")
    return PatternRangeReview(start_t=from_s, end_t=to_s, status=status, runs=reports, gaps=gaps)


def _complement_gaps(start: float, end: float,
                     intervals: Iterable[tuple[float, float]]) -> list[PatternRangeGap]:
    """Return positive-duration portions of [start, end] outside interval coverage."""
    gaps = []
    cursor = start
    for left, right in sorted(intervals):
        left, right = max(start, left), min(end, right)
        if right <= left:
            continue
        if left > cursor:
            gaps.append(PatternRangeGap(start_t=cursor, end_t=left))
        cursor = max(cursor, right)
    if cursor < end:
        gaps.append(PatternRangeGap(start_t=cursor, end_t=end))
    return gaps


def _decorate(result: RunPattern, run: Run, timeline: bool, ball_count: bool, *,
              beat_scope: str = "whole-run") -> RunPattern:
    if timeline:
        result = _timeline(result, run)
    if ball_count:
        model = RunPatternTimelineBallCount if timeline else RunPatternBallCount
        result = model(**result.model_dump(), ball_count=_ball_count(result, beat_scope))
    return result


def _window_review(number: int, run: Run, arcs: dict[int, Arc], hand_y: float,
                   seconds: float, timeline: bool, ball_count: bool) -> PatternWindowReview:
    start, end = max(0.0, run.start_t), run.end_t
    if not (isfinite(run.start_t) and isfinite(start) and isfinite(end) and end >= start):
        raise ValueError("window review requires finite ordered run times")
    occupied: dict[int, list[int]] = {}
    unassigned = []
    for arc_id in sorted(set(run.arc_ids)):
        arc = arcs.get(arc_id)
        if arc is None or not (isfinite(arc.t_start) and isfinite(arc.t_end)
                               and arc.t_start <= arc.t_end):
            unassigned.append(arc_id)
            continue
        midpoint = arc.t_start / 2 + arc.t_end / 2
        if not start <= midpoint <= end or end == start:
            unassigned.append(arc_id)
            continue
        quotient = (midpoint - start) / seconds
        if not isfinite(quotient):
            raise ValueError("window duration is too small for the source clock")
        index = floor(quotient)
        # Division can round an exact nonzero boundary just below an integer.
        # Correct against the same computed bounds that the report will expose.
        if midpoint < start + index * seconds:
            index = max(0, index - 1)
        elif midpoint >= start + (index + 1) * seconds:
            index += 1
        if start + index * seconds >= end:
            index = max(0, index - 1)  # final endpoint belongs to the final window
        left = start + index * seconds
        right = min(end, start + (index + 1) * seconds)
        if not (right > left and left <= midpoint <= right
                and (midpoint < right or midpoint == end)):
            raise ValueError("window duration is below source-clock precision")
        occupied.setdefault(index, []).append(arc_id)
    windows = []
    for index, ids in sorted(occupied.items()):
        left = start + index * seconds
        full_right = start + (index + 1) * seconds
        right = min(end, full_right)
        if not (isfinite(left) and isfinite(right) and right > left):
            raise ValueError("window duration is below source-clock precision")
        local = run.model_copy(update=dict(start_t=left, end_t=right, arc_ids=ids))
        available, boundary, observed_boundary, unusable = {}, [], [], []
        for arc_id in ids:
            arc = arcs[arc_id]
            flight = _flight(arc, run, hand_y)
            if not (left <= arc.t_start and arc.t_end <= right):
                boundary.append(arc_id)
                observed_boundary.append(arc_id)
            elif flight is None:
                unusable.append(arc_id)
            elif not (left <= flight[0] and flight[0] + flight[1] <= right):
                boundary.append(arc_id)
            else:
                available[arc_id] = arcs[arc_id]
        evidence = _decorate(_run_pattern(number, local, available, hand_y),
                             local, timeline, ball_count)
        windows.append(PatternWindow(
            window_index=index, start_t=left, end_t=right,
            partial=end < full_right, assigned_arc_ids=ids,
            boundary_excluded_arc_ids=boundary, observed_boundary_arc_ids=observed_boundary,
            unusable_arc_ids=unusable,
            evidence=evidence))
    return PatternWindowReview(window_seconds=seconds, start_t=start, end_t=end,
                               windows=windows, unassigned_arc_ids=unassigned)


def _ball_count(result: RunPattern, beat_scope: str) -> BallCountEvidence:
    evidence = BallCountEvidence(reason=f"No positive {beat_scope} beat is available.")
    if result.beat_s is None or result.beat_s <= 0 or not result.flights:
        return evidence
    durations = np.array([f.landing_t - f.launch_t for f in result.flights])
    gaps = np.diff([f.launch_t for f in result.flights])
    evidence.median_flight_s = float(np.median(durations))
    evidence.flight_to_beat = evidence.median_flight_s / result.beat_s
    gap_low, gap_high = np.quantile(gaps, [0.1, 0.9])
    if gap_low <= 0:
        evidence.reason = "Launch gaps do not establish a positive alternating clock."
        return evidence
    duration_low, duration_high = np.quantile(durations, [0.1, 0.9])
    low, high = float(duration_low / gap_high), float(duration_high / gap_low)
    evidence.ratio_variability_interval = (low, high)
    if result.family not in ("cascade-like", "asynchronous fountain-like"):
        evidence.reason = "A named steady alternating single-height family was not established."
    elif result.usable_flights != result.run_arcs:
        evidence.reason = "Some run arcs lack usable launch/landing evidence."
    elif any(count != result.adjacent_pairs for count in (
        result.regular_launch_pairs, result.alternating_landing_pairs, result.overlapping_pairs
    )):
        evidence.reason = "Some adjacent flights fail the regular, alternating, in-order overlap checks."
    else:
        parity = 1 if result.family == "cascade-like" else 0
        evidence.candidates = [n for n in range(max(1, ceil(low)), floor(high + 2) + 1)
                               if n % 2 == parity]
        evidence.reason = ("Conditional integers from flight/beat + dwell/beat and geometry parity."
                           if evidence.candidates else
                           "No integer of the family parity fits the dwell/variability envelope.")
    return evidence


def _timeline(result: RunPattern, run: Run) -> RunPatternTimeline:
    report = RunPatternTimeline(**result.model_dump())
    report.excluded_arc_ids = sorted(set(run.arc_ids) - {f.arc_id for f in result.flights})
    for first, second in zip(result.flights, result.flights[1:]):
        gap = second.launch_t - first.launch_t
        rhythm = "unknown"
        if result.beat_s is not None:
            rhythm = "regular" if 0.65 * result.beat_s <= gap <= 1.35 * result.beat_s else "irregular"
        sides, order = "unknown", "unknown"
        if result.midpoint_x is not None:
            order = "in-order" if second.landing_t > first.landing_t else "out-of-order"
            left = first.landing_x - result.midpoint_x
            right = second.landing_x - result.midpoint_x
            if abs(left) > result.side_margin_x and abs(right) > result.side_margin_x:
                sides = "alternating" if left * right < 0 else "same-side"
        report.pairs.append(PatternPair(
            first_arc_id=first.arc_id, second_arc_id=second.arc_id,
            first_launch_t=first.launch_t, second_launch_t=second.launch_t,
            first_landing_t=first.landing_t, second_landing_t=second.landing_t,
            launch_gap_s=gap, launch_rhythm=rhythm, landing_order=order,
            landing_sides=sides,
            overlap="overlapping" if first.landing_t > second.launch_t else "not-overlapping"))
    return report


def _flight(arc: Arc, run: Run, hand_y: float):
    # Both hand-line positions may need a little extrapolation, but an
    # apex-only fragment cannot tell us where the throw started or landed.
    if arc.ay <= 0 or hand_y - arc.apex_y() < 0.02:
        return None
    launch, land = hand_line_crossings(arc, hand_y)
    duration = land - launch
    if not (max(0.0, run.start_t) - 1e-8 <= launch < land <= run.end_t + 1e-8):
        return None
    if not arc.t_start <= arc.apex_t() <= arc.t_end:
        return None
    if arc.t_start > launch + 0.25 * duration or arc.t_end < land - 0.25 * duration:
        return None
    start_x, end_x = arc.x_at(launch), arc.x_at(land)
    if not (0 <= start_x <= 1 and 0 <= end_x <= 1):
        return None
    return launch, duration, start_x, end_x, arc.rmse


def _run_pattern(number: int, run: Run, arcs: dict[int, Arc], hand_y: float) -> RunPattern:
    ids = set(run.arc_ids)
    flights = sorted(
        (*flight, i) for i in ids if i in arcs and (flight := _flight(arcs[i], run, hand_y))
    )
    result = RunPattern(run_number=number, start_t=run.start_t, end_t=run.end_t,
                        run_arcs=len(ids), usable_flights=len(flights), hand_line_y=hand_y,
                        flights=[PatternFlight(arc_id=f[5], launch_t=f[0], landing_t=f[0] + f[1],
                                               launch_x=f[2], landing_x=f[3]) for f in flights])
    if len(flights) < 6 or len(flights) < 0.65 * len(ids):
        result.reason = "Too few flights were observed through launch and landing."
        return result

    times, durations, starts, ends, errors = np.asarray([f[:5] for f in flights]).T
    # Infer left and right from launch positions; a juggler can stand off
    # center. Leave near-midline endpoints unresolved at the fit's noise scale.
    left, right = np.quantile(starts, [0.2, 0.8])
    middle = (left + right) / 2
    margin = max(0.002, 2 * np.median(errors), 0.10 * (right - left))
    result.midpoint_x, result.side_margin_x = float(middle), float(margin)
    launch_side, land_side = starts - middle, ends - middle
    clear = (np.abs(launch_side) > margin) & (np.abs(land_side) > margin)
    crosses = launch_side * land_side < 0
    result.crossing = int(np.sum(clear & crosses))
    result.same_side = int(np.sum(clear & ~crosses))

    for flight, is_clear, crosses_side in zip(result.flights, clear, crosses):
        flight.geometry = ("crossing" if crosses_side else "same-side") if is_clear else "unresolved"

    gaps = np.diff(times)
    beat = float(np.median(gaps))
    if beat <= 0:
        result.reason = "The launches have no distinct alternating beat."
        return result
    result.beat_s = beat
    regular = (gaps >= 0.65 * beat) & (gaps <= 1.35 * beat)
    # Landing sides are often separated even when the hands launch close
    # to the center. Only use successive flights that land in launch order.
    alternating = ((land_side[:-1] * land_side[1:] < 0) & (np.diff(times + durations) > 0)
                   & (np.abs(land_side[:-1]) > margin) & (np.abs(land_side[1:]) > margin))
    low, high = np.quantile(durations, [0.1, 0.9])
    result.adjacent_pairs = len(gaps)
    result.regular_launch_pairs = int(np.sum(regular))
    result.alternating_landing_pairs = int(np.sum(alternating))
    result.overlapping_pairs = int(np.sum(durations[:-1] > gaps))
    result.duration_ratio = float(high / low)
    if np.mean(regular) < 0.8:
        result.reason = "The launch rhythm is irregular."
    elif np.mean(alternating) < 0.8:
        result.reason = "Landing sides do not alternate clearly in launch order."
    elif high > 1.35 * low:
        result.reason = "The observed flight durations vary too much."
    elif np.mean(durations[:-1] > gaps) < 0.8:
        result.reason = "Too few successive flights overlap."
    elif result.crossing >= 0.8 * len(flights):
        result.family = "cascade-like"
        result.reason = "Regular alternating throws cross to the opposite side."
    elif result.same_side >= 0.8 * len(flights):
        result.family = "asynchronous fountain-like"
        result.reason = "Regular alternating throws return to their launch side."
    else:
        result.family = "alternating landings"
        result.reason = "Landings alternate regularly. The launch-to-landing pattern is unclear."
    return result


def recognize_patterns(session: SessionResult, *, timeline: bool = False,
                       ball_count: bool = False,
                       window_seconds: float | None = None) -> list[RunPattern]:
    if window_seconds is not None and (not isfinite(window_seconds) or window_seconds <= 0):
        raise ValueError("window seconds must be finite and positive")
    arcs = {arc.id: arc for arc in session.arcs}
    results = []
    for number, run in enumerate(session.runs, 1):
        hand_y = run_hand_line(run, session.hand_line_y)
        result = _decorate(_run_pattern(number, run, arcs, hand_y), run, timeline, ball_count)
        if window_seconds is not None:
            model = ((WindowedRunPatternTimelineBallCount if ball_count else WindowedRunPatternTimeline)
                     if timeline else
                     (WindowedRunPatternBallCount if ball_count else WindowedRunPattern))
            result = model(**result.model_dump(), window_review=_window_review(
                number, run, arcs, hand_y, window_seconds, timeline, ball_count))
        results.append(result)
    return results
