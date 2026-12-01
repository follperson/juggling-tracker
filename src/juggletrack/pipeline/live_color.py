"""Opt-in causal color cohorts, isolated from the primary realtime fitter.

A cohort is emitted only after its last observed flight has passed the normal
freeze horizon. Every cohort passes the offline color-run physical verifier;
consumed time intervals prevent successive windows from recycling its evidence.
"""
from __future__ import annotations

from collections import defaultdict, deque
from itertools import combinations
from math import isfinite

from pydantic import Field

from juggletrack.analyze import analyze_detections
from juggletrack.arcs.extract import assign_detections
from juggletrack.pipeline.realtime import RealtimeState
from juggletrack.pipeline.attached_support import AttachedSupportCache
from juggletrack.detect.registered import (
    _components, _confirm, _hue_distance, _merge_profile_candidates,
)
from juggletrack.events.catches import reported_catches
from juggletrack.pipeline.color_recovery import add_color_runs, uncovered_intervals
from juggletrack.types import ColorRecoveredRun


def _overlapping_airborne_props(flights, points, hand, tolerance):
    """Require distinct airborne components on at least two shared source frames.

    A repeatedly lifted single prop can trace plausible alternating parabolas.
    Distinct fits must own simultaneous spatially separated image observations.
    """
    airborne = [p for p in points if p.y < hand - tolerance]
    assigned = assign_detections(airborne, flights, resid_tol=tolerance, time_margin=0.)
    frames = defaultdict(list)
    for point, arc_id in zip(airborne, assigned):
        if arc_id >= 0:
            frames[point.frame_idx].append((arc_id, point))
    seen = {}
    for frame, observations in frames.items():
        for (a, p), (b, q) in combinations(observations, 2):
            if a == b or (abs(p.x-q.x) <= max(2*tolerance, (p.w+q.w)/2)
                          and abs(p.y-q.y) <= max(2*tolerance, (p.h+q.h)/2)):
                continue
            key = tuple(sorted((a, b)))
            if seen.setdefault(key, frame) != frame:
                return True
    return False


class LiveColorState(RealtimeState):
    primary_catches_total: int = 0
    supplemental_catches_total: int = 0
    supplemental_cohorts_completed: int = 0
    suppressed_primary_catches_total: int = 0
    supplemental_cohort_history: list[int] = Field(default_factory=list)
    attached_support_withheld_catches_total: int = 0
    attached_support_peak_array_bytes: int = 0
    attached_support_shortage_frames: int = 0
    attached_support_budget_withheld_catches_total: int = 0
    attached_support_inconclusive_catches_total: int = 0


class LiveColorRecovery:
    def __init__(self, profiles, config, *, after: float = 0.):
        if not isfinite(after) or after < 0:
            raise ValueError("live recovery activation must be finite and nonnegative")
        self.after = after
        self.preview = None
        self.last_index = None
        self.cohort_history = deque(maxlen=5)
        self.profiles = list(dict.fromkeys(profiles))
        if not self.profiles:
            raise ValueError("live color recovery requires enrolled profiles")
        self.cfg = config
        self.previous = None
        self.window = deque()
        self.shape = None
        self.colors = []
        self.primary = []
        self.consumed = []
        self.frames = 0
        self.catches = 0
        self.runs = 0
        self.issued = []
        self.primary_events = []
        self.suppressed_primary = 0
        self.support = AttachedSupportCache(self.profiles, window_s=min(8., self.cfg.window_s),
                                            tolerance=self.cfg.analyze.resid_tol)
        self.support_withheld = 0
        self.support_budget_withheld = 0
        self.support_inconclusive = 0
        self.overlapping = {(i, j) for i, a in enumerate(self.profiles)
                            for j, b in enumerate(self.profiles) if i != j
                            and _hue_distance(a.hue, b.hue) <= a.hue_halfwidth+b.hue_halfwidth}

    def snapshot(self, state):
        return LiveColorState(**{
            **state.model_dump(),
            "primary_catches_total": state.catches_total,
            "catches_total": state.catches_total+self.catches-self.suppressed_primary,
            # Every issued color event stays in the confirmation ledger. Later
            # primary rediscoveries are overlap exclusions, not negative color events.
            "supplemental_catches_total": self.catches,
            "suppressed_primary_catches_total": self.suppressed_primary,
            "supplemental_cohort_history": list(self.cohort_history),
            "supplemental_cohorts_completed": self.runs,
            "attached_support_withheld_catches_total": self.support_withheld,
            "attached_support_peak_array_bytes": self.support.max_bytes,
            "attached_support_shortage_frames": self.support.shortage_frames,
            "attached_support_budget_withheld_catches_total": self.support_budget_withheld,
            "attached_support_inconclusive_catches_total": self.support_inconclusive,
        })

    def primary_confirmation(self, event, arc):
        self.primary_events.append((event, arc))
        if any(self._same_flight(event, arc, old, fit) for old, fit in self.issued):
            self.suppressed_primary += 1
            return False
        return True

    def _same_flight(self, event, arc, old, fit):
        if abs(event.t-old.t) <= self.cfg.event_match_tol and abs(event.x-old.x) <= .1:
            return True
        apex = arc.apex_t()
        other = fit.apex_t()
        return (abs(apex-other) <= .1 and abs(arc.apex_y()-fit.apex_y()) <= .03
                and abs(arc.x_at(apex)-fit.x_at(other)) <= .03
                and abs(event.x-old.x) <= .1)

    def _emit(self, candidates):
        self.colors.extend(_merge_profile_candidates(
            candidates, self.shape[1], self.shape[0], .75, self.overlapping))

    def feed(self, frame, index, t, primary):
        self.last_index = index
        cut = t-self.cfg.window_s
        self.primary = [d for d in self.primary if d.t >= cut]
        self.primary.extend(primary)
        self.consumed = [(a, b) for a, b in self.consumed if b >= cut]
        self.issued = [(c, a) for c, a in self.issued if c.t >= cut-1.]
        self.primary_events = [(c, a) for c, a in self.primary_events if c.t >= cut-1.]
        if t <= self.after:
            return []
        if self.shape is not None and self.shape != frame.shape:
            raise ValueError("live color frame geometry must remain fixed")
        self.shape = frame.shape
        current, self.previous = _components(frame, self.previous, self.profiles, index, t)
        self.support.feed(frame, index, t, [c.detection for c in current])
        self.window.append(current)
        if len(self.window) == 3:
            _confirm(self.window, frame.shape[1], frame.shape[0])
            self._emit(self.window.popleft())
        cut = t-self.cfg.window_s
        self.colors = [d for d in self.colors if d.t >= cut]
        self.frames += 1
        if self.frames % self.cfg.cadence_frames:
            return []
        return self._analyze(t, final=False)

    def finalize(self, t):
        if t <= self.after:
            return []
        for candidates in self.window:
            self._emit(candidates)
        self.window.clear()
        return self._analyze(t, final=True)

    def _analyze(self, t, *, final):
        if not self.colors:
            if self.preview is not None:
                self.preview.observe([], self.support, t, self.last_index, self.cfg.window_s, final=final)
            return []
        base = analyze_detections(self.primary, self.cfg.analyze, recover_merged_flights=False)
        gaps = uncovered_intervals(base, t+1e-6)
        # Cut away already committed source intervals before fitting. In
        # particular a truncated tail cannot become an independent new cohort.
        for start, end in self.consumed:
            gaps = [(a, b) for lo, hi in gaps
                    for a, b in ((lo, min(hi, start)), (max(lo, end), hi)) if b-a >= 1.]
        result = add_color_runs(base, self.colors, gaps, self.cfg.analyze)
        arcs = {a.id: a for a in result.arcs}
        accepted = []
        preview_flights = []
        for run in result.runs:
            if not isinstance(run, ColorRecoveredRun):
                continue
            flights = [arcs[i] for i in run.arc_ids]
            lo = min(run.start_t, min(a.t_start for a in flights))
            hi = max(run.end_t, max(a.t_end for a in flights))
            # Same left-edge protection as realtime, plus wait for a closed
            # cohort. EOF changes the horizon, never the physical verifier.
            if lo < max(0., t-self.cfg.window_s+self.cfg.edge_pad):
                continue
            open_cohort = not final and hi > t-self.cfg.freeze_s
            if open_cohort and self.preview is None:
                continue
            if any(lo <= b and a <= hi for a, b in self.consumed):
                continue
            events = [c for c in reported_catches(result) if c.arc_id in run.arc_ids]
            if any(self._same_flight(event, arcs[event.arc_id], old, fit)
                   for event in events for old, fit in self.primary_events):
                continue
            if open_cohort:
                if _overlapping_airborne_props(flights, self.colors, run.hand_line_y, self.cfg.analyze.resid_tol):
                    preview_flights.extend((c, arcs[c.arc_id]) for c in events)
                continue
            support = {c.arc_id: self.support.evaluate(arcs[c.arc_id]) for c in events}
            if not _overlapping_airborne_props(flights, self.colors, run.hand_line_y, self.cfg.analyze.resid_tol):
                continue
            self.consumed.append((lo, hi))
            budget_shortage = any(row["budget_shortage_pairs"] for row in support.values())
            if budget_shortage:
                kept = []  # Insufficient retained pixels abstain the whole cohort.
                self.support_budget_withheld += len(events)
            else:
                kept = [event for event in events if not support[event.arc_id]["veto"]
                        and not support[event.arc_id]["inconclusive"]]
                self.support_inconclusive += sum(row["inconclusive"] for row in support.values())
            self.support_withheld += len(events)-len(kept)
            if not kept:
                continue
            self.runs += 1
            self.cohort_history.append(len(kept))
            for event in kept:
                accepted.append((event, arcs[event.arc_id], run.hand_line_y))
                self.issued.append((event, arcs[event.arc_id]))
        if self.preview is not None:
            for event, flight, _ in accepted:
                self.preview.confirm(event, flight, t, self.last_index, "color",
                                     phase="finalize" if final else "feed")
            self.preview.observe(preview_flights, self.support, t, self.last_index, self.cfg.window_s,
                                 final=final)
        self.catches += len(accepted)
        return accepted
