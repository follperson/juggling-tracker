"""Provisional cues for repeatedly observed color flights in an open cohort."""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot

from juggletrack.analyze import AnalyzeConfig
from juggletrack.pipeline.profile_flights import _same_flight as same_observed_flight
from juggletrack.types import Arc, CatchEvent


def _same_apex(first: Arc, second: Arc) -> bool:
    t1, t2 = first.apex_t(), second.apex_t()
    return (first.bx * second.bx > 0 and abs(t1 - t2) <= .09 and
            hypot(first.x_at(t1) - second.x_at(t2), first.apex_y() - second.apex_y()) <= .035)


@dataclass(eq=False)
class _Cue:
    event: CatchEvent
    flight: Arc
    row: dict


class ColorCatchPreview:
    """Keep tentative notifications separate from confirmed totals and fit caches."""

    def __init__(self, *, record: bool, config: AnalyzeConfig | None = None):
        self.config = config or AnalyzeConfig()
        self.records = [] if record else None
        self.recent: list[_Cue] = []
        self.previous: set[tuple] = set()

    @property
    def pending(self):
        return sum(c.row["status"] == "pending" for c in self.recent)

    def confirm(self, event, flight, t, frame, source, *, phase="feed"):
        matches = [c for c in self.recent if _same_apex(c.flight, flight)
                   and (abs(c.event.t - event.t) <= .15
                        or same_observed_flight(c.flight, flight, self.config))]
        if len(matches) != 1:
            return
        row = matches[0].row
        if row["status"] == "retracted":
            row.update(status="confirmed_after_retraction", withdrawn_t=row["resolved_t"],
                       withdrawn_frame=row["resolved_frame"])
        elif row["status"] == "pending":
            row["status"] = "confirmed"
        else:
            return
        row.update(resolved_t=t, resolved_frame=frame, resolution_source=source, resolution_phase=phase,
                   confirmed_event_t=event.t, confirmed_fit=flight.model_dump())

    def observe(self, observations, support, t, frame, window_s, *, final):
        now = set()
        present = set()
        for event, arc in observations:
            if final or t - max(arc.t_end, event.t) < .30:
                continue
            # Window-local arc IDs can change even when the fitted points agree.
            key = tuple(arc.model_dump(exclude={"id"}).values())
            now.add(key)
            found = [cue for cue in self.recent
                     if _same_apex(cue.flight, arc) and abs(cue.event.t - event.t) <= .15]
            pending = [cue for cue in found if cue.row["status"] == "pending"]
            if found and not pending:
                continue
            if not found and key not in self.previous:
                continue
            witness = support.evaluate(arc, record=False)
            if witness["veto"] or witness["inconclusive"] or witness["budget_shortage_pairs"]:
                continue
            if pending:
                present.update(pending)
                continue
            row = dict(estimated_event_t=event.t, x=event.x, issued_t=t, issued_frame=frame,
                       fit=arc.model_dump(), status="pending")
            cue = _Cue(event, arc, row)
            self.recent.append(cue)
            present.add(cue)
            if self.records is not None:
                self.records.append(row)
        for cue in self.recent:
            if cue.row["status"] == "pending" and cue not in present:
                cue.row.update(status="expired" if final else "retracted", resolved_t=t,
                               resolved_frame=frame, resolution_phase="finalize" if final else "feed")
        self.recent = [c for c in self.recent if c.event.t >= t - window_s - 1.]
        self.previous = now
