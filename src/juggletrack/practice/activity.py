"""Owned flight evidence, separate from a run's reported stop or drop boundary."""
from __future__ import annotations

from pydantic import BaseModel

from juggletrack.events.catches import derive_events
from juggletrack.events.runs import flight_span_end
from juggletrack.types import SessionResult, run_hand_line


class RunActivity(BaseModel):
    run_number: int
    reported_end_t: float
    last_owned_landing_t: float | None = None
    last_owned_catch_t: float | None = None
    catches_after_end: int = 0
    launches_after_end: int = 0


def run_activity(session: SessionResult) -> list[RunActivity]:
    """Describe the evidence a run owns without changing its end or counts.

    A genuine drop may leave other balls in flight, so later owned catches
    do not establish that the pattern survived. Even later launches can be
    two-ball juggling after losing the third ball. The landing span is the
    fitted hand-line crossing, which can be extrapolated; the catch span
    includes only witnessed receptions accepted by the existing event gate.
    Use each run's hand height, including separately recovered color runs.
    """
    by_id = {arc.id: arc for arc in session.arcs}
    result = []
    for number, run in enumerate(session.runs, 1):
        arcs = [by_id[i] for i in run.arc_ids if i in by_id]
        hand_y = run_hand_line(run, session.hand_line_y)
        throws, catches = derive_events(arcs, hand_y, rules=run.event_rules)
        thrown = {event.arc_id for event in throws}
        landing_end = flight_span_end([arc for arc in arcs if arc.id in thrown], hand_y)
        result.append(RunActivity(
            run_number=number, reported_end_t=run.end_t,
            last_owned_landing_t=landing_end,
            last_owned_catch_t=max((event.t for event in catches), default=None),
            catches_after_end=sum(event.t > run.end_t + 1e-8 for event in catches),
            launches_after_end=sum(event.t > run.end_t + 1e-8 for event in throws),
        ))
    return result
