"""Three-signal drop detection (spec §4 — no prior art; first-principles design)."""
from __future__ import annotations

from dataclasses import dataclass

from juggletrack.events import FLOOR_MARGIN
from juggletrack.events.catches import hand_line_crossings
from juggletrack.types import Arc, DropEvent, Run


@dataclass(frozen=True)
class DropCandidateDiagnostic:
    """Opt-in fitted-arc evidence, not a physical drop or catch label.

    A global continuation can belong to another ball, and a low fitted
    endpoint can be a retained ball. Neither establishes prop contact.
    """

    run_index: int
    arc_id: int
    miss_t: float
    endpoint_y: float
    floor_threshold_y: float
    terminal_vy: float
    collapse_window_end_t: float
    run_continuation_ids: tuple[int, ...]
    global_continuation_ids: tuple[int, ...]
    signals: tuple[str, ...]
    emitted: bool


def is_floor_bound(arc: Arc, hand_line: float, *, floor_margin: float = FLOOR_MARGIN) -> bool:
    """True if `arc` ends past the floor margin below the hand line.

    y is normalized image coordinates: larger y = lower in frame. An arc
    that ends at or above `hand_line + floor_margin` terminated near the
    hands (caught, or at least not evidence of a floor-ward miss). One that
    ends below that threshold kept descending toward the floor -- the shape
    a real drop leaves, as opposed to an arc that's merely unwitnessed past
    that point (extraction miss, occlusion) while still airborne.
    """
    return arc.y_at(arc.t_end) > hand_line + floor_margin


def detect_drops(
    arcs: list[Arc],
    runs: list[Run],
    hand_line: float,
    *,
    floor_margin: float = FLOOR_MARGIN,
    bounce_window: float = 0.6,
    bounce_x_tol: float = 0.10,
    collapse_factor: float = 1.5,
    diagnostics: list[DropCandidateDiagnostic] | None = None,
) -> tuple[list[DropEvent], list[Run]]:
    """Classify fitted arcs; optionally append evidence without altering decisions.

    ``diagnostics`` includes every floor-bound candidate, even those with
    too few signals to emit. It appends to the caller's list. Global
    continuation is diagnostic only: another ball can fly after a true miss.
    """
    drops: list[DropEvent] = []
    by_id = {a.id: a for a in arcs}

    for run_index, run in enumerate(runs):
        period = run.period_s or 0.5
        run_arcs = [by_id[i] for i in run.arc_ids if i in by_id]
        # Bounce candidates only need to be considered within this run's own
        # span (padded generously on both sides for slack in boundary
        # estimates): a bounce, by definition, follows shortly after a
        # candidate that itself belongs to this run. Scanning the full
        # global arc list here instead is unnecessary and, for long
        # sessions with many runs, wastefully quadratic.
        bounce_candidates = [
            b for b in arcs
            if run.start_t - 1.0 <= b.t_start <= run.end_t + bounce_window + 1.0
        ]
        for cand in run_arcs:
            if not is_floor_bound(cand, hand_line, floor_margin=floor_margin):
                continue  # ended near the hands: caught, not dropped

            signals = []
            if cand.vy_at(cand.t_end) > 0:
                signals.append("floor_descent")

            for b in bounce_candidates:
                if b.id == cand.id:
                    continue
                starts_after = 0.0 < b.t_start - cand.t_end < bounce_window
                near_x = abs(b.x_at(b.t_start) - cand.x_at(cand.t_end)) < bounce_x_tol
                stays_low = b.apex_y() > hand_line
                if starts_after and near_x and stays_low:
                    signals.append("bounce")
                    break

            crossings = hand_line_crossings(cand, hand_line)
            miss_t = crossings[1] if crossings else cand.t_end
            # "Continued" here means a *new* throw was made after the miss —
            # i.e. the juggler kept the pattern going. Arcs already in flight
            # from before the miss (thrown pre-drop, landing shortly after
            # due to reaction latency) don't count: they're artifacts of the
            # drop itself, not evidence the pattern survived it.
            pattern_continued = any(
                a.id != cand.id and miss_t < a.t_start <= miss_t + collapse_factor * period
                for a in run_arcs
            )
            if not pattern_continued:
                signals.append("periodicity_collapse")

            if diagnostics is not None:
                window_end = miss_t + collapse_factor * period
                diagnostics.append(DropCandidateDiagnostic(
                    run_index=run_index,
                    arc_id=cand.id,
                    miss_t=miss_t,
                    endpoint_y=cand.y_at(cand.t_end),
                    floor_threshold_y=hand_line + floor_margin,
                    terminal_vy=cand.vy_at(cand.t_end),
                    collapse_window_end_t=window_end,
                    run_continuation_ids=tuple(
                        a.id for a in run_arcs
                        if a.id != cand.id and miss_t < a.t_start <= window_end
                    ),
                    global_continuation_ids=tuple(
                        a.id for a in arcs
                        if a.id != cand.id and miss_t < a.t_start <= window_end
                    ),
                    signals=tuple(signals),
                    emitted=len(signals) >= 2,
                ))

            if len(signals) >= 2:
                drops.append(DropEvent(
                    t=miss_t, x=cand.x_at(miss_t), arc_id=cand.id, signals=signals,
                ))

    drops.sort(key=lambda d: d.t)
    updated: list[Run] = []
    for run in runs:
        # Only a confirmed drop ends a run: a low catch the juggler recovers
        # from also leaves a floor-bound arc, but it is not a drop.
        ids = set(run.arc_ids)
        first = next((d for d in drops if d.arc_id in ids), None)
        updated.append(
            run if first is None
            else run.model_copy(update={"end_t": first.t, "end_reason": "drop"})
        )
    return drops, updated
