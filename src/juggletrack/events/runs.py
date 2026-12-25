"""Run segmentation: chain event-bearing arcs, score with periodicity (spec §4)."""
from __future__ import annotations

import numpy as np

from juggletrack.events import EVENT_RULES
from juggletrack.events.catches import hand_line_crossings
from juggletrack.events.periodicity import periodicity_score
from juggletrack.types import Arc, CatchEvent, Run, ThrowEvent


# Throws less than this many seconds apart are one moment: both hands throw together.
# Hands that alternate unevenly have such gaps too, and then those do not count either.
TOGETHER = 0.07


def _throw_gaps(times: list[float], together: float) -> np.ndarray:
    """Times between throws, where balls thrown together count as one throw."""
    gaps = np.diff(sorted(times))
    return gaps[gaps >= together]


def estimate_period(
    throws: list[ThrowEvent], default: float = 0.5, together: float = TOGETHER,
) -> float:
    times = sorted(e.t for e in throws)
    gaps = _throw_gaps(times, together)
    if len(gaps) >= 2:
        return float(np.median(gaps))
    # Two balls together and a third one after a long wait: the default would
    # split them, and two throws are too few for a run.
    return max(default, float(np.median(np.diff(times)))) if len(times) >= 3 else default


def arc_landing_t(arc: Arc, hand_line: float) -> float:
    """Fitted falling hand-line crossing, or observation end when unavailable."""
    crossings = hand_line_crossings(arc, hand_line)
    return crossings[1] if crossings else arc.t_end


def flight_span_end(arcs: list[Arc], hand_line: float) -> float | None:
    """Latest fitted landing owned by a group, independent of drop decisions.

    This can be extrapolated beyond observation. It is neither a witnessed
    catch nor proof that juggling continued without a drop.
    """
    return max((arc_landing_t(arc, hand_line) for arc in arcs), default=None)


def segment_runs(
    arcs: list[Arc],
    throws: list[ThrowEvent],
    catches: list[CatchEvent],
    hand_line: float,
    *,
    gap_factor: float = 1.3,
    min_arcs: int = 3,
    default_period: float = 0.5,
    together: float = TOGETHER,
) -> list[Run]:
    throw_arc_ids = {e.arc_id for e in throws}
    juggling_arcs = sorted((a for a in arcs if a.id in throw_arc_ids), key=lambda a: a.t_start)
    if not juggling_arcs:
        return []
    period = estimate_period(throws, default_period, together)

    groups: list[list[Arc]] = [[juggling_arcs[0]]]
    cur_end = arc_landing_t(juggling_arcs[0], hand_line)
    for a in juggling_arcs[1:]:
        if a.t_start > cur_end + gap_factor * period:
            groups.append([a])
            cur_end = arc_landing_t(a, hand_line)
        else:
            groups[-1].append(a)
            cur_end = max(cur_end, arc_landing_t(a, hand_line))

    runs: list[Run] = []
    for group in groups:
        if len(group) < min_arcs:
            continue
        ids = {a.id for a in group}
        run_throws = sorted(e.t for e in throws if e.arc_id in ids)
        run_catches = [e for e in catches if e.arc_id in ids]
        start_t = run_throws[0]
        end_t = flight_span_end(group, hand_line)
        assert end_t is not None  # groups are nonempty
        gaps = _throw_gaps(run_throws, together)
        p = float(np.median(gaps)) if len(run_throws) >= 3 and len(gaps) else None
        # Score periodicity over the arcs' OWN span (min t_start .. max
        # arc-end), not [start_t, end_t]: detect_drops later moves end_t to
        # the run's first drop, which can land mid-group -- throws the
        # juggler made before noticing the drop, or after picking the
        # pattern back up, are still in this group but fall after that
        # end_t -- scoring that truncated sliver makes quality garbage
        # (measured: a real run scored 0.004 there vs 0.351 over its own arc
        # span). Lag band is adaptive to the run's
        # own period when known -- [max(0.1, 0.5p), 1.5p] -- because a fixed
        # band tuned to one framing can sit wholly outside another framing's
        # true period (Meschke ground truth: period 1.19-2.89s, outside the
        # fixed default (0.2, 1.2)); falls back to that fixed default only
        # when the run has too few throws for its own period estimate.
        # The hand-line crossing, not the raw `a.t_end`: a
        # real detection stream can keep tracking an arc past its own
        # analytic flight end (e.g. an uncaught ball still visible falling
        # toward the floor), and that extra tail is not part of "the arc's
        # own [flight] span" this comment means to bound the window by.
        arc_span = (min(a.t_start for a in group), end_t)
        lag_range = (max(0.1, 0.5 * p), 1.5 * p) if p else (0.2, 1.2)
        score, _ = periodicity_score(group, *arc_span, lag_range=lag_range)
        # periodicity_score returns None when the window can't be judged at
        # all (too short to search any lag in the band) -- distinct from a
        # judged score of 0.0. Run.quality is a plain float, so "can't
        # judge" collapses to 0.0 here; callers cannot distinguish the two
        # from quality alone (0.0 means "unjudgeable OR judged-and-flat").
        quality = score if score is not None else 0.0
        runs.append(Run(
            start_t=start_t, end_t=end_t,
            catches=len(run_catches), throws=len(run_throws),
            arc_ids=sorted(ids), end_reason="stop", period_s=p, quality=quality,
            event_rules=EVENT_RULES,
        ))
    return runs
