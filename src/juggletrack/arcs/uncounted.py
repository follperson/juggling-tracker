"""Stretches of a recording with throws that the count does not show.

One gravity and one hand height serve the whole recording. Where a streak shows
others, for example after the camera moved, they throw its flights away.
"""
from __future__ import annotations

import math
from itertools import pairwise

import numpy as np

from juggletrack.arcs.extract import _GRAVITY_BAND, _shared_gravity
from juggletrack.events.catches import derive_events, landing_catches
from juggletrack.events.handline import estimate_hand_line
from juggletrack.types import Arc, PartStreak, Run, SessionResult, UncountedPart

# Someone who moves the camera or walks to another place needs at least this long.
_PAUSE_S = 2.5
# Balls carried in the hands also give fits, but few that agree on gravity. A throw
# has this many others with its gravity that start less than a pause away from it.
_COMPANY = 3
# Balls shown to the camera while talking can look like fewer throws than these.
_MIN_THROWS = 6
# The ends of a few flights do not place the hands exactly. Values shared by streaks
# from one place can cost a stretch this share of its catches, and one in any case.
_MAX_MISSING = .05
# A part to count alone begins and ends this far from its streak. Less than half a
# pause, so that it does not reach the next one.
_MARGIN_S = 1.
# Two counts of one streak share at least this much of the shorter one.
_SAME_STREAK = .8


def _throws(flights: list[Arc]) -> list[Arc]:
    """The flights with enough others of their gravity nearby."""
    flights = sorted(flights, key=lambda a: a.t_start)
    start = np.array([a.t_start for a in flights])
    gravity = np.array([a.ay for a in flights])
    first = np.searchsorted(start, start - _PAUSE_S)
    last = np.searchsorted(start, start + _PAUSE_S, side="right")
    return [
        arc for arc, lo, hi in zip(flights, first, last)
        # The flight itself is among those that agree.
        if np.count_nonzero(np.abs(gravity[lo:hi] - arc.ay) <= _GRAVITY_BAND * arc.ay) > _COMPANY
    ]


def _with_gravity(arcs: list[Arc], gravity: float) -> list[Arc]:
    return [a for a in arcs if abs(a.ay - gravity) <= _GRAVITY_BAND * gravity]


def _catches(arcs: list[Arc], hand_line: float) -> int:
    return len(derive_events(arcs, hand_line)[1])


def clearly_more(most: int, shown: int) -> bool:
    return most - shown > max(1, _MAX_MISSING * most)


def _meet(a: Run | PartStreak | UncountedPart, b: Run | PartStreak | UncountedPart) -> bool:
    return a.start_t < b.end_t and a.end_t > b.start_t


def _same_streak(a: Run | PartStreak, b: Run | PartStreak) -> bool:
    """Whether two counts show the same streak. Neighbours can touch for a moment."""
    shared = min(a.end_t, b.end_t) - max(a.start_t, b.start_t)
    return shared >= _SAME_STREAK * min(a.end_t - a.start_t, b.end_t - b.start_t)


def shown_catches(part: UncountedPart, runs: list[Run]) -> int:
    """The catches that ``runs`` show in this part."""
    return sum(run.catches for run in runs if _meet(run, part))


def lacks_catches(part: UncountedPart, runs: list[Run]) -> bool:
    """Whether ``runs`` show clearly fewer catches than this part does alone."""
    return clearly_more(part.catches, shown_catches(part, runs))


def missing_streaks(part: UncountedPart, runs: list[Run]) -> list[PartStreak]:
    """The streaks of this part of which ``runs`` show no catch."""
    return [s for s in part.streaks
            if s.catches and not any(run.catches and _same_streak(run, s) for run in runs)]


def hidden_streaks(part: UncountedPart, runs: list[Run | PartStreak]) -> list[Run | PartStreak]:
    """The streaks of ``runs`` that lose catches when this part is counted alone.

    Two streaks from different distances in quick succession are one part, and the
    gravity of the one hides the other.
    """
    return [run for run in runs if run.catches and _meet(run, part)
            and not any(_same_streak(s, run) and s.catches >= run.catches for s in part.streaks)]


def around_missing(part: UncountedPart, runs: list[Run]) -> tuple[float, float] | None:
    """Start and end of a shorter part with only the missing streaks, None without any."""
    missing = missing_streaks(part, runs)
    if not missing:
        return None
    return (max(part.start_t, round(missing[0].start_t - _MARGIN_S, 1)),
            min(part.end_t, round(missing[-1].end_t + _MARGIN_S, 1)))


def _between_pauses(throws: list[Arc], result: SessionResult) -> list[tuple[float, float]]:
    """Start and end of each stretch with throws or a counted run, a pause apart."""
    arcs = {a.id: a for a in result.arcs}
    spans = [(a.t_start, a.t_end) for a in throws]
    for run in result.runs:
        flights = [arcs[i] for i in run.arc_ids]
        spans.append((min(a.t_start for a in flights), max(a.t_end for a in flights)))
    stretches: list[tuple[float, float]] = []
    for start, end in sorted(spans):
        if stretches and start - stretches[-1][1] < _PAUSE_S:
            stretches[-1] = (stretches[-1][0], max(stretches[-1][1], end))
        else:
            stretches.append((start, end))
    return stretches


def uncounted_stretches(flights: list[Arc], result: SessionResult) -> list[tuple[float, float]]:
    """Start and end of each part that seems to lack catches because of the shared values.

    ``flights`` are the fits before the gravity check, which can leave out all
    those of a streak.
    """
    throws = _throws(flights)
    stretches = _between_pauses(throws, result)
    if len(stretches) < 2:
        return []
    gravity = _shared_gravity([a.ay for a in flights])
    caught = [c.t for c in landing_catches(result)]
    pauses = [(a[1] + b[0]) / 2 for a, b in pairwise(stretches)]
    uncounted = []
    for (first, last), (start, end) in zip(pairwise([-math.inf, *pauses, math.inf]), stretches):
        here = [a for a in throws if start <= a.t_start <= end]
        own = _with_gravity(here, _shared_gravity([a.ay for a in here])) if here else []
        if len(own) < _MIN_THROWS:
            continue
        # The first fits can be worse than the count, so a low count alone is no sign.
        possible = _catches(_with_gravity(here, gravity), result.hand_line_y)
        counted = sum(first <= t < last for t in caught)
        most = _catches(own, estimate_hand_line(own))
        if clearly_more(most, max(counted, possible)):
            uncounted.append((round(max(start - _MARGIN_S, 0.), 1), round(end + _MARGIN_S, 1)))
    return uncounted
