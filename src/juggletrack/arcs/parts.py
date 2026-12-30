"""Parts of one recording that need a gravity and a hand height of their own.

The camera or the juggler can move between two streaks. The picture then shows
another gravity or another hand height, and values shared by the whole
recording throw the flights of one part away.
"""
from __future__ import annotations

import numpy as np

from juggletrack.arcs.extract import _GRAVITY_BAND, _shared_gravity
from juggletrack.events.catches import derive_events
from juggletrack.events.handline import estimate_hand_line
from juggletrack.types import Arc

# Someone who moves the camera or walks to another place needs at least this long.
_PAUSE_S = 2.5
# Balls carried in the hands also give fits, but few that agree on gravity. A throw
# has this many others with its gravity that start less than a pause away from it.
_COMPANY = 3
# Fewer throws do not show a gravity or a hand height.
_MIN_THROWS = 6
# The count may lack this share of the catches that a stretch shows on its own, and
# one in any case. The ends of a few flights do not place the hands exactly.
_MAX_MISSING = .05


def _stretches(flights: list[Arc]) -> list[list[Arc]]:
    """The throws of each stretch of juggling between two pauses."""
    flights = sorted((a for a in flights if a.t_start < a.apex_t() < a.t_end), key=lambda a: a.t_start)
    start = np.array([a.t_start for a in flights])
    gravity = np.array([a.ay for a in flights])
    first = np.searchsorted(start, start - _PAUSE_S)
    last = np.searchsorted(start, start + _PAUSE_S, side="right")
    stretches: list[list[Arc]] = []
    end = -np.inf
    for arc, lo, hi in zip(flights, first, last):
        alike = np.abs(gravity[lo:hi] - arc.ay) <= _GRAVITY_BAND * arc.ay
        if np.count_nonzero(alike) <= _COMPANY:  # it is among them itself
            continue
        if arc.t_start - end >= _PAUSE_S:
            stretches.append([])
        stretches[-1].append(arc)
        end = max(end, arc.t_end)
    return stretches


def _with_gravity(arcs: list[Arc], gravity: float) -> list[Arc]:
    return [a for a in arcs if abs(a.ay - gravity) <= _GRAVITY_BAND * gravity]


def _catches(arcs: list[Arc], hand_line: float) -> int:
    return len(derive_events(arcs, hand_line)[1])


def times_between_parts(flights: list[Arc], caught: list[float]) -> list[float]:
    """Where to cut a recording so that each part can be counted with its own values.

    ``flights`` are the fits before the gravity check, which can leave out all
    those of a part. ``caught`` are the times of the catches counted with shared
    values. The list is empty unless a stretch of juggling lacks catches there, and
    lacks them because of these values.
    """
    stretches: list[list[Arc]] = []
    cuts: list[float] = []
    widest = (0.0, 0.0)
    previous: list[Arc] = []
    for arcs in _stretches(flights):
        if previous:
            pause = (max(a.t_end for a in previous), arcs[0].t_start)
            widest = max(widest, pause, key=lambda p: p[1] - p[0])
        previous = arcs
        throws = _with_gravity(arcs, _shared_gravity([a.ay for a in arcs]))
        if len(throws) < _MIN_THROWS:
            continue
        if stretches:
            cuts.append(sum(widest) / 2)
        stretches.append(throws)
        widest = (0.0, 0.0)

    if not cuts:
        return []

    together = [a for throws in stretches for a in throws]
    gravity = _shared_gravity([a.ay for a in together])
    hand_line = estimate_hand_line(_with_gravity(together, gravity))

    def lacks_catches(throws: list[Arc]) -> bool:
        first, last = throws[0].t_start, max(a.t_end for a in throws)
        counted = sum(first <= t <= last + _PAUSE_S / 2 for t in caught)
        # The first fits can be worse than the count, so a low count alone is no sign.
        possible = _catches(_with_gravity(throws, gravity), hand_line)
        own = _catches(throws, estimate_hand_line(throws))
        return own - max(counted, possible) > max(1, _MAX_MISSING * own)

    return cuts if any(lacks_catches(throws) for throws in stretches) else []
