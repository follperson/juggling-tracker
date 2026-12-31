"""How even the throws of each streak were, read from a finished result.

Every measure uses the tops of the throws. The top is the best observed part of
a flight. The height of a throw above the hands is left out, because the hand
line follows the ends of the flights, and those depend on how much of each
flight the detector saw.

A ball falls with 9.81 m/s², so the fitted gravity tells how many meters the
picture shows at the balls. That holds for a camera that stands still and a
recording that plays at real speed.
"""
from __future__ import annotations

import numpy as np

from juggletrack.practice.patterns import RunPattern, recognize_patterns
from juggletrack.types import Arc, Run, SessionResult, StreakStats

_GRAVITY = 9.81
# Fewer throws than this say little about a streak.
_MIN_THROWS = 12
# Share of the gaps between tops that must be one beat. Below it too many
# throws are missing to tell how long a beat is.
_MIN_STEADY = 0.8
# Share of the throws in the first and in the last third that must be found.
# High throws are missed most, so a gap there can hide a climb.
_MIN_THIRD_SEEN = 0.75
# Neighboring pairs of throws that each of these thirds needs for a climb. One wild
# throw changes two of them.
_MIN_LEVELS = 5
# Real-time recordings showed 1.2 to 5.5 m at the balls. In slow motion the balls
# fall slower, which reads as a taller picture: 8.7 m or more in the clips seen.
_MAX_PICTURE_M = 7.0
# A juggler who walks changes the scale at the balls, and that moves the tops by
# the change times their distance from the camera's eye level. In picture heights,
# these distances and the 8 cm below covered every simulated walk with a camera
# tilted up to 32 degrees. The first is that of a phone on the floor.
_TOPS_ABOVE_EYE_LEVEL = 1.4
_TOPS_BELOW_EYE_LEVEL = 0.7
# Neighboring throws to opposite sides that a side difference needs.
_MIN_PAIRS = 10
# Share of the neighboring throws with clear sides that must go to opposite sides,
# and of the throws two beats apart that must go to one side. Filmed cascades had at
# least 0.84 and 0.82. In 423 they are 0.5 and 0: the 2 is held and leaves no flight.
_MIN_TURNS = 0.7
# Two detectors on the same stretch of juggling disagree by up to 6 cm.
_MIN_MARGIN_CM = 8.0


def _beats(tops: np.ndarray) -> np.ndarray:
    """Beats in each gap between successive tops.

    A gap counts against its neighbors, so the beat may get slower during the
    streak. A missed throw makes a gap of two beats, and a false flight splits
    one beat into gaps of which one rounds to zero. The 40th percentile is still
    one beat where every other gap is two.
    """
    gaps = np.diff(tops)
    local = np.array([np.quantile(gaps[max(0, i - 5):i + 6], 0.4) for i in range(len(gaps))])
    return np.round(gaps / np.maximum(local, 1e-6)).astype(int)


def _margin(change: float, first: float, second: float) -> float:
    """Smallest difference between two groups of throws that is hardly chance.

    ``change`` is the median step between two throws to one side, 0.95 standard
    deviations of one throw. A median of n throws is off by 1.25 standard deviations over the
    root of n, and 2.5 times that error is the margin.
    """
    return max(_MIN_MARGIN_CM, 3.3 * change * float(np.sqrt(1 / first + 1 / second)))


def _middle(values: np.ndarray) -> float:
    """Mean without the highest and the lowest quarter, rounded up.

    Where two heights are about equally common, a median jumps from one to the
    other, however many throws there are.
    """
    cut = (len(values) + 3) // 4
    return float(np.mean(np.sort(values)[cut:len(values) - cut]))


def _landing_sides(flights: list[Arc], pattern: RunPattern) -> np.ndarray:
    """-1 for a throw that lands left of the juggler's middle, 1 for right, 0 for unclear.

    The direction of flight does not tell the side: in a fountain every ball
    stays on its own side.
    """
    if pattern.midpoint_x is None:
        return np.zeros(len(flights))
    landing = {f.arc_id: f.landing_x - pattern.midpoint_x for f in pattern.flights}
    offsets = np.array([landing.get(a.id, 0.0) for a in flights])
    return np.where(np.abs(offsets) > pattern.side_margin_x, np.sign(offsets), 0)


def _measure(run: Run, arcs: dict[int, Arc], pattern: RunPattern) -> StreakStats | None:
    """Measure one streak, or return None when too few of its throws were seen."""
    flights = sorted(
        # Two flights joined into one can have a flat fit.
        (a for i in run.arc_ids if (a := arcs.get(i)) and a.ay > 0
         and a.t_start <= a.apex_t() <= min(a.t_end, run.end_t)),
        key=Arc.apex_t,
    )
    if len(flights) < _MIN_THROWS:
        return None
    tops = np.array([a.apex_t() for a in flights])
    beats = _beats(tops)
    one = beats == 1
    if np.mean(one) < _MIN_STEADY:
        return None
    heights_m = np.array([_GRAVITY / (2 * a.ay) for a in flights])
    picture_m = float(np.median(heights_m))
    if picture_m > _MAX_PICTURE_M:
        return None

    y = np.array([-a.apex_y() for a in flights]) * picture_m * 100
    side = _landing_sides(flights, pattern)
    turns = side[1:] * side[:-1]
    opposite = one & (turns < 0)
    clear = one & (turns != 0)
    two_beats = one[1:] & one[:-1]
    returns = (side[2:] * side[:-2])[two_beats]
    take_turns = (opposite.sum() >= max(_MIN_PAIRS, _MIN_TURNS * clear.sum())
                  and np.sum(returns > 0) >= _MIN_TURNS * np.sum(returns != 0))
    # When the sides take turns, throws two beats apart go to the same side.
    steps = np.abs(y[2:] - y[:-2])[two_beats]
    change = float(np.median(steps))
    if not take_turns:
        # Those throws can be alike while each side gets high and low ones in turn.
        change = max(change, float(np.median(np.abs(np.diff(y))[one])))
    stats = StreakStats(
        run_number=pattern.run_number, throws_used=len(y), throws_expected=int(beats.sum()) + 1,
        throws_per_s=float(beats.sum() / (tops[-1] - tops[0])),
        picture_height_m=picture_m, height_change_cm=change,
    )

    beat = np.concatenate([[0], np.cumsum(beats)])
    third = beat[-1] / 3
    first, last = beat <= third, beat >= 2 * third
    # The mean of two neighbors has no side difference in it. A third with one
    # more throw to the higher side would otherwise look like a climb.
    level = (y[1:] + y[:-1]) / 2
    early, late = level[one & first[1:]], level[one & last[:-1]]
    if (min(len(np.unique(beat[first])), len(np.unique(beat[last]))) >= _MIN_THIRD_SEEN * third
            and min(len(early), len(late)) >= _MIN_LEVELS):
        climb = _middle(late) - _middle(early)
        growth = float(np.median(heights_m[last]) / np.median(heights_m[first])) - 1
        # Walking closer makes the picture show fewer meters. It moves tops above
        # the eye level up and tops below it down.
        reach = _TOPS_ABOVE_EYE_LEVEL if growth * climb < 0 else _TOPS_BELOW_EYE_LEVEL
        # In 55514 half of the steps are near zero and half are large. The upper quartile
        # sees the large ones. For ordinary scatter it is 1.7 times the median step.
        uneven = max(change, float(np.quantile(steps, 0.75)) / 1.7)
        stats.climb_cm = climb
        stats.climb_margin_cm = (_margin(uneven, len(early), len(late))
                                 + reach * abs(growth) * picture_m * 100)

    # Compare neighbors, so a climb during the streak does not look like a side.
    if take_turns:
        stats.left_minus_right_cm = float(np.median((-side[1:] * np.diff(y))[opposite]))
        stats.left_minus_right_margin_cm = _margin(change, opposite.sum() / 2, opposite.sum() / 2)
    return stats


def streak_stats(session: SessionResult) -> list[StreakStats]:
    """Measure the streaks of a finished result that have enough throws."""
    arcs = {arc.id: arc for arc in session.arcs}
    measured = (_measure(run, arcs, pattern)
                for run, pattern in zip(session.runs, recognize_patterns(session), strict=True))
    return [stats for stats in measured if stats is not None]


def describe(stats: StreakStats) -> str:
    """One line for the juggler: what stands out first, then the ordinary numbers."""
    parts = []
    climb = stats.climb_cm
    if climb is not None and abs(climb) > stats.climb_margin_cm:
        parts.append(f"{abs(climb):.0f} cm {'higher' if climb > 0 else 'lower'} at the end than at the start")
    side = stats.left_minus_right_cm
    if side is not None and abs(side) > stats.left_minus_right_margin_cm:
        parts.append(f"{abs(side):.0f} cm higher to the {'left' if side > 0 else 'right'} of the picture")
    to_each_side = "" if side is None else " to each side"
    parts.append(f"heights{to_each_side} vary by about {stats.height_change_cm:.0f} cm")
    parts.append(f"{stats.throws_per_s:.1f} throws a second")
    used, expected = stats.throws_used, stats.throws_expected
    seen = f"{used} of about {expected}" if used < expected else f"about {expected}" if used > expected else used
    return f"{', '.join(parts)} (from {seen} throws)"
