"""Data contracts for juggletrack. Pure pydantic models — no cv2/torch imports.

Conventions: normalized [0,1] coordinates, y increases DOWNWARD, times in seconds.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, model_serializer

from juggletrack import SCHEMA_VERSION


class Detection(BaseModel):
    """One ball detection in one frame (source-agnostic: detector, simulator, or label)."""

    frame_idx: int
    t: float
    x: float
    y: float
    w: float = 0.0
    h: float = 0.0
    confidence: float = 1.0


class Arc(BaseModel):
    """A ballistic flight segment.

    y(t) = ay*dt^2 + by*dt + cy,  x(t) = bx*dt + cx,  where dt = t - t_start.
    ay ≈ g/2 > 0 in down-positive normalized units.
    """

    id: int
    t_start: float
    t_end: float
    ay: float
    by: float
    cy: float
    bx: float
    cx: float
    n_points: int
    rmse: float
    # Endpoint heights of the fit that still held a descending hand carry.
    # Set only when the carry was separated from the flight: they keep the
    # observed hand depth that the shorter flight no longer reaches.
    carry_fit_start_y: float | None = None
    carry_fit_end_y: float | None = None
    # Offline source frames can establish control after a low reception.
    # Retain the fitted depth and the source time through which we checked.
    returned_to_hand_t: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    # Time the video confirmed a continuous descent and rest on the floor.
    floor_rest_t: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    # Set if the boxes showed the ball falling freely past the hand after this
    # flight ended there: the last time they did, and where the ball then was.
    # The flight is then a miss.
    missed_fall_t: float | None = Field(default=None, allow_inf_nan=False)
    missed_fall_x: float | None = Field(default=None, allow_inf_nan=False)
    missed_fall_y: float | None = Field(default=None, allow_inf_nan=False)

    @model_serializer(mode="wrap")
    def _serialize_arc(self, handler: SerializerFunctionWrapHandler) -> dict:
        """Leave optional carry evidence out of an ordinary flight, so every value
        a saved arc holds is a number."""
        data = handler(self)
        for name in ("carry_fit_start_y", "carry_fit_end_y", "returned_to_hand_t", "floor_rest_t",
                     "missed_fall_t", "missed_fall_x", "missed_fall_y"):
            if data.get(name, 0.0) is None:
                del data[name]
        return data

    def has_controlled_return(self, rules: int) -> bool:
        returned = self.returned_to_hand_t
        return rules in (3, 4) and returned is not None and returned > self.t_end

    def reached_floor(self, rules: int) -> bool:
        return rules == 4 and self.floor_rest_t is not None and self.floor_rest_t > self.t_end

    def fell_past_hand(self, rules: int) -> bool:
        """The video evidence of a low save outranks the boxes."""
        return self.missed_fall_t is not None and not self.has_controlled_return(rules)

    def peer_hand_heights(self) -> tuple[float, float]:
        """Heights at which this arc's first and last observations place a hand."""
        return (
            self.cy if self.carry_fit_start_y is None else self.carry_fit_start_y,
            self.y_at(self.t_end) if self.carry_fit_end_y is None else self.carry_fit_end_y,
        )

    def y_at(self, t: float) -> float:
        dt = t - self.t_start
        return self.ay * dt * dt + self.by * dt + self.cy

    def x_at(self, t: float) -> float:
        return self.bx * (t - self.t_start) + self.cx

    def vy_at(self, t: float) -> float:
        return 2.0 * self.ay * (t - self.t_start) + self.by

    def apex_t(self) -> float:
        """Time of the arc's highest point (vertex of the parabola)."""
        if self.ay == 0.0:
            return self.t_start
        return self.t_start - self.by / (2.0 * self.ay)

    def apex_y(self) -> float:
        return self.y_at(self.apex_t())

    def duration(self) -> float:
        return self.t_end - self.t_start


class ThrowEvent(BaseModel):
    t: float
    x: float
    arc_id: int


class CatchEvent(BaseModel):
    t: float
    x: float
    arc_id: int


class TimedCatch(CatchEvent):
    """Reported source time and the geometric landing that established this catch."""

    crossing_t: float
    crossing_x: float
    timing_source: Literal["hand_line", "ball_motion"]
    frame_idx: int | None = Field(default=None, ge=0)
    motion_interval_s: tuple[float, float] | None = None


class DropEvent(BaseModel):
    t: float
    x: float
    arc_id: int | None
    signals: list[str] = Field(default_factory=list)


class StreakStats(BaseModel):
    """How even the throws of one streak were (practice.streak_stats explains the measures).

    Each difference has a margin. One below it can be chance, or the juggler walking.
    """

    # One-based position of the streak in SessionResult.runs.
    run_number: int
    # Flights the numbers come from. A false flight can raise it above throws_expected.
    throws_used: int
    # Beats between the first and the last throw used. A throw that was not
    # found leaves a beat without a throw.
    throws_expected: int
    throws_per_s: float
    # Height the picture shows at the balls, from their fall.
    picture_height_m: float
    # Typical difference between the tops of neighboring throws to one side. When
    # left_minus_right_cm is None, it can include a difference between the sides.
    height_change_cm: float
    # Tops in the last third of the streak minus tops in the first third. None
    # when a third misses too many throws. The margin grows when the juggler moves
    # toward or away from the camera.
    climb_cm: float | None = None
    climb_margin_cm: float | None = None
    # Tops of the throws that land left of the juggler's middle, as seen in the
    # picture, minus those that land right of it. None when the throws do not
    # clearly land on the two sides in turn.
    left_minus_right_cm: float | None = None
    left_minus_right_margin_cm: float | None = None


class Run(BaseModel):
    start_t: float
    end_t: float
    catches: int
    throws: int
    arc_ids: list[int] = Field(default_factory=list)
    end_reason: Literal["drop", "stop", "video_end"] = "stop"
    period_s: float | None = None
    # Airborne-count periodicity (events.periodicity.periodicity_score) over
    # this run's own arc span, judged against a lag band derived from
    # period_s. 0.0 is overloaded: it means EITHER "judged, and no
    # periodicity found" OR "unjudgeable" (the arc span was too short to
    # search any lag in the band) -- periodicity_score distinguishes those
    # (returns None for the latter) but this field can't, so
    # events.runs.segment_runs collapses "unjudgeable" to 0.0.
    quality: float = 0.0
    # The event rules this run was counted with, so a saved run is read back
    # with those same rules. A file without the field was counted with 1.
    # 1: a catch lies at most 0.15 s past the last detection, and a drop is
    #    judged at the session's hand line.
    # 2: the catch margin grows with the flight (events.catch_witness_margin),
    #    and a drop is judged at the hand height of the run's other flights.
    # 3: a witnessed return in the source video can establish a low catch
    #    beyond the usual floor margin. Only revised runs need this rule.
    # 4: also reject a credited flight tracked to rest on the floor.
    event_rules: Literal[1, 2, 3, 4] = 1


class ColorRecoveredRun(Run):
    """A separately witnessed crossing sequence with its own measured hand height."""

    hand_line_y: float


class PartStreak(BaseModel):
    """A streak that a part of a recording shows when it is counted alone."""
    start_t: float
    end_t: float
    catches: int


class UncountedPart(BaseModel):
    """A part of a recording that shows clearly more catches when it is counted alone."""
    start_t: float
    end_t: float
    # Shown when the part is counted alone.
    catches: int
    # Empty in files saved before this field existed.
    streaks: list[PartStreak] = Field(default_factory=list)


class SessionResult(BaseModel):
    schema_version: str = SCHEMA_VERSION
    runs: list[ColorRecoveredRun | Run] = Field(default_factory=list)
    drops: list[DropEvent] = Field(default_factory=list)
    arcs: list[Arc] = Field(default_factory=list)
    hand_line_y: float = 0.0
    catches: list[TimedCatch] | None = None
    # The streaks with enough throws to measure. None when nobody measured them.
    streak_stats: list[StreakStats] | None = None
    # None without any.
    uncounted: list[UncountedPart] | None = None
    meta: dict[str, float | int | str] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def _serialize_session(self, handler: SerializerFunctionWrapHandler) -> dict:
        """Leave absent streak stats and uncounted parts out, so a result without them is saved as before."""
        data = handler(self)
        for name in ("streak_stats", "uncounted"):
            if data.get(name, 0) is None:
                del data[name]
        return data


def run_hand_line(run: Run, session_height: float) -> float:
    return run.hand_line_y if isinstance(run, ColorRecoveredRun) else session_height
