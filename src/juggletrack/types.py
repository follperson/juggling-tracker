"""Data contracts for juggletrack. Pure pydantic models — no cv2/torch imports.

Conventions: normalized [0,1] coordinates, y increases DOWNWARD, times in seconds.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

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


class ColorRecoveredRun(Run):
    """A separately witnessed crossing sequence with its own measured hand height."""

    hand_line_y: float


class SessionResult(BaseModel):
    schema_version: str = SCHEMA_VERSION
    runs: list[ColorRecoveredRun | Run] = Field(default_factory=list)
    drops: list[DropEvent] = Field(default_factory=list)
    arcs: list[Arc] = Field(default_factory=list)
    hand_line_y: float = 0.0
    catches: list[TimedCatch] | None = None
    meta: dict[str, float | int | str] = Field(default_factory=dict)


def run_hand_line(run: Run, session_height: float) -> float:
    return run.hand_line_y if isinstance(run, ColorRecoveredRun) else session_height
