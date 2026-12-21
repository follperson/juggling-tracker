"""Deterministic 3-ball-cascade simulator: ground truth for the event core.

Down-positive normalized coordinates. A flight is y(dt) = hand_y - v0*dt + g*dt²/2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, Field

from juggletrack.types import Detection


class CascadeParams(BaseModel):
    n_balls: int = 3
    period_s: float = 0.45
    dwell_s: float = 0.25
    hand_y: float = 0.65
    hand_sep: float = 0.18
    center_x: float = 0.5
    g: float = 2.0
    floor_y: float = 0.92
    restitution: float = 0.35

    @property
    def flight_s(self) -> float:
        return self.n_balls * self.period_s - self.dwell_s

    @property
    def v0(self) -> float:
        return self.g * self.flight_s / 2.0

    def hand_x(self, hand: int) -> float:
        """hand 0 = left, 1 = right."""
        side = -1.0 if hand == 0 else 1.0
        return self.center_x + side * self.hand_sep / 2.0


class SimResult(BaseModel):
    detections: list[Detection]
    # Parallel to detections. One-based throw-order identities, with None for clutter.
    ball_ids: list[int | None] = Field(default_factory=list)
    throw_times: list[float]
    catch_times: list[float]
    missed_catch_t: float | None
    drop_t: float | None
    run_start: float
    run_end: float
    params: CascadeParams


@dataclass
class SimFlight:
    t0: float
    x0: float
    x1: float
    dur: float
    caught: bool
    ball_id: int = 1

    def pos(self, t: float, p: CascadeParams) -> tuple[float, float]:
        dt = t - self.t0
        y = p.hand_y - p.v0 * dt + 0.5 * p.g * dt * dt
        x = self.x0 + (self.x1 - self.x0) * dt / self.dur
        return x, y


def scheduled_flight(params: CascadeParams, throw_idx: int, t: float, *, caught: bool) -> SimFlight:
    """Physical flight shared by scene rendering and evaluation."""
    hand = throw_idx % 2
    return SimFlight(t0=t, x0=params.hand_x(hand), x1=params.hand_x(1 - hand),
                     dur=params.flight_s, caught=caught, ball_id=throw_idx % params.n_balls + 1)


def simulate_cascade(
    n_throws: int = 20,
    fps: float = 30.0,
    params: CascadeParams | None = None,
    noise: float = 0.0,
    dropout: float = 0.0,
    drop_at_throw: int | None = None,
    include_held: bool = False,
    false_positives_per_frame: float = 0.0,
    seed: int = 0,
    frame_count: int | None = None,
    continue_after_drop: bool = False,
) -> SimResult:
    """Schedule the throws and sample their positions for the requested number of frames.

    The default clip continues through the ending. Event times refer to the
    whole schedule even when the caller requests a shorter clip. Only centers
    inside the frame are sampled. Noise can move a visible center to the edge.
    """
    if frame_count is not None and frame_count < 1:
        raise ValueError("frame_count must be positive")
    p = params or CascadeParams()
    if continue_after_drop and (drop_at_throw is None or not 0 <= drop_at_throw < n_throws
                                or p.n_balls != 3 or not 0 < p.dwell_s < p.period_s):
        raise ValueError("continued drops need a three-ball cascade, a valid missed throw and a dwell under one beat")
    rng = np.random.default_rng(seed)
    t_first = 0.5  # lead-in before first throw

    # --- schedule flights -------------------------------------------------
    missed_catch_t: float | None = None
    if drop_at_throw is not None:
        missed_catch_t = t_first + drop_at_throw * p.period_s + p.flight_s

    flights: list[SimFlight] = []
    throw_times: list[float] = []
    catch_times: list[float] = []
    for i in range(n_throws):
        t0 = t_first + i * p.period_s
        if missed_catch_t is not None and t0 > missed_catch_t:
            if not continue_after_drop:
                break
            # Keep the original beat and hand of each surviving prop. Its
            # turn recurs every three beats. The lost prop's turns stay empty.
            if i % p.n_balls == drop_at_throw % p.n_balls:
                continue
        caught = drop_at_throw is None or i != drop_at_throw
        flights.append(scheduled_flight(p, i, t0, caught=caught))
        throw_times.append(t0)
        if caught:
            catch_times.append(t0 + p.flight_s)

    # --- dropped-ball extension: fall to floor, one bounce, rest ----------
    drop_t: float | None = None
    drop_segments: list[tuple[float, float, SimFlight]] = []  # (t_from, t_to, flight-like)
    rest_from: float | None = None
    rest_x: float | None = None
    if drop_at_throw is not None:
        f = flights[drop_at_throw]
        # solve hand_y - v0*dt + g*dt²/2 = floor_y for dt > flight_s
        disc = p.v0**2 + 2.0 * p.g * (p.floor_y - p.hand_y)
        dt_floor = (p.v0 + math.sqrt(disc)) / p.g
        drop_t = f.t0 + dt_floor
        vx = (f.x1 - f.x0) / f.dur
        x_floor = f.x0 + vx * dt_floor
        drop_segments.append((f.t0 + f.dur, drop_t, f))  # continuation below hand line
        # bounce: rises from floor with v_b, returns after 2*v_b/g
        vy_floor = -p.v0 + p.g * dt_floor            # downward speed at impact
        v_b = p.restitution * vy_floor
        bounce_dur = 2.0 * v_b / p.g
        bounce = SimFlight(t0=drop_t, x0=x_floor, x1=x_floor + vx * bounce_dur * 0.3,
                         dur=bounce_dur, caught=False, ball_id=f.ball_id)
        rest_from = drop_t + bounce_dur
        rest_x = bounce.x1
        drop_segments.append((drop_t, rest_from, _BounceSeg(bounce, v_b, p)))

    run_start = throw_times[0]
    run_end = missed_catch_t if missed_catch_t is not None else catch_times[-1]
    t_max = (drop_t + 1.0 if drop_t is not None else run_end) + 0.5

    if continue_after_drop and catch_times:
        t_max = max(t_max, catch_times[-1] + 0.5)

    # --- render detections frame by frame ----------------------------------
    detections: list[Detection] = []
    ball_ids: list[int | None] = []
    n_frames = frame_count if frame_count is not None else int(t_max * fps) + 1
    for f_idx in range(n_frames):
        t = f_idx / fps
        positions: list[tuple[int | None, float, float]] = []
        for fl in flights:
            if fl.t0 <= t <= fl.t0 + fl.dur:
                positions.append((fl.ball_id, *fl.pos(t, p)))
        for t_from, t_to, seg in drop_segments:
            if t_from < t <= t_to:
                positions.append((drop_at_throw % p.n_balls + 1, *seg.pos(t, p)))
        if rest_from is not None and t > rest_from:
            positions.append((drop_at_throw % p.n_balls + 1, rest_x, p.floor_y))
        if include_held:
            for hand in (0, 1):
                held = _held_ball(t, hand, flights, p)
                if held is not None:
                    positions.append((held, p.hand_x(hand), p.hand_y))
        n_fp = rng.poisson(false_positives_per_frame)
        for _ in range(n_fp):
            positions.append((None, float(rng.uniform()), float(rng.uniform())))

        for ball_id, x, y in positions:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                continue
            if dropout > 0.0 and rng.random() < dropout:
                continue
            if noise > 0.0:
                x += float(rng.normal(0.0, noise))
                y += float(rng.normal(0.0, noise))
            x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
            detections.append(Detection(frame_idx=f_idx, t=t, x=x, y=y))
            ball_ids.append(ball_id)

    return SimResult(
        detections=detections, ball_ids=ball_ids, throw_times=throw_times, catch_times=catch_times,
        missed_catch_t=missed_catch_t, drop_t=drop_t,
        run_start=run_start, run_end=run_end, params=p,
    )


class _BounceSeg:
    """Bounce parabola starting at the floor with upward speed v_b."""

    def __init__(self, fl: SimFlight, v_b: float, p: CascadeParams):
        self.fl, self.v_b, self.p = fl, v_b, p

    def pos(self, t: float, p: CascadeParams) -> tuple[float, float]:
        dt = t - self.fl.t0
        y = p.floor_y - self.v_b * dt + 0.5 * p.g * dt * dt
        x = self.fl.x0 + (self.fl.x1 - self.fl.x0) * dt / self.fl.dur
        return x, min(y, p.floor_y)


def _held_ball(t: float, hand: int, flights: list[SimFlight], p: CascadeParams) -> int | None:
    """A hand holds a ball between catching one flight and throwing the next.

    ``next_throw`` must be searched for starting at ``last_catch``, not at the
    query time ``t``: a hand may have already rethrown the ball it caught
    before ``t`` arrives, and its schedule's next *upcoming* throw (relative to
    ``t``) would then belong to a later, unrelated catch. Anchoring the search
    at ``last_catch`` finds that specific catch's own next throw.
    """
    last_catch = None
    last_ball = None
    for fl in flights:
        thrown_from = 0 if fl.x0 < p.center_x else 1
        caught_by = 1 - thrown_from
        if fl.caught and caught_by == hand and fl.t0 + fl.dur <= t:
            last_catch = fl.t0 + fl.dur  # flights are in launch order with equal durations
            last_ball = fl.ball_id
    if last_catch is None:
        return None
    next_throw = None
    for fl in flights:
        thrown_from = 0 if fl.x0 < p.center_x else 1
        if thrown_from == hand and fl.t0 >= last_catch:
            next_throw = min(next_throw or 1e9, fl.t0)
    return last_ball if next_throw is None or t < next_throw else None
