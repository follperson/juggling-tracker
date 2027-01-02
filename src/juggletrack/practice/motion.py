"""Screen directions for repeated high and low motion."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import groupby
from math import hypot

from juggletrack.analyze import AnalyzeConfig
from juggletrack.detect.cluster import cluster_detections
from juggletrack.events import FLOOR_MARGIN
from juggletrack.events.catches import hand_line_crossings
from juggletrack.practice.patterns import PatternFlight, RunPattern, recognize_patterns
from juggletrack.types import Arc, Detection, SessionResult


@dataclass(frozen=True)
class _HighStep:
    first: Detection
    last: Detection
    arc: Arc
    continuous: bool

    def continues_into(self, points: list[Detection], tol: float) -> bool:
        """Check the next display frame against the fitted throw."""
        return any(
            p.frame_idx == self.last.frame_idx + 1
            and abs(p.x - self.arc.x_at(p.t)) <= tol
            and abs(p.y - self.arc.y_at(p.t)) <= tol
            and _matches_travel(self.first, p, self.arc)
            for p in points
        )


@dataclass(frozen=True)
class MotionCue:
    start_t: float
    end_t: float
    high_right: bool
    last_high_id: int | None = None  # local to this analysis window
    pending: Arc | None = None
    hand_y: float | None = None
    high_step: _HighStep | None = None
    high_y: float | None = None
    high_speed_x: float = 0.0
    reversal: bool = False
    return_end_t: float | None = None  # last observed low return, before cue expiry
    opposing_high: bool = False
    lone_high: Arc | None = None
    next_launch_t: float | None = None

    def visible(self, t: float, points: list[Detection], tol: float) -> bool:
        if not self.start_t <= t < self.end_t:
            return False
        # The fit is refreshed less often than the display. A pickup can
        # interrupt a pending throw between two analyses.
        # A lone reversed launch can be a correction. Recheck the
        # current frame, since another ball can return between fits.
        if self.lone_high is not None and len(points) == 1:
            p = points[0]
            if (abs(p.x - self.lone_high.x_at(t)) <= tol
                    and abs(p.y - self.lone_high.y_at(t)) <= tol):
                return False
        arc = self.pending
        return arc is None or any(
            abs(p.x - arc.x_at(t)) <= tol and abs(p.y - arc.y_at(t)) <= tol for p in points
        )

    @property
    def label(self) -> str:
        return "High right, low left" if self.high_right else "High left, low right"


@dataclass
class MotionPreview:
    """Keep the display responsive between fits without changing the run."""

    previous_top: float = 1.0
    paused_at: float | None = None
    possible_hold: tuple[Detection, ...] = ()
    earlier_points: tuple[Detection, ...] = ()
    older_points: tuple[Detection, ...] = ()
    previous_points: tuple[Detection, ...] = ()
    reversal_arc: Arc | None = None
    withdrawn: tuple[bool, float] | None = None
    lone_launch: Arc | None = None
    second_launch: Detection | None = None

    def label(
        self, cue: MotionCue | None, t: float, points: list[Detection], cfg: AnalyzeConfig,
    ) -> str | None:
        tol = cfg.resid_tol
        previous = self.previous_top
        earlier, older, prior = self.earlier_points, self.older_points, self.previous_points
        self.earlier_points = older
        self.older_points, self.previous_points = prior, tuple(points)
        held, self.possible_hold = self.possible_hold, ()
        # A refit can stop describing the launch as solitary on the
        # exact frame the second throw appears. Carry it for one frame.
        lone, second = self.lone_launch, self.second_launch
        self.lone_launch = cue.lone_high if cue is not None and len(points) == 1 else None
        self.second_launch = None
        if cue is not None and cue.reversal and cue.pending is not None:
            # Keep the original fit so a wobbling spare cannot slow the
            # reference speed. A preview cannot end a pause for a later
            # completed-flight cue.
            if self.reversal_arc is None or (self.reversal_arc.bx > 0) != cue.high_right:
                self.reversal_arc = cue.pending
            self.previous_top = 1.0
            if (cue.visible(t, points, tol) and cue.hand_y is not None
                    and _still_exchanging(
                        self.reversal_arc, cue.hand_y, older, prior, points, cfg,
                        next_launch_t=cue.next_launch_t, earlier=earlier,
                    )):
                return cue.label
            return None
        last_reversal, self.reversal_arc = self.reversal_arc, None
        self.previous_top = min((p.y for p in points), default=1.0) if cue else 1.0
        if cue is None or not cue.visible(t, points, tol):
            return None
        launch = cue.lone_high or lone
        if launch is not None and (launch.bx > 0) != cue.high_right and cue.pending is None:
            self.second_launch = _second_ball_at_launch(launch, prior, points, tol, second)
            if self.second_launch is not None:
                self.lone_launch = launch
                # Keep the existing one-frame hold at the launch hand.
                # A noisy low return can mimic one rising step. Only
                # extend the hold after two steps with both balls in view.
                # On the first step, older still contains the lone high.
                if second is None and cue.lone_high is not None:
                    return None
                if second is not None and len(older) == 2:
                    return None
        if cue.pending is None and cue.hand_y is not None:
            # A refit can briefly lose an opposing throw. A new return
            # can restore this direction, even in the same run.
            if cue.opposing_high:
                self.withdrawn = (cue.high_right, t)
            if self.withdrawn is not None and cue.return_end_t is not None:
                direction, since = self.withdrawn
                if direction == cue.high_right and cue.return_end_t <= since:
                    return None
            # The high throw can vanish while a spare stays above hand
            # height. Give the throw one frame to reappear. A low return
            # moving across the screen also keeps the exchange alive.
            top = self.previous_top
            stopped = False
            if cue.high_y is not None and top > cue.high_y:
                if previous <= cue.high_y and top - previous > cfg.link_max_dist:
                    self.possible_hold = tuple(sorted(points, key=lambda p: p.x))
                elif held and len(held) == len(points):
                    # Compare left to right, allowing jitter but less
                    # travel than the high throw covers in the same time.
                    stopped = all(
                        _distance(a, b) <= min(tol, cue.high_speed_x * (b.t - a.t))
                        for a, b in zip(held, sorted(points, key=lambda p: p.x))
                    )
            if min(previous, top) >= cue.hand_y - tol or stopped:
                self.paused_at = t
            # After a pause a spare held high can be in the right area.
            # A step across the gap can bring the cue back immediately.
            # Keep checking until we see motion entirely after the gap.
            if self.paused_at is not None:
                step = cue.high_step
                if step is None or step.last.t <= self.paused_at:
                    # A refit can briefly lose the high step at handoff.
                    # Keep the early cue only while both paths still agree.
                    if (last_reversal is not None and (last_reversal.bx > 0) == cue.high_right
                            and _still_exchanging(
                                last_reversal, cue.hand_y, older, prior, points, cfg,
                            )):
                        self.reversal_arc = last_reversal
                        return cue.label
                    return None
                if step.first.t <= self.paused_at or not step.continuous:
                    return cue.label
                if step.last.frame_idx == step.first.frame_idx + 1:
                    # Jitter can mimic one step. Show it provisionally on
                    # its own frame, then check travel across both steps.
                    if any(p.frame_idx == step.last.frame_idx for p in points):
                        return cue.label
                    if not step.continues_into(points, tol):
                        return None
        self.paused_at = None
        return cue.label


def _distance(a: Detection, b: Detection) -> float:
    return hypot(a.x - b.x, a.y - b.y)


def _second_ball_at_launch(
    arc: Arc, prior: tuple[Detection, ...], points: list[Detection], tol: float,
    second: Detection | None,
) -> Detection | None:
    """Follow a second high throw only while the first keeps descending."""
    if len(points) != 2 or len(prior) != (1 if second is None else 2) or arc.t_end <= arc.apex_t():
        return None
    before = prior[1] if prior[0] is second else prior[0]
    if hypot(before.x - arc.x_at(before.t), before.y - arc.y_at(before.t)) > tol:
        return None
    for high, other in (points, points[::-1]):
        if not (high.frame_idx == before.frame_idx + 1 and high.t > before.t
                and high.y > before.y and _matches_travel(before, high, arc)
                and hypot(high.x - arc.x_at(high.t), high.y - arc.y_at(high.t)) <= tol):
            continue
        if second is None:
            x, y = arc.x_at(arc.t_start), arc.y_at(arc.t_start)
            if hypot(other.x - x, other.y - y) <= tol:
                return other
        elif _rising_like_launch(second, other, arc):
            return other
    return None


def _rising_like_launch(a: Detection, b: Detection, arc: Arc) -> bool:
    # A low return can start at the same hand. Require travel in the
    # same direction and a rise closer to the first launch than a hold.
    if b.frame_idx != a.frame_idx + 1 or b.t <= a.t or not _matches_travel(a, b, arc):
        return False
    rise = a.y - b.y
    expected = arc.y_at(arc.t_start) - arc.y_at(arc.t_start + (b.t - a.t))
    return rise > abs(b.x - a.x) and abs(rise - expected) < min(rise, expected)


def _still_exchanging(
    arc: Arc, hand: float, older: tuple[Detection, ...], prior: tuple[Detection, ...],
    points: list[Detection], cfg: AnalyzeConfig, *, next_launch_t: float | None = None,
    earlier: tuple[Detection, ...] = (),
) -> bool:
    """Check the high throw and the low return on consecutive display frames."""
    crossings = hand_line_crossings(arc, hand)
    if crossings is None:
        return False
    left, right = sorted(arc.x_at(t) for t in crossings)
    middle = (hand + arc.apex_y()) / 2
    tol = cfg.resid_tol

    def step(a: Detection, b: Detection, *, check_pan: bool = False) -> bool:
        if b.frame_idx != a.frame_idx + 1 or b.t <= a.t:
            return False
        dx = b.x - a.x
        expected = arc.bx * (b.t - a.t)
        if max(a.y, b.y) < middle:
            # The new position must fit the throw better than a hold.
            dy = b.y - a.y
            error = hypot(dx - expected, dy - (arc.y_at(b.t) - arc.y_at(a.t)))
            # Without a low ball for comparison, a level camera pan
            # can mimic the throw. Check against vertical travel too,
            # allowing for fit noise and roundoff across the apex.
            if check_pan and error > max(abs(dy), arc.rmse, 1e-9):
                return False
            return dx * expected > 0 and error < hypot(dx, dy) and all(
                abs(p.x - arc.x_at(p.t)) <= tol and abs(p.y - arc.y_at(p.t)) <= tol
                for p in (a, b)
            )
        # Require a quick return between these hands, not another ball
        # moving elsewhere on screen.
        return (
            min(a.y, b.y) >= middle and max(a.y, b.y) <= hand + FLOOR_MARGIN
            and min(a.x, b.x) >= left - tol and max(a.x, b.x) <= right + tol
            and _distance(a, b) <= min((right - left) / 6, cfg.link_max_dist)
            and dx * expected < 0 and abs(dx) > abs(expected)
        )

    high_steps = []
    low_steps = []
    for b in prior:
        if any(step(a, b) for a in older):
            steps = high_steps if b.y < middle else low_steps
            steps.extend((b, c) for c in points if step(b, c))

    # Two returns have crossed. The next ball may still be in
    # the hand while the high throw goes over the top. Allow this
    # gap for at most one beat from the high throw's launch.
    if next_launch_t is not None:
        hand_x = arc.x_at(crossings[1])

        def at_hand(p: Detection) -> bool:
            return hypot(p.x - hand_x, p.y - hand) <= min((right - left) / 6, cfg.link_max_dist)

        def returned_to_hand() -> bool:
            # A low ball can finish at the launch hand just as the
            # high throw goes over the top. Look for the final step
            # of that return in the last two or three frames.
            before, last = (earlier, older) if len(prior) == 1 else (older, prior)
            launch_x = arc.x_at(crossings[0])
            return len(last) == 2 and any(
                p.y > q.y and p.y >= middle and step(q, p)
                and hypot(p.x - launch_x, p.y - hand) <= min((right - left) / 6, cfg.link_max_dist)
                for q in before for p in last
            )

        for a, b in high_steps:
            if not (step(a, b, check_pan=True) and any(step(p, a, check_pan=True) for p in older)):
                continue
            if b.t < next_launch_t:
                if b.t < arc.apex_t() and low_steps:
                    return True
                if len(points) == 1 and (b.t < arc.apex_t() or len(prior) == len(older) == 1):
                    return True
                # A level pan can match horizontal travel at the apex.
                if (len(points) == 1 and (b.y - a.y) * (arc.y_at(b.t) - arc.y_at(a.t)) > 0
                        and returned_to_hand()):
                    return True
            # The next return can start slightly early or late.
            # Check its arrival at the hand, then its first step.
            if a.t < next_launch_t and len(prior) == 1 and any(at_hand(q) for q in points):
                return True
            if len(older) == 1 and older[0].t < next_launch_t and any(
                at_hand(p) and step(p, q) for p in prior for q in points
            ):
                return True

    # A camera shift can move two held balls together. Their vertical
    # separation must close more like a descending throw than a hold.
    for a, b in high_steps:
        fall = arc.y_at(b.t) - arc.y_at(a.t)
        for p, q in low_steps:
            closing = (p.y - a.y) - (q.y - b.y)
            if closing > 0 and abs(closing - fall) < closing:
                return True
    return False


def _on_arc(p: Detection, arc: Arc, tol: float) -> bool:
    return (
        arc.t_start <= p.t <= arc.t_end
        and abs(p.x - arc.x_at(p.t)) <= tol
        and abs(p.y - arc.y_at(p.t)) <= tol
    )


def _matches_travel(first: Detection, last: Detection, arc: Arc) -> bool:
    # Horizontal speed is constant through the apex. Allow less than
    # a frame of error so a stationary ball cannot supply the step.
    expected = arc.bx * (last.t - first.t)
    step = expected / (last.frame_idx - first.frame_idx)
    return abs(last.x - first.x - expected) < abs(step)


def _high_step(
    upper: list[Detection], arc: Arc, tol: float,
) -> _HighStep | None:
    """Check travel on the latest uninterrupted stretch of a high throw."""
    hits = (p for p in upper if _on_arc(p, arc, tol))  # newest first
    last = next(hits, None)
    if last is None or last.t != upper[0].t:
        return None
    first = last
    continuous = True
    for p in hits:
        gap = first.frame_idx - p.frame_idx
        if gap == 1:
            first = p
        elif gap > 1:
            if first is last:  # Only one sighting so far after a gap.
                first = p
                continuous = False
            break
    if first is not last and _matches_travel(first, last, arc):
        return _HighStep(first, last, arc, continuous)
    return None


def _low_return_in_view(
    points: list[Detection], step: _HighStep, flight: PatternFlight,
    high: float, hand: float, cfg: AnalyzeConfig,
) -> bool:
    """Follow a low return from the middle third toward the other hand."""
    left, right = sorted((flight.launch_x, flight.landing_x))
    sixth = (right - left) / 6
    middle = (left + right) / 2
    # A ball adjusted at one hand can make a few quick steps. Require
    # uninterrupted travel from near the center and out of that region.
    low = [
        p for p in points if step.arc.t_start <= p.t <= step.last.t
        and high <= p.y <= hand + FLOOR_MARGIN
        and left - cfg.resid_tol <= p.x <= right + cfg.resid_tol
    ]
    previous: list[tuple[Detection, float | None]] = []
    for _, group in groupby(sorted(low, key=lambda p: p.t), key=lambda p: p.frame_idx):
        row = list(group)
        current = []
        for p in row:
            start = p.x if abs(p.x - middle) <= sixth else None
            # Use mutual nearest neighbors, including points outside the
            # middle. Three stationary balls cannot supply a moving path.
            match = min(previous, key=lambda pair: _distance(pair[0], p), default=None)
            if match is not None and match[1] is not None:
                q, origin = match
                dx = p.x - q.x
                expected = step.arc.bx * (p.t - q.t)
                # A rising throw near a hand can move the right way too.
                # The low return travels faster and mostly sideways.
                if (p.frame_idx == q.frame_idx + 1 and p.t > q.t
                        and dx * expected < 0 and abs(dx) > max(abs(expected), abs(p.y - q.y))
                        and _distance(p, q) <= min(sixth, cfg.link_max_dist)
                        and min(row, key=lambda d: _distance(d, q)) is p):
                    start = origin
                    if abs(p.x - start) > sixth and abs(p.x - middle) > sixth:
                        return True
            current.append((p, start))
        previous = current
    return False


def _lone_launch(
    points: list[Detection], arc: Arc, high: float, hand: float, cfg: AnalyzeConfig,
) -> bool:
    """Only the reversed throw has been visible since it left the hand."""
    path = [p for p in points if p.t >= arc.t_start]
    if not path or path[0].t != arc.t_start or abs(path[0].y - hand) > cfg.resid_tol:
        return False
    # The display clock can round just below the last fitted sample.
    # Use the observations available now and recheck the ball at display time.
    window = path[-1].t - cfg.link_max_dt
    if window < arc.t_start or arc.y_at(window) > high:
        return False
    # Exactly one observation per frame, all on the same fit.
    return all(
        p.frame_idx == path[0].frame_idx + i and _on_arc(p, arc, cfg.resid_tol)
        for i, p in enumerate(path)
    )


def _reversal_evidence(
    upper: list[Detection], arcs: list[Arc], flight: PatternFlight, hand: float,
    high: float, points: list[Detection], cfg: AnalyzeConfig,
) -> tuple[bool, Arc | None]:
    """Distinguish a reversed exchange from a single opposing throw."""
    tol = cfg.resid_tol
    # A crossing ball can hide a continuing high throw. If we saw
    # them together, allow the original throw to reach the hand.
    right = flight.landing_x > flight.launch_x
    still_up = [
        a.t_end for a in arcs
        if (a.bx > 0) == right and a.apex_y() <= high
        and (times := hand_line_crossings(a, hand)) is not None and times[1] > upper[0].t
    ]
    for arc in arcs:
        if (arc.bx > 0) == right or any(t >= arc.t_start for t in still_up):
            continue
        step = _high_step(upper, arc, tol)
        # Use the fit for duration. Only its upper section needs to
        # show uninterrupted travel beyond both endpoint tolerances.
        if (step is None or not step.continuous or arc.duration() < cfg.min_duration
                or step.last.frame_idx - step.first.frame_idx + 1 < cfg.min_points
                or abs(step.last.x - step.first.x) <= 2 * tol):
            continue
        crossings = hand_line_crossings(arc, hand)
        if crossings is not None and all(
            abs(arc.x_at(t) - x) <= tol
            for t, x in zip(crossings, (flight.landing_x, flight.launch_x))
        ):
            if _low_return_in_view(points, step, flight, high, hand, cfg):
                return True, None
            if _lone_launch(points, arc, high, hand, cfg):
                return False, arc
    return False, None


def _separate(
    row: list[Detection], low: Detection, old: Arc, new: Arc, tol: float,
    *, allow_overhead: bool = False,
) -> bool:
    """Require both high balls in this frame, one rising and one falling."""
    t = low.t
    if not (old.apex_t() < t <= old.t_end and new.t_start <= t < new.apex_t()):
        return False
    left, right = sorted((old, new), key=lambda arc: arc.x_at(t))

    def seen(arc: Arc, side: int) -> bool:
        for p in row:
            if p.frame_idx != low.frame_idx or not _on_arc(p, arc, tol):
                continue
            if (p.x - low.x) * side > tol:
                return True
            if allow_overhead and arc is old and abs(p.x - low.x) <= tol and low.y - p.y > tol:
                return True
        return False

    return seen(left, -1) and seen(right, 1)


@dataclass(frozen=True)
class _Path:
    first: Detection
    last: Detection
    count: int = 1
    advancing: bool = False
    witnessed: bool = False
    fast: bool = False
    approaching: bool = False
    crossing: bool = False


def _return(
    flight: PatternFlight,
    old: Arc,
    new: Arc,
    hand: float,
    points: list[Detection],
    cfg: AnalyzeConfig,
) -> tuple[float, float] | None:
    """Follow a lower path back through the middle third of the high flight's span.

    A carried ball can do this too. This is evidence of motion only.
    """
    span = flight.landing_x - flight.launch_x
    height = hand - new.apex_y()
    if min(abs(span), height) < 4 * cfg.resid_tol:
        return None

    def position(p: Detection) -> float:
        return (p.x - flight.launch_x) / span

    # Limit jumps to half the central band. Match at most once per timestamp.
    step = min(abs(span) / 6, cfg.link_max_dist)
    previous: list[_Path] = []
    for t, group in groupby(points, key=lambda d: d.t):
        row = list(group)
        low = [
            p
            for p in row
            if hand - height / 2 <= p.y <= hand + FLOOR_MARGIN
            and -0.25 <= position(p) <= 1.25
            and not _on_arc(p, old, cfg.resid_tol)
            and not _on_arc(p, new, cfg.resid_tol)
        ]
        if not low:
            continue
        current = []
        for p in low:
            path = min(previous, key=lambda item: _distance(item.last, p), default=None)
            if (
                path is None
                or t - path.last.t > cfg.link_max_dt
                or _distance(p, path.last) > step
                or min(low, key=lambda d: _distance(d, path.last)) is not p
            ):
                current.append(_Path(p, p))
                continue
            # Require two steps in the return direction through the middle.
            # Otherwise stationary fragments can look like a traveling ball.
            advancing = position(p) < position(path.last)
            # Look early in the ascent, before the throwing hand can scoop
            # the next ball back across in a one-handed pattern.
            early = new.y_at(t) >= hand - height / 2
            offset = (position(p) - 2 / 3) * abs(span)
            # On the approach the low ball can pass directly below the
            # falling ball. Require a visible rise away from the hand.
            # Entry into the middle still needs a ball on each side.
            allow_overhead = (
                early and 0 < offset <= step and p.y < path.last.y
                and min(hand, path.first.y) - p.y > cfg.resid_tol
            )
            flanked = (
                advancing
                and path.advancing
                and t >= flight.launch_t
                and _separate(row, p, old, new, cfg.resid_tol, allow_overhead=allow_overhead)
            )
            central = 1 / 3 <= position(p) <= 2 / 3
            witnessed = path.witnessed or (flanked and early and central)

            # A fast return can enter the middle just after the rising
            # ball leaves the lower half. Follow it from one step outside
            # the middle, requiring both flanks at entry. A skipped
            # frame or a stall before it reaches the far edge breaks it.
            # Compare horizontal speeds so jitter cannot prolong the approach.
            fast = (
                advancing
                and p.frame_idx == path.last.frame_idx + 1
                and abs(p.x - path.last.x) > abs(new.bx) * (t - path.last.t)
            )
            approaching = (
                flanked and fast and path.fast
                and 0 < offset <= step
                and (early or path.approaching)
            )
            crossing = fast and (path.crossing or (path.approaching and flanked and central))
            current.append(_Path(
                path.first, p, path.count + 1, advancing=advancing, witnessed=witnessed,
                fast=fast, approaching=approaching, crossing=crossing,
            ))
            if (
                (witnessed or crossing)
                and path.count + 1 >= cfg.min_points
                and t - path.first.t >= cfg.min_duration
                and position(path.first) >= 2 / 3
                and position(p) <= 1 / 3
            ):
                return path.first.t, t
        previous = current
    return None


def opposing_motion(
    patterns: list[RunPattern], arcs: list[Arc], detections: list[Detection], cfg: AnalyzeConfig
) -> dict[int, list[MotionCue]]:
    """Mark repeated exchanges in a saved replay without changing any event."""
    points = sorted(
        cluster_detections(detections, merge_dist=cfg.cluster_merge_dist), key=lambda d: d.t
    )
    times = [p.t for p in points]
    by_id = {a.id: a for a in arcs}
    result: dict[int, list[MotionCue]] = {}
    for run in patterns:
        hand = run.hand_line_y
        if hand is None:
            continue
        cues: list[MotionCue] = []
        last: PatternFlight | None = None
        first_end: float | None = None
        last_end: float | None = None
        for f in run.flights:
            arc = by_id[f.arc_id]
            if last is None or f.launch_t >= last.landing_t:
                last = f
                first_end = last_end = None
                continue
            earlier = by_id[last.arc_id]
            height, previous_height = hand - arc.apex_y(), hand - earlier.apex_y()
            if height < previous_height / 2:
                continue
            high_right = f.landing_x > f.launch_x
            same_way = high_right == (last.landing_x > last.launch_x)
            last = f
            if not same_way or height > 2 * previous_height:
                first_end = last_end = None
                continue
            # The low motion can start just before the high throw.
            left = bisect_left(times, f.launch_t - (f.landing_t - f.launch_t) / 4)
            right = bisect_right(times, arc.apex_t())
            path = _return(f, earlier, arc, hand, points[left:right], cfg)
            if path is None:
                first_end = last_end = None
                continue
            # Two distinct returns require three high flights. Highlight
            # only the interval between observed return completions.
            start, end = path
            if last_end is None or start <= last_end:
                first_end = end
            elif first_end == last_end:
                cues.append(MotionCue(first_end, end, high_right, f.arc_id))
            else:
                cues[-1] = MotionCue(cues[-1].start_t, end, high_right, f.arc_id)
            last_end = end
        if cues:
            result[run.run_number] = cues
    return result


def _high_in_progress(
    arc: Arc, previous: PatternFlight, hand: float, now: float, cfg: AnalyzeConfig,
    *, reversal: bool,
) -> PatternFlight | None:
    """Use an observed ascent for screen direction only, never for a catch."""
    if arc.id == previous.arc_id or arc.t_end < now - cfg.link_max_dt:
        return None
    crossings = hand_line_crossings(arc, hand)
    if crossings is None:
        return None
    launch, landing = crossings
    if not (previous.launch_t < launch < previous.landing_t and now < landing):
        return None
    # The fit must agree with the previous throw at both hands.
    start, end = arc.x_at(launch), arc.x_at(landing)
    if (not (0 <= start <= 1 and 0 <= end <= 1)
            or abs(start - previous.launch_x) > cfg.resid_tol
            or abs(end - previous.landing_x) > cfg.resid_tol):
        return None
    # Require observations from launch into the upper half. At a
    # reversal the display checks travel on every frame. At startup
    # wait for the throw to reach the middle as well.
    middle = (previous.launch_x + previous.landing_x) / 2
    progress = (arc.x_at(arc.t_end) - middle) * (1 if end > start else -1)
    if (arc.t_start > launch + (landing - launch) / 4
            or (not reversal and progress < -cfg.resid_tol)
            or arc.y_at(arc.t_end) > (hand + arc.apex_y()) / 2):
        return None
    return PatternFlight(
        arc_id=arc.id, launch_t=launch, landing_t=landing, launch_x=start, landing_x=end,
    )


def recent_motion(
    session: SessionResult, detections: list[Detection], cfg: AnalyzeConfig, now: float,
) -> MotionCue | None:
    """Show recent motion only while the same run is still in view."""
    if not session.runs or len(session.runs[-1].arc_ids) < 3:
        return None
    run = session.runs[-1]
    if run.end_t < now - cfg.link_max_dt or run.end_reason == "drop" or not run.period_s:
        return None
    points = [d for d in detections if run.start_t <= d.t <= now]
    pattern = recognize_patterns(session.model_copy(update={"runs": [run]}))[0]
    if pattern.hand_line_y is None or len(pattern.flights) < 2:
        return None
    cues = opposing_motion([pattern], session.arcs, points, cfg).get(pattern.run_number)
    pending = None
    reversal = False
    next_launch_t = None
    ids = set(run.arc_ids)
    paths = [a for a in session.arcs if a.id in ids]
    previous = pattern.flights[-1]
    if not cues or cues[-1].high_right != (previous.landing_x > previous.launch_x):
        # The last two returns may confirm a reversal before the newest
        # high throw lands, even while an older cue remains in the window.
        newest = max(paths, key=lambda a: a.t_start)
        ascent = _high_in_progress(
            newest, previous, pattern.hand_line_y, now, cfg, reversal=bool(cues),
        )
        if ascent is not None:
            pattern.flights.append(ascent)
            with_ascent = opposing_motion([pattern], session.arcs, points, cfg).get(pattern.run_number)
            if with_ascent and with_ascent[-1].last_high_id == newest.id:
                reversal = bool(cues)
                cues, pending = with_ascent, newest
                if reversal:
                    next_launch_t = ascent.launch_t + (ascent.launch_t - previous.launch_t)
    if not cues:
        return None
    cue = cues[-1]
    # Keep the actual high flight that witnessed the last return.
    # Another overlapping throw could have a different landing time.
    flight = next(f for f in pattern.flights if f.arc_id == cue.last_high_id)
    arc = next(a for a in session.arcs if a.id == flight.arc_id)

    # A hand or a spare near the catch cannot keep the cue alive.
    # Require a recent sighting in the upper half of the throw.
    left, right = sorted((flight.launch_x, flight.landing_x))
    high = (pattern.hand_line_y + arc.apex_y()) / 2
    upper = [d for d in points if d.t >= now - cfg.link_max_dt
             and left <= d.x <= right and d.y <= high]
    if not upper:
        return None
    seen = max(d.t for d in upper)
    # Give the next exchange at most one beat after this landing.
    end = min(flight.landing_t + run.period_s, run.end_t + cfg.link_max_dt, seen + cfg.link_max_dt)
    if now >= end:
        return None
    upper.sort(key=lambda d: d.t, reverse=True)
    # After a gap a different high throw can be in view. A high ball
    # going the other way cannot confirm the previous screen direction.
    steps = (_high_step(upper, a, cfg.resid_tol) for a in paths
             if (a.bx > 0) == cue.high_right)
    latest = max(
        (s for s in steps if s is not None),
        key=lambda s: (s.first.t, s.last.t),
        default=None,
    )
    opposing_high, lone_high = False, None
    if pending is None and latest is None:
        opposing_high, lone_high = _reversal_evidence(
            upper, session.arcs, flight, pattern.hand_line_y, high, points, cfg,
        )
    return MotionCue(
        now, end, cue.high_right, cue.last_high_id, pending,
        hand_y=pattern.hand_line_y, high_step=latest,
        high_y=high, high_speed_x=abs(arc.bx),
        reversal=reversal,
        return_end_t=cue.end_t,
        opposing_high=opposing_high, lone_high=lone_high,
        next_launch_t=next_launch_t,
    )
