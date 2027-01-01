"""Experimental single-ball camera warm-up, independent of the practice counter."""
from __future__ import annotations

from collections import deque
from itertools import groupby, pairwise
from math import gcd, hypot
from typing import TYPE_CHECKING, Literal, NamedTuple

from juggletrack.arcs.extract import _STATIC_RUN_GAP_S
from juggletrack.types import Detection, Run, run_hand_line

if TYPE_CHECKING:
    from numpy import ndarray

SETUP_REPLAY_S = 2.0

# An object is at rest once its boxes have stayed this close to the first one,
# on both axes, for this long. The counter's `filter_static_detections` uses a
# grid of the same size, but a box that shakes across a grid line can restart.
_REST_REACH = .015
_REST_S = 1.5
# A ball counts as dropped only when it is seen well below the hand line
# (`FLOOR_MARGIN`). With the hand line this far down, fewer than half of the simulated
# drops are seen before the ball leaves the picture. With a quarter of the picture
# below the hands, nearly as many are seen as with more room.
_LOW_HANDS_Y = .85
# With a newer detector the counter got 8 of 23 streaks right at 30 pictures a second, 5
# or 6 at 20 and 0 to 5 at 15. See docs/phone-plan.md. From 19.5 the hint would say 20.
_FEW_PICTURES = 19.5
_RATE_WINDOW_S = 10.
# How long a picture of a 30 fps camera lasts. Work that takes longer can cost the next one.
_BUSY_S = 1 / 30
# After shorter work the computer usually gets the next picture of such a camera. In between,
# it depends on how evenly the pictures come.
_READY_S = .03


def hands_too_low(hand_line_y: float, catches: int) -> bool:
    """Whether a drop that ended this streak may have fallen out of the picture unseen.

    A no does not mean that there is room. When the detector loses the balls above
    the hands, their flights end in the air and the hand line lies too high.
    """
    return catches >= 3 and hand_line_y >= _LOW_HANDS_Y


def no_drop_seen(hand_line_y: float, catches: int) -> str:
    """The words for a streak without a drop. Drops get missed, so they claim no more."""
    return "no drop seen" + (" (hands too low)" if hands_too_low(hand_line_y, catches) else "")


def drops_seen(count: int) -> str:
    """The words for a number of drops that nobody checked, for the same reason."""
    return f"{count} {'drop' if count == 1 else 'drops'} seen"


def run_ending(run: Run, session_hand_line_y: float) -> str:
    """How ``analyze`` and its marked video say that a run ended."""
    if run.end_reason != "stop":
        return f"end={run.end_reason}"
    return no_drop_seen(run_hand_line(run, session_hand_line_y), run.catches)


class _ObjectsAtRest:
    def __init__(self) -> None:
        # Places with a box just now, the oldest first: x and y of the first
        # box, its time, and the time of the last one.
        self._visits: list[list[float]] = []

    def split(self, t: float, detections: list[Detection],
              ) -> tuple[list[Detection], list[Detection]]:
        """The boxes that move and those at rest, judged by the frames so far.

        A ball that passes an object at rest, or is caught in front of it, is
        among the second. It has not left while one of them lies on its way.
        """
        self._visits = [v for v in self._visits if t - v[3] <= _STATIC_RUN_GAP_S]
        moving, resting = [], []
        for d in detections:
            near = [v for v in self._visits if abs(d.x - v[0]) <= _REST_REACH
                    and abs(d.y - v[1]) <= _REST_REACH]
            if not near:
                near = [[d.x, d.y, t, t]]
                self._visits += near
            for visit in near:
                visit[3] = t
            (moving if t - near[0][2] <= _REST_S else resting).append(d)
        return moving, resting


_ZOOM_GAP_S = .15


class _ZoomAnchor(NamedTuple):
    ball: Detection
    t: float
    shape: tuple[int, ...]
    speed_px_s: float


class FramingCheck:
    """Look for distinct outward paths that disappear near the same frame edge."""

    def __init__(self) -> None:
        self._path: deque[Detection] = deque(maxlen=4)
        self._views: deque[_BallView | None] = deque(maxlen=6)
        self._exits: deque[tuple[float, str]] = deque()
        self._last_seen: float | None = None
        self._moved_at: float | None = None
        self._reference = None
        self._apex = None
        self._turn = None
        self._at_rest = _ObjectsAtRest()
        self._zoom: _ZoomAnchor | None = None

    @property
    def last_position(self) -> Detection | None:
        """A place to look in the current image, never evidence for a hint."""
        return self._zoom.ball if self._zoom is not None else None

    def estimated_travel_px(self, t: float) -> float:
        """How far the ball could travel along either image axis during a gap."""
        if self._zoom is None:
            return 0.
        return self._zoom.speed_px_s * (t - self._zoom.t)

    def _anchor(self, ball: Detection, t: float, shape: tuple[int, ...]) -> _ZoomAnchor | None:
        if not (0 <= ball.x <= 1 and 0 <= ball.y <= 1 and 0 < ball.confidence <= 1):
            return None
        prev = self._zoom
        speed = 0.
        if prev is not None and shape == prev.shape and 0 < t - prev.t <= _ZOOM_GAP_S:
            height, width = shape[:2]
            dx = abs(ball.x - prev.ball.x) * width
            dy = abs(ball.y - prev.ball.y) * height
            speed = max(dx, dy) / (t - prev.t)
        return _ZoomAnchor(ball, t, shape, speed)

    def preview(self, frame, t: float, detections: list[Detection]) -> str:
        """Forget pre-adjustment throws without treating a moving ball as a pan."""
        if self._reference is not None or detections:
            gray = _background(frame)
            if self._reference is not None and _background_shifted(self._reference, gray):
                self._clear_path()
                self._apex = None
                self._turn = None
                self._exits.clear()
                self._last_seen = None
                self._moved_at = t
                self._zoom = None
                self._reference = None
            if self._reference is None or (detections and not self._watching_throw()):
                self._reference = gray
        if detections:
            self._zoom = self._anchor(detections[0], t, frame.shape) if len(detections) == 1 else None
        elif self._zoom is not None:
            if frame.shape != self._zoom.shape or not 0 < t - self._zoom.t <= _ZOOM_GAP_S:
                self._zoom = None
        message = self.feed(t, detections, frame=frame)
        # Keep watching for a second camera move between throws while
        # the replay still contains the previous view.
        if self._moved_at is not None and t - self._moved_at > SETUP_REPLAY_S:
            self._moved_at = None
        # A camera move during a short gap invalidates the zoom position
        # and changes where replay starts, even after the throw ends.
        if not self._watching_throw() and self._moved_at is None and self._zoom is None:
            self._reference = None
        return message

    def _clear_path(self) -> None:
        self._path.clear()
        self._views.clear()

    def _watching_throw(self) -> bool:
        return bool(self._path or self._exits or self._turn is not None)

    def replay_start(self, history: deque) -> int:
        """Find the first buffered picture from the current camera position."""
        if self._moved_at is None:
            return 0
        # Recognition can lag the move. Keep earlier frames until the
        # background shows that they belong to the previous view.
        start = next((i for i, (t, _, _) in enumerate(history) if t >= self._moved_at), 0)
        if start == 0:
            return 0
        current = _background(history[start][1])
        for i in range(start - 1, -1, -1):
            if _background_shifted(_background(history[i][1]), current):
                return i + 1
        return 0

    def feed(self, t: float, detections: list[Detection], *, frame=None) -> str:
        detections, resting = self._at_rest.split(t, detections)
        if self._last_seen is not None and t - self._last_seen > .15:
            self._clear_path()
        if self._turn is not None:
            # If we lose sight of the ball before it turns, keep
            # the time of the original exit.
            when, patch, previous = self._turn
            self._turn = None
            step = _apex_step(patch, frame, t, previous) if 0 < t - when <= .15 else None
            if step is None:
                self._exits.append((when, "top"))
            elif not step.returned:
                self._turn = when, patch, step
        # The pending exit is inside the .35 s gap between exits. A new
        # one cannot replace it or get ahead of it in the deque.
        if (self._turn is None and not detections and len(self._path) == 4
                and (not self._exits or t - self._exits[-1][0] > .35)
                and not _on_the_way(self._path, t, resting)):
            edge = _exit(self._path, t)
            if edge:
                step = _apex_step(self._apex, frame, t) if edge == "top" else None
                if step is None:
                    self._exits.append((t, edge))
                else:
                    self._turn = t, self._apex, step
            elif _clipped_rise(self._path, self._apex, frame, t):
                self._exits.append((t, "top"))
        self._apex = None
        if len(detections) == 1:
            self._path.append(detections[0])
            self._views.append(_ball_view(frame, detections[0]))
            self._last_seen = t
            if frame is not None and len(self._path) == 4:
                self._apex = _apex_patch(frame, self._path, tuple(self._views))
        else:
            # Never combine different balls or count a prolonged absence twice.
            self._clear_path()

        while self._exits and t - self._exits[0][0] > 4:
            self._exits.popleft()
        edges = [edge for _, edge in self._exits]
        # Not tilting up when only the top is missing: that pushes the hands to the lower edge.
        if any(edges.count(edge) >= 2 for edge in ("top", "bottom", "side")):
            return "Step back to fit the whole throw"
        return "Inconclusive - check hands and apex"


class LeavingThrows:
    """Notice that throws of any ball leave the picture while catches are counted."""

    def __init__(self) -> None:
        self._at_rest = _ObjectsAtRest()
        # The last boxes of every ball in sight.
        self._paths: list[deque[Detection]] = []
        self._exits: deque[tuple[float, str]] = deque()

    def feed(self, t: float, detections: list[Detection]) -> str | None:
        """Return "top" or "side" when a throw leaves there, the second in four seconds.

        Both sides count together. The bottom is left out: hands that work just below the
        picture lower balls out of it all the time, and most of those catches still count.
        Balls carried out in the hands, or rolling out, can look like throws at the side.
        """
        boxes, resting = self._at_rest.split(t, detections)
        paths = []
        # Longer paths come first: their next place is known better.
        for path in self._paths:
            if t - path[-1].t > .15:
                continue
            following = _following(path, t, boxes)
            if following is not None:
                boxes = [box for box in boxes if box is not following]
                path.append(following)
                paths.append(path)
            elif (len(path) == 4 and (edge := _exit(path, t)) in ("top", "side")
                    and not _on_the_way(path, t, resting)):
                if not self._exits or t - self._exits[-1][0] > .35:
                    self._exits.append((t, edge))
        self._paths = paths + [deque([box], maxlen=4) for box in boxes]
        while self._exits and t - self._exits[0][0] > 4:
            self._exits.popleft()
        if not self._exits or self._exits[-1][0] != t:
            return None
        edges = [edge for _, edge in self._exits]
        return edges[-1] if edges.count(edges[-1]) >= 2 else None


class FewPictures(NamedTuple):
    per_second: float
    cause: Literal["computer", "camera", "unclear"]


class PictureRate:
    """Notice that fewer pictures a second arrive from a webcam than the counter needs.

    It judges the last ten seconds without their longest gap, so a single stall does not
    count. With less than five seconds besides that gap it has no answer.
    """

    def __init__(self) -> None:
        self._last: float | None = None
        # The time of a picture, the gap before it, and the work in that gap.
        self._gaps: deque[tuple[float, float, float]] = deque()
        self.slowest: float | None = None

    def feed(self, t: float, worked: float) -> FewPictures | None:
        """`worked` is the time from the last picture until the loop asked for this one."""
        if self._last is not None:
            self._gaps.append((t, t - self._last, worked))
        self._last = t
        while self._gaps and self._gaps[0][0] - self._gaps[0][1] < t - _RATE_WINDOW_S:
            self._gaps.popleft()
        steps = sorted((gap, work) for _, gap, work in self._gaps)[:-1]
        span = sum(gap for gap, _ in steps)
        if span < _RATE_WINDOW_S / 2:
            return None
        rate = len(steps) / span
        self.slowest = rate if self.slowest is None else min(self.slowest, rate)
        if rate >= _FEW_PICTURES:
            return None
        late = [work for gap, work in steps if gap * _FEW_PICTURES > 1]
        if sum(work > _BUSY_S for work in late) > len(late) / 2:
            return FewPictures(rate, "computer")
        ready = [gap for gap, work in steps if work <= _READY_S]
        waited = sum(gap * _FEW_PICTURES > 1 for gap in ready)
        if waited > len(late) / 2 and waited > .8 * len(ready):
            return FewPictures(rate, "camera")
        return FewPictures(rate, "unclear")


def first_leaving_throws(detections: list[Detection]) -> dict[str, float]:
    """When `LeavingThrows` first answers with each edge over a recording.

    `detections` are in frame order. A throw has left once a frame misses its ball, so
    frames without any box take part too, with times between their neighbors' times.
    Frames skipped by a stride do not: the frame numbers are all multiples of it.
    """
    leaving = LeavingThrows()
    first: dict[str, float] = {}
    frames = [list(boxes) for _, boxes in groupby(detections, key=lambda d: d.frame_idx)]
    step = gcd(*(boxes[0].frame_idx for boxes in frames))
    last = None
    for boxes in frames:
        now = boxes[0]
        seen = [(now.t, boxes)]
        if last is not None:
            pace = (now.t - last.t) / (now.frame_idx - last.frame_idx)
            seen[:0] = [(last.t + (i - last.frame_idx) * pace, [])
                        for i in range(last.frame_idx + step, now.frame_idx, step)]
        for t, visible in seen:
            if edge := leaving.feed(t, visible):
                first.setdefault(edge, t)
        last = now
    return first


def _following(path: deque[Detection], t: float, boxes: list[Detection]) -> Detection | None:
    """The box where the ball of `path` should be by now, if there is one."""
    last = path[-1]
    x, y, reach = last.x, last.y, .15
    if len(path) > 1 and last.t > path[-2].t:
        steps = (t - last.t) / (last.t - path[-2].t)
        x += (last.x - path[-2].x) * steps
        y += (last.y - path[-2].y) * steps
        reach = .06
    near = min(boxes, key=lambda box: hypot(box.x - x, box.y - y), default=None)
    return near if near is not None and hypot(near.x - x, near.y - y) <= reach else None


def _exit(path: deque[Detection], t: float) -> str | None:
    # Require consistent outward motion, with the border within roughly
    # one more frame of travel. A visible turnaround is not an exit.
    elapsed = path[-1].t - path[0].t
    if elapsed <= 0:
        return None
    for edge, distances in (
        ("top", [p.y for p in path]),
        ("bottom", [1 - p.y for p in path]),
        ("side", [p.x for p in path]),
        ("side", [1 - p.x for p in path]),
    ):
        speed = (distances[0] - distances[-1]) / elapsed
        reach = speed * (t - path[-1].t)
        if (speed >= .45 and 0 <= distances[-1] <= min(.1, reach + .015)
                and all(a > b for a, b in zip(distances, distances[1:]))):
            return edge
    return None


def _on_the_way(path: deque[Detection], t: float, boxes: list[Detection]) -> bool:
    """Whether a box lies where the ball of `path` can be by now.

    That is anywhere up to the place it reaches at its last speed: a caught
    ball stops before that.
    """
    before, last = path[-2], path[-1]
    steps = (t - last.t) / (last.t - before.t) if last.t > before.t else 0
    dx, dy = (last.x - before.x) * steps, (last.y - before.y) * steps
    for b in boxes:
        x, y = b.x - last.x, b.y - last.y
        along = max(0, min(1, (x * dx + y * dy) / (dx * dx + dy * dy or 1)))
        if hypot(x - along * dx, y - along * dy) <= .035:
            return True
    return False


class _BallView(NamedTuple):
    t: float
    shape: tuple[int, ...]
    offset: int
    x: int
    image: ndarray


class _Rise(NamedTuple):
    uneven: bool
    box_height: float
    shortest_gap: float
    first_gap: float
    remaining_time: float
    first_rise: float
    second_top: float
    midpoint_baseline: float
    midpoint_to_last: float
    earlier_views: tuple[_BallView | None, ...]

    def clears_top(self, elapsed: float, top: int, width: int,
                   frame: ndarray, color: ndarray, contrast: float) -> bool:
        """Check the peak using the first two boxes and the latest visible outline."""
        if self.shortest_gap <= 0:
            return False
        if _clears_top(self.first_gap, self.remaining_time + elapsed, self.first_rise,
                       self.second_top - top, top):
            return True
        # Adjacent centers can round in opposite directions. On a regular
        # path try the more widely spaced first and third outlines. The
        # detector alone can shift a real edge by more than half a pixel.
        if self.uneven:
            return False
        duration = self.midpoint_to_last + elapsed
        first, middle = self.earlier_views[-4], self.earlier_views[-2]
        if first is None or middle is None:
            return False
        first_top = _outline_top(first, frame, width, color, contrast)
        if first_top is None:
            return False
        middle_top = _outline_top(middle, frame, width, color, contrast)
        if middle_top is not None:
            return _clears_top(self.midpoint_baseline, duration, first_top - middle_top,
                               middle_top - top, top)

        # A moving neighbor may touch the ball at just one corner.
        # Check for a complete outline using only edge-sharing pixels.
        if len(self.earlier_views) < 6:
            return False
        middle_top = _outline_top(middle, frame, width, color, contrast, connectivity=4)
        if middle_top is None or middle_top >= first_top:
            return False

        # One earlier sighting could belong to a different ball.
        # Require both to follow the same sideways motion to within
        # pixel rounding and independently put the peak in frame.
        oldest, prior = self.earlier_views[:2]
        if oldest is None or prior is None:
            return False
        gaps = (prior.t - oldest.t, first.t - prior.t, self.first_gap,
                self.midpoint_baseline - self.first_gap, self.midpoint_to_last)
        if max(gaps) >= 1.5 * min(gaps):
            return False
        for view in (prior, oldest):
            gap = first.t - view.t
            x = view.x + (middle.x - view.x) * gap / (gap + self.midpoint_baseline)
            if abs(first.x - x) > 1:
                return False
            earlier_top = _outline_top(view, frame, width, color, contrast)
            if earlier_top is None or earlier_top <= first_top:
                return False
            if not _clears_top(gap, self.midpoint_baseline + duration, earlier_top - first_top,
                               first_top - top, top):
                return False
        return True


def _clears_top(first_gap: float, duration: float, first_rise: float, rise: float,
                top: int) -> bool:
    """Check the highest possible peak through three pixel-rounded positions."""
    # Allow half a pixel of rounding per position. The highest arc uses
    # a higher middle sample before the latest sighting and a lower one
    # after it. Both extremes must stay in frame, even between samples.
    for early, late in ((first_rise + 1, rise), (first_rise - 1, rise + 1)):
        before = early / first_gap
        after = late / duration
        acceleration = 2 * (before - after) / (first_gap + duration)
        speed = after - acceleration * duration / 2
        if acceleration <= 0 or speed**2 >= 2 * acceleration * (top - .5):
            return False
    return True


def _ball_view(frame, point: Detection) -> _BallView | None:
    """Keep a small copy of earlier sightings in case the peak estimate is ambiguous."""
    if frame is None or not (0 < point.x < 1 and 0 < point.y <= .25):
        return None
    h, w = frame.shape[:2]
    x, y = round(point.x * w), round(point.y * h)
    size = max(point.w * w, point.h * h)
    if not 0 < size <= .1 * min(h, w):
        return None
    margin = round(size) + 2
    if not (margin <= x < w - margin and margin <= y < h - margin):
        return None
    return _BallView(point.t, frame.shape, y - margin, x,
                     frame[y - margin:y + margin + 1, x - margin:x + margin + 1].copy())


def _outline_top(view: _BallView | None, frame: ndarray, width: int,
                 color: ndarray, contrast: float, *, connectivity: int = 8) -> int | None:
    """Confirm an earlier full outline against the color and size of the tracked ball."""
    import cv2
    import numpy as np

    if view is None or view.shape != frame.shape:
        return None
    image = view.image
    center = image.shape[0] // 2
    background = np.median(image, axis=(0, 1))
    local_contrast = np.max(np.abs(color - background))
    mask = 2 * np.max(np.abs(image - color), axis=2) < min(contrast, local_contrast)
    if not mask[center, center]:
        return None
    _, labels, stats, centers = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=connectivity,
    )
    label = labels[center, center]
    left, top, w, h, area = stats[label]
    centroid = centers[label]
    if (w != width or h != w or 2 * area < w * h or abs(centroid[1] - center) > .5
            or left == 0 or left + w == image.shape[1] or top + h == image.shape[0]
            or not _clear_above(image, centroid, top, background, local_contrast)):
        return None
    # A faint rim can blend into a patterned wall. Check the same
    # pixels again after the ball has moved on. Only trust the earlier
    # outline if the background above it stayed visible and unchanged.
    above = image[:top - 1, center - 1:center + 2]
    current = frame[view.offset:view.offset + top - 1, view.x - 1:view.x + 2]
    if not np.array_equal(above, current):
        return None
    return view.offset + int(top)


def _apex_patch(frame, path: deque[Detection],
                earlier_views: tuple[_BallView | None, ...]):
    """Save the last sighting near the top. Cameras may reuse buffers."""
    point = path[-1]
    if not (0 <= point.y <= .1 and 0 <= point.x <= 1):
        return None
    h, w = frame.shape[:2]
    margin = round(.1 * min(h, w))
    x, y = round(point.x * w), round(point.y * h)
    if margin < 2 or not (margin <= x < w - margin):
        return None
    region = (slice(0, y + margin + 1), slice(x - margin, x + margin + 1))
    elapsed = point.t - path[0].t
    if elapsed <= 0:
        return None
    vx = w * (point.x - path[0].x) / elapsed
    vy = h * (point.y - path[0].y) / elapsed
    gaps = [b.t - a.t for a, b in pairwise(path)]
    # Compare the early rise to the top of the ball in the current
    # picture. Use the same radius for both early centers.
    approach = _Rise(
        max(gaps) >= 1.5 * min(gaps), h * point.h, min(gaps), gaps[0], point.t - path[1].t,
        h * (path[0].y - path[1].y), h * path[1].y - point.w * w / 2,
        path[2].t - path[0].t, point.t - path[2].t, earlier_views,
    )
    return (frame.shape, region, y, frame[region].copy(), point.t, elapsed / (len(path) - 1),
            vx, vy, h * (path[-2].y - point.y), point.t - path[-2].t, point.w * w, approach)


class _ApexStep(NamedTuple):
    t: float
    dx: float
    dy: float
    bottom: int
    leading: int
    advances: int
    samples: int
    returned: bool
    room_above: bool


def _apex_masks(patch, frame):
    import numpy as np

    if patch is None or frame is None:
        return None
    shape, region, y, before, *_ = patch
    if frame.shape != shape:
        return None
    after = frame[region]
    x = before.shape[1] // 2
    if y < 1:
        return None
    color = np.median(before[y - 1:y + 2, x - 1:x + 2], axis=(0, 1))
    background = np.median(before, axis=(0, 1))
    contrast = np.max(np.abs(color - background))
    if contrast == 0:
        return None

    # Compare to the ball's own contrast. A fixed brightness cutoff would
    # discard the same faint ball the detector just lost.
    old, new = (2 * np.max(np.abs(image - color), axis=2) < contrast
                for image in (before, after))
    if not old[y, x]:
        return None
    return old, new, background, contrast, color


def _clipped_rise(path: deque[Detection], patch, frame, t: float) -> bool:
    """A slow rise can cut the ball off before its center leaves the view."""
    import cv2
    import numpy as np

    if patch is None or frame is None:
        return False
    shape, _, y, _, seen, interval, vx, *_ = patch
    last = path[-1]
    # The visible height shrinks at the edge. Use the box width instead.
    diameter = last.w * shape[1]
    if not (0 < t - seen < 1.5 * interval and 0 < y < diameter / 2
            and (path[0].y - last.y) * shape[0] >= diameter / 2
            and all(a.t < b.t and a.y > b.y for a, b in pairwise(path))):
        return False
    masks = _apex_masks(patch, frame)
    if masks is None:
        return False
    old, new, *_ = masks
    x = old.shape[1] // 2
    # A lamp may touch the edge too. Only count new border pixels on
    # the ball itself, close to its expected horizontal position.
    predicted = x + vx * (t - seen)
    if not 0 <= predicted <= old.shape[1] - 1:
        return False
    edges = []
    for mask, center in ((old, x), (new, round(predicted))):
        if not mask[0, center]:
            return False
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        label = labels[0, center]
        if mask is old and labels[y, x] != label:
            return False
        left, _, w, h, area = stats[label]
        edge = labels[0] == label
        if not (left > 0 and left + w < mask.shape[1] and 3 <= h <= w
                and diameter / 2 < w < 2 * diameter and 2 * area >= w * h
                and 2 * np.count_nonzero(edge) > w):
            return False
        edges.append(edge)
    before, after = edges
    return bool(np.any(before & after) and np.any(after & ~before))


def _separate_neighbors(labels, changed, overlap, x, predicted, diameter):
    """Remove moving shapes outside the throw. Flag close or partial views."""
    import numpy as np

    columns = np.arange(labels.shape[1])
    # Protect the original outline and a full diameter on either
    # side of the predicted center, including the space in between.
    path = ((columns >= min(x - diameter / 2, predicted - diameter))
            & (columns <= max(x + diameter / 2, predicted + diameter)))
    aside = np.zeros_like(changed)
    # A sliver at a corner can extend past the top outside the crop.
    sides = labels[:, [0, -1]]
    aside[sides] = True
    aside[sides[np.arange(len(sides)) <= diameter / 2]] = False
    # A neighbor close behind or seen only once at the crop edge
    # needs a second estimate of the peak before we can ignore it.
    uncertain = aside.copy()
    uncertain[overlap] = False
    uncertain[labels[:, abs(columns - x) <= diameter]] = True
    aside[overlap] = True
    aside[labels[0]] = False
    aside[labels[:, path]] = False
    separated = np.any(changed & aside)
    check_peak = np.any(changed & aside & uncertain)
    changed[aside] = False
    return separated, check_peak


def _trailing_neighbor(old, new, x, y, vx, diameter):
    """Keep two shapes apart when they touch only across pictures."""
    import cv2
    import numpy as np

    balls = []
    neighbors = []
    for mask in (old, new):
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if count != 3:  # the ball, one neighbor and the background
            return None
        behind, ball = (1, 2) if (centers[1, 0] - centers[2, 0]) * vx < 0 else (2, 1)
        left, top, w, h, _ = stats[behind]
        if left == 0 or top == 0 or left + w == mask.shape[1] or top + h == mask.shape[0]:
            return None
        # Even in the later picture it must stay behind the last box.
        gap = x - (left + w - 1) if vx > 0 else left - x
        if gap < diameter / 2:
            return None
        balls.append(labels == ball)
        neighbors.append(labels == behind)

    # Require continuity of the neighbor and unambiguous ownership
    # of every shared pixel, including at the trailing edge of the ball.
    if (not balls[0][y, x] or not np.any(neighbors[0] & neighbors[1])
            or np.any(balls[0] & neighbors[1]) or np.any(balls[1] & neighbors[0])):
        return None
    return balls


def _clear_border(before, after, center, top) -> bool:
    """Check the background above the ball for a faint rim."""
    import numpy as np

    # A light strip can hide a clipped rim in just the top row.
    # Account for exposure row by row. One moving speck elsewhere
    # in the picture must not hide a change just above the ball.
    change = after[:top - 1].astype(float) - before[:top - 1]
    drift = np.median(change, axis=1, keepdims=True)
    residual = np.max(np.abs(change - drift), axis=2)
    x = round(center[0])
    above = residual[:, x - 1:x + 2]
    return bool(np.all(above.max(axis=1) <= np.median(residual, axis=1)))


def _clear_above(image, center, row: int, background, contrast) -> bool:
    """Allow one blended edge pixel, then check for a dim rim above the outline."""
    import numpy as np

    if row < 2:
        return False
    col = round(center[0])
    if 2 * np.max(np.abs(image[row - 1, col] - background)) >= contrast:
        return False
    peaks = np.max(np.abs(image[:row - 1] - background), axis=(0, 2))
    return peaks[col] <= np.median(peaks)


def _apex_step(patch, frame, t: float, previous: _ApexStep | None = None) -> _ApexStep | None:
    """Follow a single, fully visible ball through a missed detection."""
    import cv2
    import numpy as np

    masks = _apex_masks(patch, frame)
    if masks is None:
        return None
    old, new, background, contrast, color = masks
    x = old.shape[1] // 2
    _, region, y, before, seen, interval, vx, vy, last_rise, last_gap, diameter, approach = patch

    # A fixed light or mark on the wall can match the ball's color.
    # Subtracting frames directly would cut holes in the moving ball.
    count, labels = cv2.connectedComponents((old | new).astype(np.uint8))
    changed = np.zeros(count, dtype=bool)
    changed[labels[old != new]] = True
    gap = t - (previous.t if previous else seen)
    # A missing camera frame could hide clipping at the apex.
    continuous = 0 < gap < 1.5 * interval
    # A neighbor can move behind the ball, or appear as a sliver
    # entering or leaving the crop. Keep anything touching the top
    # of the picture or crossing the ball's path.
    separated = False
    check_peak = False
    if (continuous and diameter > 0 and np.count_nonzero(changed) > 1
            and (previous is None or previous.dy < 1)):
        predicted = x + vx * (t - seen)
        separated, check_peak = _separate_neighbors(
            labels, changed, labels[old & new], x, predicted, diameter,
        )
    has_clutter = not changed[1:].all()
    moving = changed[labels]
    if not moving[y, x]:
        return None

    # A neighbor can move into the space the ball just left. Only
    # follow a throw already advancing with a verified clear peak.
    apart = None
    masks = old & moving, new & moving
    if (previous is not None and previous.room_above and previous.advances and previous.dy < 1
            and continuous and diameter > 0):
        apart = _trailing_neighbor(*masks, x, y, vx, diameter)
        if apart is not None:
            masks = apart
            separated = check_peak = True

    boxes = []
    for mask in masks:
        n, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if n != 2:
            return None
        left, top, w, h, area = stats[1]
        if left == 0 or top == 0 or left + w == mask.shape[1] or top + h == mask.shape[0]:
            return None
        if min(w, h) < 3 or max(w, h) > 2 * min(w, h) or 2 * area < w * h:
            return None
        leading = left + w if vx > 0 else -left
        boxes.append((centers[1], w, h, area, top, top + h, leading))

    (a, w, h, size, upper, lower, edge), (b, bw, bh, other, top, bottom, leading) = boxes
    if not size / 2 < other < 2 * size:
        return None
    room_above = False
    if check_peak:
        # A two-tone ball can lose its outer rim in the color mask.
        # Require a round outline matching the last box to the pixel.
        # Pixel centers a diameter apart occupy one extra pixel.
        span = w - 1
        if not (w == h == bw == bh and abs(a[1] - y) <= .5
                and abs(span - diameter) <= .5 and abs(span - approach.box_height) <= .5):
            return None
        if not (_clear_above(before, a, upper, background, contrast)
                and _clear_above(frame[region], b, top, background, contrast)):
            return None
        # The bright core can be smaller than the ball. Only resolve
        # cross-picture contact when a full radius of background fits
        # above the blended edge on every sighting.
        room_above = (min(upper, top) - 1 >= w // 2
                      and (previous is None or previous.room_above)
                      and _clear_border(before, frame[region], b, min(upper, top)))
        if apart is not None and not room_above:
            return None
    if separated or (previous is None and has_clutter and top < upper):
        # Estimate vertical acceleration from the last two detections
        # and this sighting. A peak can clip between visible frames.
        elapsed = t - seen
        if elapsed <= 0 or last_gap <= 0:
            return None
        rise = upper - top
        acceleration = 2 * (last_rise / last_gap - rise / elapsed) / (last_gap + elapsed)
        if separated:
            # Earlier dropped frames can inflate the average interval.
            if approach.uneven and previous is None and gap >= 1.5 * approach.shortest_gap:
                return None
            if (approach.uneven or check_peak) and not approach.clears_top(
                    elapsed, top, w, frame, color, contrast):
                return None
            speed = rise / elapsed + acceleration * elapsed / 2
            if acceleration <= 0 or speed**2 >= 2 * acceleration * upper:
                return None
        elif top - rise + acceleration * gap**2 <= 0:
            return None
    dx, dy = b - a
    # A static spot uncovered by a disappearing ball can shift its
    # centroid, but cannot extend the outline into new pixels.
    below = bottom > lower and dy >= 1
    if previous is not None and t <= previous.t:
        return None
    samples = previous.samples + 1 if previous else 1
    if (previous is not None and below and previous.bottom > lower and previous.dy >= 1
            and dy >= previous.dy + 1 and abs(dx) <= w):
        return _ApexStep(t, dx, dy, bottom, leading, 0, samples, True, room_above)

    along = abs(dx - vx * (t - seen)) <= w / 2
    if previous is None:
        descending = not separated and below and dy <= h and abs(dx) <= w
        slowing = top < upper and bottom < lower and vy * gap < dy < -1
        if not descending and not (continuous and along and slowing):
            return None
    elif not continuous or not along:
        return None

    # A ball can move sideways at nearly the same height. Count
    # consecutive advances of its leading edge along the throw.
    advances = 0
    last_edge = previous.leading if previous else edge
    last_x = previous.dx if previous else 0.
    if continuous and along and leading > last_edge and (dx - last_x) * vx > 0:
        advances = previous.advances + 1 if previous else 1

    returned = False
    if previous is not None:
        if previous.dy >= 1 and not (advances and below):
            return None
        # Wait for a third sighting before trusting a reversal above
        # the last detection, or a level path just below it.
        turning = previous.bottom < lower and bottom > previous.bottom and dy >= previous.dy + 1
        level = advances >= 3 and below and dy >= previous.dy
        returned = samples >= 3 and (turning or level)
    return _ApexStep(t, dx, dy, bottom, leading, advances, samples, returned, room_above)


def _background(frame):
    import cv2

    return cv2.cvtColor(cv2.resize(frame, (200, 200)), cv2.COLOR_BGR2GRAY)


def _background_shifted(reference, current) -> bool:
    """Require matching translations in three separated parts of the preview."""
    import cv2

    offsets = []
    # Both frames are 200px square, so offsets are relative to each image axis.
    # Leave room to search 15% in either direction around each patch.
    for y in (30, 82, 134):
        for x in (30, 134):
            patch = reference[y:y+36, x:x+36]
            if patch.std() < 4:
                continue
            region = current[y-30:y+66, x-30:x+66]
            scores = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(scores)
            # Prefer the stationary explanation on repetitive backgrounds.
            if score >= .8 and score > scores[30, 30] + .1:
                offsets.append((x, u-30, v-30))

    # A moving person can cover multiple patches on one side. Require
    # coherent motion in both axes across the width of the preview.
    for _, dx, dy in offsets:
        if max(abs(dx), abs(dy)) < 8:
            continue
        sides = [x for x, u, v in offsets if max(abs(dx-u), abs(dy-v)) <= 2]
        if len(sides) >= 3 and len(set(sides)) == 2:
            return True
    return False
