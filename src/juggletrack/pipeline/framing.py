"""Experimental single-ball camera warm-up, independent of the practice counter."""
from __future__ import annotations

from collections import deque

from juggletrack.arcs.extract import _STATIC_RUN_GAP_S
from juggletrack.types import Detection

# An object is at rest once its boxes have stayed this close to the first one,
# on both axes, for this long. The counter's `filter_static_detections` uses a
# grid of the same size, but a box that shakes across a grid line can restart.
_REST_REACH = .015
_REST_S = 1.5


class FramingCheck:
    """Look for distinct outward paths that disappear near the same frame edge."""

    def __init__(self) -> None:
        self._path: deque[Detection] = deque(maxlen=4)
        self._exits: deque[tuple[float, str]] = deque()
        self._last_seen: float | None = None
        self._reference = None
        # Places with a box just now, the oldest first: x and y of the first
        # box, its time, and the time of the last one.
        self._visits: list[list[float]] = []

    def preview(self, frame, t: float, detections: list[Detection]) -> str:
        """Forget pre-adjustment throws without treating a moving ball as a pan."""
        import cv2

        if self._reference is not None or detections:
            gray = cv2.cvtColor(cv2.resize(frame, (200, 200)), cv2.COLOR_BGR2GRAY)
            if self._reference is not None and _background_shifted(self._reference, gray):
                self._path.clear()
                self._exits.clear()
                self._last_seen = None
                self._reference = None
            if self._reference is None:
                self._reference = gray
        message = self.feed(t, detections)
        if not self._path and not self._exits:
            self._reference = None
        return message

    def feed(self, t: float, detections: list[Detection]) -> str:
        detections = self._moving(t, detections)
        if self._last_seen is not None and t - self._last_seen > .15:
            self._path.clear()
        if not detections and len(self._path) == 4:
            edge = self._exit(t)
            if edge and (not self._exits or t - self._exits[-1][0] > .35):
                self._exits.append((t, edge))
        if len(detections) == 1:
            self._path.append(detections[0])
            self._last_seen = t
        else:
            # Never combine different balls or count a prolonged absence twice.
            self._path.clear()

        while self._exits and t - self._exits[0][0] > 4:
            self._exits.popleft()
        edges = [edge for _, edge in self._exits]
        if edges.count("bottom") >= 2 or edges.count("side") >= 2:
            return "Step back to fit the whole throw"
        if edges.count("top") >= 2:
            return "Tilt up to fit the apex"
        return "Inconclusive - check hands and apex"

    def _moving(self, t: float, detections: list[Detection]) -> list[Detection]:
        """Leave out objects at rest, judged by the frames so far."""
        self._visits = [v for v in self._visits if t - v[3] <= _STATIC_RUN_GAP_S]
        moving = []
        for d in detections:
            near = [v for v in self._visits if abs(d.x - v[0]) <= _REST_REACH
                    and abs(d.y - v[1]) <= _REST_REACH]
            if not near:
                near = [[d.x, d.y, t, t]]
                self._visits += near
            for visit in near:
                visit[3] = t
            if t - near[0][2] <= _REST_S:
                moving.append(d)
        return moving

    def _exit(self, t: float) -> str | None:
        # Require consistent outward motion, with the border within roughly
        # one more frame of travel. A visible turnaround is not an exit.
        elapsed = self._path[-1].t - self._path[0].t
        if elapsed <= 0:
            return None
        for edge, distances in (
            ("top", [p.y for p in self._path]),
            ("bottom", [1 - p.y for p in self._path]),
            ("side", [p.x for p in self._path]),
            ("side", [1 - p.x for p in self._path]),
        ):
            speed = (distances[0] - distances[-1]) / elapsed
            reach = speed * (t - self._path[-1].t)
            if (speed >= .45 and 0 <= distances[-1] <= min(.1, reach + .015)
                    and all(a > b for a, b in zip(distances, distances[1:]))):
                return edge
        return None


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
