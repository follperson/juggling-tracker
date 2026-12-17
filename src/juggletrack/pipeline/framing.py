"""Experimental single-ball camera warm-up, independent of the practice counter."""
from __future__ import annotations

from collections import deque

from juggletrack.types import Detection


class FramingCheck:
    """Look for distinct outward paths that disappear near the same frame edge."""

    def __init__(self) -> None:
        self._path: deque[Detection] = deque(maxlen=4)
        self._exits: deque[tuple[float, str]] = deque()
        self._last_seen: float | None = None

    def feed(self, t: float, detections: list[Detection]) -> str:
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
