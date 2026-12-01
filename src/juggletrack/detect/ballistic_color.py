"""Opt-in color foreground proposals with a five-position apex witness.

This experimental detector needs enrolled colors and a fixed camera. It emits
positions, never catches; a carried prop can still follow a ballistic-looking
path. Ordinary registered proposals and live configuration are unchanged.
"""
from collections import Counter, deque
import math

import numpy as np

from juggletrack.detect import registered as reg
from juggletrack.detect.profile_motion import _components


def _witnesses(window, width, height):
    """Keep unambiguous five-point paths through an observed rise and fall."""
    paths = [[candidate] for candidate in window[0]]
    for batch in list(window)[1:]:
        extended = []
        for path in paths:
            last = path[-1]
            for candidate in batch:
                a, b = last.detection, candidate.detection
                radius = min(last.radius, candidate.radius)
                if (last.profile_id == candidate.profile_id
                        and math.hypot((a.x-b.x)*width, (a.y-b.y)*height) <= 8*radius):
                    extended.append([*path, candidate])
                    # Dense foreground is ambiguous; abstain without unbounded work.
                    if len(extended) > 5000:
                        return []
        paths = extended
    accepted = []
    for path in paths:
        times = np.array([c.detection.t for c in path])
        times -= times[0]
        if times[-1] > .4:
            continue
        xy = np.array([[c.detection.x*width, c.detection.y*height] for c in path])
        radius = min(c.radius for c in path)
        ax = np.polyfit(times, xy[:, 0], 1)
        ay = np.polyfit(times, xy[:, 1], 2)
        if ay[0] <= 0 or not times[1] <= -ay[1]/(2*ay[0]) <= times[-2]:
            continue
        predicted = np.column_stack([np.polyval(ax, times), np.polyval(ay, times)])
        if (np.linalg.norm(xy-predicted, axis=1).max() <= .5*radius
                and np.ptp(xy[:, 1]) >= 2*radius):
            accepted.append(path)
    # A candidate cannot establish identity when competing accepted paths use it.
    occurrences = Counter(id(c) for path in accepted for c in path)
    ambiguous = {identity for identity, count in occurrences.items() if count > 1}
    return [path for path in accepted if not any(id(c) in ambiguous for c in path)]


def ballistic_color_proposals(frames, profiles):
    """Yield experimental enrolled-color centers with five-frame lookahead.

    Symmetric adjacent-frame foreground (>18 mean BGR difference in both
    directions) separates a ball from a similarly colored stationary surface.
    Five consecutive candidates must fit linear x and quadratic y to within half
    a radius, with a positive downward curvature and an interior apex. Source
    indices must be adjacent and each PTS gap at most 100 ms; discontinuities
    flush the witness. No settings are inferred from detector outputs.
    """
    import cv2

    if not isinstance(profiles, list) or not profiles or any(
            not isinstance(p, reg.BallProfile) for p in profiles):
        raise ValueError('profiles must be a nonempty list of BallProfile objects')
    profiles = list(dict.fromkeys(profiles))
    images, window = deque(maxlen=3), deque()
    shape = None
    previous_index, previous_t = -1, -math.inf
    for index, t, image in frames:
        reg._frame(image)
        if (type(index) is not int or index < 0 or index <= previous_index
                or isinstance(t, (bool, np.bool_)) or not isinstance(t, (int, float))
                or not math.isfinite(t) or t < 0 or t <= previous_t):
            raise ValueError('frames require increasing nonnegative integer indices and finite PTS')
        if shape is not None and shape != image.shape:
            raise ValueError('frame geometry must remain fixed within a recording')
        if index != previous_index+1 or t-previous_t > .1:
            for remaining in window:
                yield from reg._confirmed_detections(remaining)
            images.clear()
            window.clear()
        shape = image.shape
        previous_index, previous_t = index, float(t)
        scale = min(1., 960/max(shape[:2]))
        images.append((index, float(t), cv2.resize(image, None, fx=scale, fy=scale)))
        if len(images) < 3:
            continue
        window.append(_components(images[0], images[1], images[2], profiles, shape))
        if len(window) == 5:
            for path in _witnesses(window, shape[1], shape[0]):
                for candidate in path:
                    candidate.confirmed = True
            yield from reg._confirmed_detections(window.popleft())
    for remaining in window:
        yield from reg._confirmed_detections(remaining)
