"""Experimental symmetric motion observations for explicitly enrolled props.

Two bracketing source frames separate a moving prop from a touching surface.
These observations require the same three-frame witness as registered colors;
only the event verifier can decide whether they support a flight.
"""
from collections import deque
import math

import numpy as np

from juggletrack.detect import registered as reg
from juggletrack.types import Detection


def _components(before, middle, after, profiles, source_shape):
    import cv2

    index, t, image = middle
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    difference = np.minimum(
        np.mean(cv2.absdiff(image, before[2]), axis=2),
        np.mean(cv2.absdiff(image, after[2]), axis=2),
    ) > 18
    kernel = np.ones((3, 3), np.uint8)
    candidates = []
    for profile_id, profile in enumerate(profiles):
        radius = profile.radius_fraction * min(height, width)
        mask = ((reg._hue_distance(hsv[:, :, 0].astype(float), profile.hue)
                 <= profile.hue_halfwidth) & (hsv[:, :, 1] >= profile.saturation_min)
                & (hsv[:, :, 2] >= profile.value_min)).astype(np.uint8)
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel),
                               cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask * difference.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        for label, (_, _, bw, bh, area) in enumerate(stats[1:], 1):
            if (not .2*math.pi*radius**2 <= area <= 4*math.pi*radius**2
                    or min(bw, bh) < 3 or max(bw, bh) > 4*radius
                    or max(bw/bh, bh/bw) > 3.2 or area/(bw*bh) < .25):
                continue
            x, y = centers[label]
            observation = Detection(frame_idx=index, t=t, x=float(x/width), y=float(y/height),
                                    w=float(bw/width), h=float(bh/height), confidence=1.)
            candidates.append(reg._Candidate(
                observation, profile.radius_fraction*min(source_shape[:2]), True, profile_id))
    return candidates


def profile_motion_proposals(frames, profiles):
    """Bounded five-frame differencing plus a three-candidate-frame motion check.

    Require adjacent decoded indices and strictly increasing actual source PTS.
    A bracket wider than 250 ms cannot identify short-window motion. Source
    discontinuities discard pending witnesses, including their confirmation.
    """
    import cv2

    if not isinstance(profiles, list) or not profiles or any(
            not isinstance(p, reg.BallProfile) for p in profiles):
        raise ValueError('profiles must be a nonempty list of BallProfile objects')
    profiles = list(dict.fromkeys(profiles))
    overlap = {(i, j) for i, a in enumerate(profiles) for j, b in enumerate(profiles)
               if i != j and reg._hue_distance(a.hue, b.hue) <= a.hue_halfwidth+b.hue_halfwidth}
    images = deque(maxlen=5)
    window = deque()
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
        if index != previous_index+1 or t-previous_t > .25:
            for remaining in window:
                yield from reg._merge_profile_candidates(
                    remaining, shape[1], shape[0], .75, overlap)
            images.clear()
            window.clear()
        shape = image.shape
        previous_index, previous_t = index, float(t)
        scale = min(1., 960/max(shape[:2]))
        images.append((index, float(t), cv2.resize(image, None, fx=scale, fy=scale)))
        if len(images) < 5:
            continue
        if images[-1][1]-images[0][1] > .25:
            for remaining in window:
                yield from reg._merge_profile_candidates(
                    remaining, shape[1], shape[0], .75, overlap)
            window.clear()
            continue
        window.append(_components(images[0], images[2], images[4], profiles, shape))
        if len(window) == 3:
            reg._confirm(window, shape[1], shape[0])
            yield from reg._merge_profile_candidates(
                window.popleft(), shape[1], shape[0], .75, overlap)
    for remaining in window:
        yield from reg._merge_profile_candidates(remaining, shape[1], shape[0], .75, overlap)


def merge_profile_motion(colors, motion, profiles, width, height):
    """Keep original registered centers where both streams observe the same prop."""
    from collections import defaultdict

    original = defaultdict(list)
    for point in colors:
        original[point.frame_idx].append(point)
    radius = .5*min(p.radius_fraction for p in profiles)*min(width, height)
    return sorted([*colors, *(point for point in motion if not any(
        math.hypot((point.x-old.x)*width, (point.y-old.y)*height) <= radius
        for old in original[point.frame_idx]))], key=lambda point: (point.t, point.x))


def merge_profile_motion_temporal(colors, motion, profiles, width, height):
    """Candidate-only duplicate resolution, for reconciliation with accepted runs.

    Preserve the established half-radius suppression. Beyond it, require unique
    cross-stream rectangle overlap in three adjacent frames before discarding a
    motion center. Each stream must independently move continuously, within
    1.5 enrolled radii per frame. Ambiguous nearby observations stay separate.

    This changes fitting evidence and can alter a cohort's shared hand line.
    Callers must independently retain previously accepted arcs/events; replacing
    an accepted cohort with a newly fitted cohort is not a safe use of this API.
    The ordinary optional recovery pass continues to use merge_profile_motion.
    """
    from collections import defaultdict

    original = defaultdict(list)
    moving = defaultdict(list)
    for i, point in enumerate(colors):
        original[point.frame_idx].append((i, point))
    for j, point in enumerate(motion):
        moving[point.frame_idx].append((j, point))
    radius = min(p.radius_fraction for p in profiles) * min(width, height)

    def distance(a, b):
        return math.hypot((a.x-b.x)*width, (a.y-b.y)*height)

    pairs = {}
    for frame, observations in moving.items():
        edges = []
        for i, a in original[frame]:
            for j, b in observations:
                overlap = (max(0., min(a.x+a.w/2, b.x+b.w/2)
                               - max(a.x-a.w/2, b.x-b.w/2))
                           * max(0., min(a.y+a.h/2, b.y+b.h/2)
                                 - max(a.y-a.h/2, b.y-b.h/2)))
                if (distance(a, b) <= .75*radius
                        and overlap >= .5*min(a.w*a.h, b.w*b.h)):
                    edges.append((i, j))
        pairs[frame] = [(i, j) for i, j in edges
                        if sum(a == i for a, b in edges) == 1
                        and sum(b == j for a, b in edges) == 1]

    def continuous(a, b):
        return (0 < colors[b[0]].t-colors[a[0]].t <= .25
                and 0 < motion[b[1]].t-motion[a[1]].t <= .25
                and distance(colors[a[0]], colors[b[0]]) <= 1.5*radius
                and distance(motion[a[1]], motion[b[1]]) <= 1.5*radius)

    witnessed = set()
    for frame, first_pairs in pairs.items():
        for first in first_pairs:
            for second in pairs.get(frame+1, []):
                if not continuous(first, second):
                    continue
                for third in pairs.get(frame+2, []):
                    if continuous(second, third):
                        witnessed.update((first[1], second[1], third[1]))
    return sorted([*colors, *(point for j, point in enumerate(motion)
                              if j not in witnessed and not any(
                                  distance(point, old) <= .5*radius
                                  for _, old in original[point.frame_idx]))],
                  key=lambda point: (point.t, point.x))
