"""Estimate missing dots in saved video. Never feed these marks back to the counter."""

from collections import defaultdict, deque
from collections.abc import Iterable, Iterator
from math import hypot, isfinite

import cv2
import numpy as np

from juggletrack.types import Arc, Detection

Frame = tuple[int, float, np.ndarray]
Sample = tuple[np.ndarray, int, int]

_MIN_CONTRAST = 18  # 8-bit BGR


def paint(frame: np.ndarray, idx: int, x: int, y: int, r: int) -> None:
    cv2.circle(frame, (x, y), r, (0, 170, 255), max(1, round(min(frame.shape[:2]) / 480)))


def _separated(samples: list[Sample], r: int) -> bool:
    """Look for the background staying in place on several sides of the ball."""
    pad = 3 * r
    dy, dx = np.mgrid[-pad : pad + 1, -pad : pad + 1]
    radius2 = dx**2 + dy**2
    ring = (radius2 > (1.5 * r) ** 2) & (radius2 <= pad**2)
    sector = (dy >= dx).astype(int) + 2 * (dy >= -dx)
    # A hand can start carrying the ball halfway through a gap. Check
    # neighboring frames separately so earlier free flight cannot outvote it.
    for left, right in zip(samples, samples[1:]):
        for (im, x, y), (other, u, v) in ((left, right), (right, left)):
            valid = ring & ((dx + x - u) ** 2 + (dy + y - v) ** 2 > (1.5 * r) ** 2)
            roi = np.s_[y - pad : y + pad + 1, x - pad : x + pad + 1]
            moved = other[v - pad : v + pad + 1, u - pad : u + pad + 1]
            fixed_error = cv2.absdiff(im[roi], other[roi]).max(axis=2)
            moving_error = cv2.absdiff(im[roi], moved).max(axis=2)
            preference = np.sign(moving_error.astype(int) - fixed_error)
            votes = np.bincount(sector[valid], weights=preference[valid], minlength=4)
            if (votes <= 0).any():
                return False
    return True


def _moves_together(
    start: np.ndarray, end: np.ndarray, at_start: np.ndarray, at_end: np.ndarray,
    *, min_contrast: int = 0,
) -> np.ndarray:
    """Compare the aligned patches against staying at either fixed location."""
    aligned = cv2.absdiff(start, end).max(axis=2)
    fixed = np.minimum(cv2.absdiff(start, at_start).max(axis=2), cv2.absdiff(end, at_end).max(axis=2))
    return (fixed >= min_contrast) & (2 * aligned.astype(int) < fixed)


def _has_grip(point: Sample, following: Sample, r: int) -> bool:
    """Look for a narrow grip moving with the ball into the next frame."""
    im, x, y = point
    other, u, v = following
    pad = 3 * r
    dy, dx = np.mgrid[-pad : pad + 1, -pad : pad + 1]
    a = np.s_[y - pad : y + pad + 1, x - pad : x + pad + 1]
    b = np.s_[v - pad : v + pad + 1, u - pad : u + pad + 1]
    # A fingertip can be outvoted in every sector of _separated. Compare
    # aligned pixels with the background at both ends of this step.
    patches = im[a], other[b], other[a], im[b]
    outside = (dx + x - u) ** 2 + (dy + y - v) ** 2 > r**2
    outside &= (dx + u - x) ** 2 + (dy + v - y) ** 2 > r**2
    moving = outside & _moves_together(*patches)

    # Blurred edges can meet across a sliver of background. Require a
    # continuous path of 2x2 blocks from the center through the outer ring.
    solid = moving[:-1, :-1] & moving[:-1, 1:] & moving[1:, :-1] & moving[1:, 1:]
    _, labels = cv2.connectedComponents(solid.astype(np.uint8))
    center = labels[pad - 1 : pad + 1, pad - 1 : pad + 1].max()
    distance = np.hypot(dx[:-1, :-1] + 0.5, dy[:-1, :-1] + 0.5)
    if center and np.any((labels == center) & (distance >= pad - 1)):
        return True

    # Compression can break up a narrow strip of moving pixels. Retry on
    # 3x3 patches only when the window is smaller than the ball radius.
    if r <= 3:
        return False
    smoothed = [cv2.GaussianBlur(tile, (3, 3), 1) for tile in patches]
    mask = outside & _moves_together(*smoothed, min_contrast=_MIN_CONTRAST)
    _, labels = cv2.connectedComponents(mask.astype(np.uint8))
    center = labels[pad, pad]
    radius = np.hypot(dx, dy)
    path = labels == center
    if not center or not np.any(path & (radius >= pad - 1)):
        return False

    # Smoothing can join a finger to a nearby ball. Require two moving
    # pixels at the rim that match the outer strip in both original frames.
    outer = path & moving & (radius >= 1.5 * r) & (radius <= pad - 1)
    if np.count_nonzero(outer) < 3:
        return False
    still = (radius >= 1.5 * r) & ~mask
    if not np.any(still):
        return False
    rim = path & moving & (radius > r) & (radius <= r + 1)
    for tile in (im[a], other[b]):
        strip = np.median(tile[outer], axis=0)
        ball = np.median(tile[radius < r / 2], axis=0)
        # Two crossing balls can uncover similar background pixels at
        # opposite ends. A grip must stand out from the local background.
        background = np.median(tile[still], axis=0)
        if np.max(np.abs(strip - background)) < _MIN_CONTRAST:
            return False
        # Overlapping color ranges could be a second ball crossing.
        if np.max(np.abs(strip - ball)) <= 2 * _MIN_CONTRAST:
            return False
        rim &= np.abs(tile - strip).max(axis=2) <= _MIN_CONTRAST
    return np.count_nonzero(rim) >= 2


def _supported(samples: list[Sample], r: int) -> bool:
    """Reject weak contrast, shape changes and motion attached to the ball."""
    # Compare aligned prop pixels to a stationary patch at each location.
    pad = 3 * r
    inner = max(1, r // 2)
    patches = []
    for frame, x, y in samples:
        h, w = frame.shape[:2]
        if not (pad <= x < w - pad and pad <= y < h - pad):
            return False
        patches.append(frame[y - inner : y + inner + 1, x - inner : x + inner + 1].astype(float))
    appearance = np.median(patches, axis=0)
    aligned = []
    for (im, x, y), patch in zip(samples, patches):
        other, u, v = max(samples, key=lambda row: hypot(row[1] - x, row[2] - y))
        roi = np.s_[y - pad : y + pad + 1, x - pad : x + pad + 1]
        delta = cv2.absdiff(im[roi], other[roi]).max(axis=2)
        center = delta[pad - inner : pad + inner + 1, pad - inner : pad + inner + 1]
        error = np.abs(patch - appearance).max(axis=2)
        # Contrast in 8-bit BGR must exceed noise and the variation between sightings.
        if np.median(center) < max(_MIN_CONTRAST, 2 * np.median(error)):
            return False
        # Discard surrounding motion attached to the proposed prop.
        mask = (delta > 20).astype(np.uint8)
        cv2.circle(mask, (pad + u - x, pad + v - y), round(1.2 * r), 0, -1)
        aligned.append(mask)
    # Keep only the shape that moves with the track for the whole gap.
    common = np.minimum.reduce(aligned)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(common)
    label = labels[pad, pad]
    # Allow blur around a disk of area pi*r^2, but reject a much larger arm or hand.
    return bool(label and stats[label, cv2.CC_STAT_AREA] <= 6 * r * r and _separated(samples, r))


def _locate(samples: list[Sample], r: int) -> list[Sample] | None:
    """Search a radius around the predicted point using both endpoint images."""
    templates = [im[y - r : y + r + 1, x - r : x + r + 1] for im, x, y in (samples[0], samples[-1])]
    matched = [samples[0]]
    for im, x, y in samples[1:-1]:
        area = im[y - 2 * r : y + 2 * r + 1, x - 2 * r : x + 2 * r + 1]
        locations = [
            cv2.minMaxLoc(cv2.matchTemplate(area, template, cv2.TM_SQDIFF))[2]
            for template in templates
        ]
        (u, v), (a, b) = locations
        if hypot(u - a, v - b) >= r:
            return None
        matched.append((im, x - r + round((u + a) / 2), y - r + round((v + b) / 2)))
    matched.append(samples[-1])
    return matched


def tracked(
    frames: Iterable[Frame],
    detections: list[Detection],
    ids: list[int],
    arcs: dict[int, Arc],
    hand_y: float,
    *,
    hand_by_arc: dict[int, float] | None = None,
) -> Iterator[Frame]:
    """Buffer at most five frames for one to three missing samples between detections."""
    hand_by_arc = hand_by_arc or {}
    by_arc = defaultdict(dict)
    occupied = defaultdict(list)
    for d, key in zip(detections, ids, strict=True):
        occupied[d.frame_idx].append(d)
        if key < 0:
            continue
        points = by_arc[key]
        if d.frame_idx not in points or points[d.frame_idx].confidence < d.confidence:
            points[d.frame_idx] = d

    gaps = defaultdict(list)
    for key, points in by_arc.items():
        ordered = sorted(points.values(), key=lambda d: d.frame_idx)
        # A first or last observation may already be a pickup or catch.
        for a, b in zip(ordered[1:-2], ordered[2:-1]):
            if 1 < b.frame_idx - a.frame_idx <= 4 and 0 < b.t - a.t <= 0.18:
                gaps[a.frame_idx].append((a, b, arcs[key]))

    queue = deque()
    source = iter(frames)
    pending = defaultdict(list)
    while True:
        while len(queue) < 5:
            item = next(source, None)
            if item is None:
                break
            queue.append(item)
        if not queue:
            break
        idx, t, frame = queue.popleft()
        h, w = frame.shape[:2]
        for a, b, arc in gaps.get(idx, []):
            end = next((im for j, _, im in queue if j == b.frame_idx), None)
            if end is None:
                continue
            sizes = (a.w * w, a.h * h, b.w * w, b.h * h)
            if not all(isfinite(size) and size > 0 for size in sizes):
                continue
            r = round(max(sizes) / 2)
            if not 2 <= r <= min(h, w) * 0.035:
                continue
            x, y = round(a.x * w), round(a.y * h)
            u, v = round(b.x * w), round(b.y * h)
            if hypot(u - x, v - y) < 2 * r:
                continue
            samples = [(frame, x, y)]
            indices = []
            for j, clock, im in queue:
                if j >= b.frame_idx:
                    break
                alpha = (clock - a.t) / (b.t - a.t)
                if not 0 < alpha < 1:
                    continue
                # Follow the fitted curvature while pinning both ends to observed centers.
                px = round(x + (u - x) * alpha)
                py = round(y + (v - y) * alpha - h * arc.ay * (clock - a.t) * (b.t - clock))
                samples.append((im, px, py))
                indices.append(j)
            samples.append((end, u, v))
            line = hand_by_arc.get(arc.id, hand_y) * h
            if any(cy + r >= line for _, _, cy in samples):
                continue
            if len(indices) != b.frame_idx - a.frame_idx - 1 or not _supported(samples, r):
                continue
            matched = _locate(samples, r)
            if not matched or any(cy + r >= line for _, _, cy in matched):
                continue
            if not _supported(matched, r):
                continue
            # A grip seen across one step covers both frames, including
            # the last frame before release. Comparing nonconsecutive
            # frames can confuse two balls passing each other with a grip.
            grips = [_has_grip(a, b, r) for a, b in zip(matched, matched[1:])]
            for i, j in enumerate(indices, start=1):
                _, cx, cy = matched[i]
                # Even a rejected detector box may be another prop.
                if any(hypot(cx - d.x * w, cy - d.y * h) <= 2 * r for d in occupied[j]):
                    continue
                held = grips[i - 1] or grips[i]
                pending[j].append((cx, cy, r, held))
        marks = pending.pop(idx, [])
        for x, y, r, held in marks:
            # A suppressed estimate still competes for the same pixels.
            if not held and sum(hypot(x - u, y - v) <= r + s for u, v, s, _ in marks) == 1:
                paint(frame, idx, x, y, r)
        yield idx, t, frame
