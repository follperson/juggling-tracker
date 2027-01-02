"""Check for a ball that keeps falling out of the picture."""
from __future__ import annotations

from collections import deque
from itertools import combinations, pairwise
from math import dist, hypot
from statistics import median
from typing import NamedTuple

import cv2
import numpy as np

from juggletrack.analyze import AnalyzeConfig
from juggletrack.arcs.extract import _GRAVITY_BAND
from juggletrack.arcs.fit import SupportedArc, fit_arc
from juggletrack.events import FLOOR_MARGIN
from juggletrack.pipeline.realtime import RealtimeConfig
from juggletrack.types import Arc

_CONTRAST = 35  # byte levels below both neighboring pictures
_MIN_AREA = 12  # ignore specks in the 480-pixel preview
_Frame = tuple[float, np.ndarray]
_Patch = tuple[float, float, bool]  # inward distance, height from top, touches border


def _passing_patch(samples: list[_Frame], i: int, arc: Arc, x: float, tol: float,
                   radius: int, max_dt: float, *,
                   slower_y: float | None = None) -> tuple[float, float, bool] | None:
    """Find one compact patch consistent with either descent, never choose between two."""
    t, image = samples[i]
    height, width = image.shape
    y = arc.y_at(t)
    cx, cy = round(x * width), round(y * height)
    # The predicted center may be just outside while the last sliver of
    # the ball is still visible. Require actual border contact in that case.
    if not (-radius < cx < width + radius and cy >= 0 and radius > 0):
        return None
    # The incoming arc may already be below the picture while a ball
    # slowed by contact is still descending toward the side.
    if cy >= height and (slower_y is None or not 0 <= slower_y < 1):
        return None
    # Search both paths together so an intervening prop vetoes a match.
    high = y if slower_y is None else min(y, slower_y)
    left, top = max(0, cx - radius), max(0, round(high * height) - radius)
    region = np.s_[top:cy + radius, left:cx + radius]

    # At high frame rates the preceding ball can cover most of this one.
    # Compare against pictures far enough apart for the ball to move clear.
    # Still require a sighting in every intervening frame.
    def reference(step: int) -> np.ndarray:
        j = i + step
        while (0 <= j + step < len(samples) and abs(samples[j + step][0] - t) <= max_dt
               and abs(arc.y_at(samples[j][0]) - y) < 1.5 * tol):
            j += step
        return samples[j][1][region]

    dark = cv2.subtract(cv2.min(reference(-1), reference(1)), image[region])
    _, _, boxes, centers = cv2.connectedComponentsWithStats((dark >= _CONTRAST).astype(np.uint8))
    found = None
    for (start, _, w, h, area), (u, v) in zip(boxes[1:], centers[1:]):
        if area < _MIN_AREA:
            continue
        u, v = (left + u + .5) / width, (top + v + .5) / height
        if abs(u - x) > tol or v < high - tol or v > y + tol:
            continue
        if found is not None or max(w, h) > radius or min(abs(v - y), abs(v - high)) > tol:
            return None
        touches_side = left + start == 0 if arc.bx < 0 else left + start + w == width
        if not 0 <= cx < width and not touches_side:
            return None
        found = (u, v, touches_side)
    return found


def _fixed_texture(samples: list[_Frame], *, obscured: int | None = None) -> bool:
    """Look for faint stationary detail when moving objects dominate the strong edges."""
    before = samples[0][1]
    h, w = before.shape
    dh, dw = h // 10, w // 10
    if not dh or not dw:
        return False

    # A border or scoreboard can stay still during a pan. Check all four
    # corners inside the border and track the same pixels through every frame.
    def corners(im: np.ndarray) -> np.ndarray:
        return np.stack([im[y:y + 2 * dh, x:x + 2 * dw]
                         for y in (dh, h - 3 * dh) for x in (dw, w - 3 * dw)])

    def detail(im: np.ndarray) -> np.ndarray:
        return corners(cv2.morphologyEx(im, cv2.MORPH_GRADIENT, None)) >= _CONTRAST / 4

    original = detail(before)
    fixed = original.copy()
    for _, image in samples[1:]:
        fixed &= detail(image) & (corners(cv2.absdiff(before, image)) < _CONTRAST / 4)
    for i, (early, kept) in enumerate(zip(original, fixed)):
        if i == obscured:
            continue
        rows, cols = np.nonzero(kept)
        # A small fixed icon in each corner is insufficient.
        if (len(rows) < _MIN_AREA or len(rows) <= np.count_nonzero(early) / 2
                or np.ptp(rows) < dh or np.ptp(cols) < dw):
            return False
    return True


def _separate_spare(
    samples: list[_Frame], descent: list[tuple[float, float, float]],
    side: slice, top: int, bottom: int, max_dist: float,
    *, clipped: bool,
) -> bool:
    """Follow a second ball from the hand back to three sightings beside the fall."""
    # A ball appearing from outside could be the original coming back.
    if len(descent) < 3:
        return False
    first = next(i for i, (t, _) in enumerate(samples) if t == descent[-3][0])
    exit_t, exit_x, exit_y = descent[-1]
    if len(samples) - first < 5:  # At least two more frames after the exit.
        return False
    targets = {t: (x, y) for t, x, y in descent[-3:]}
    left = side.start == 0
    before = samples[0][1]
    height, width = before.shape
    radius = round(max_dist * max(width, height))
    later: tuple[float, float] | None = None
    # The first contact can leave a shrinking crescent in the next
    # frame. Require one more joint sighting in that case.
    last_visible = samples[first + 3][0] if clipped else exit_t
    tail_size = None
    for t, image in reversed(samples[first:]):
        dark = cv2.subtract(before, image)
        _, labels, boxes, centers = cv2.connectedComponentsWithStats((dark >= _CONTRAST).astype(np.uint8))
        # Component centroids use integer pixel indices. Express them
        # at pixel centers, like the incoming trajectory.
        centers = (centers + .5) / (width, height)
        target = targets.get(t)
        incoming = 0
        if target is not None:
            tx, ty = target
            found = [j for j, (x, y, w, h, area) in enumerate(boxes)
                     if j and area >= _MIN_AREA and x <= tx * width < x + w
                     and y <= ty * height < y + h]
            if len(found) != 1:
                return False
            incoming = found[0]
        strip = labels[top:bottom, side]
        if clipped and t == last_visible:
            ids = np.unique(strip[strip != 0])
            if len(ids) != 1:
                return False
            incoming = ids[0]
            px, py = centers[incoming]
            if ((px - exit_x) * (-1 if left else 1) <= 1 / width
                    or py <= exit_y or hypot(px - exit_x, py - exit_y) > max_dist):
                return False
            target = px, py
        if later is None and not clipped:
            # Every changed pixel in the strip must belong to one patch.
            matches = np.unique(strip[strip != 0])
        elif later is None:
            # When the strip has cleared, start only from an unambiguous
            # interior neighbor near the last contact.
            matches = [j for j, (u, v) in enumerate(centers)
                       if j and boxes[j, 4] >= _MIN_AREA
                       and hypot(u - exit_x, v - exit_y) <= max_dist]
        else:
            matches = [j for j, (u, v) in enumerate(centers)
                       if j and j != incoming and boxes[j, 4] >= _MIN_AREA
                       and hypot(u - later[0], v - later[1]) <= max_dist]
        if len(matches) != 1:
            return False
        label = matches[0]
        x, y, w, h, area = boxes[label]
        u, v = centers[label]
        if (area < _MIN_AREA or max(w, h) > radius or x <= 0 or x + w >= width
                or y <= 0 or y + h >= height or int(u * width) in range(width)[side]):
            return False
        if target is not None:
            # Immediately after the exit, the spare must be beyond the
            # distance the departing ball could travel in one frame.
            if t == last_visible:
                if later is None or hypot(later[0] - target[0], later[1] - target[1]) <= max_dist:
                    return False
            # Require visible space between the two silhouettes.
            ox, _, ow, oh, size = boxes[incoming]
            if (size < _MIN_AREA or max(ow, oh) > radius
                    or (x <= ox + ow if left else x + w >= ox)):
                return False
            if clipped and t >= exit_t:
                # Both patches must touch the border. A hold or reversal
                # can leave a patch that stays as wide or grows again.
                touches = ox == 0 if left else ox + ow == width
                if not touches:
                    return False
                if t == last_visible:
                    tail_size = ow, size
                elif tail_size is None or tail_size[0] >= ow or tail_size[1] >= size:
                    return False
        elif later is not None and np.count_nonzero(strip) >= _MIN_AREA:
            # Check the entire strip immediately following the exit.
            # A quick save could have already retreated by the final frame.
            return False
        later = u, v

    return _fixed_texture(samples, obscured=2 if left else 3)


class _Silhouette(NamedTuple):
    """Normalized center and pixel bounds, measured inward from the frame edge."""

    u: float
    v: float
    left: int
    top: int
    right: int
    bottom: int


def _clear_next_to_spare(
    samples: list[_Frame], descent: list[tuple[float, float, float]],
    side: slice, top: int, bottom: int, max_dist: float,
) -> bool:
    """Resolve a clipped exit when the next frame already shows a clear border."""
    if len(descent) < 3:
        return False
    before = samples[0][1]
    height, width = before.shape
    radius = round(max_dist * max(width, height))
    start_row = max(0, int(descent[-3][2] * height) - radius)
    left = side.start == 0
    band = slice(0, 3 * radius) if left else slice(-1, -3 * radius - 1, -1)
    band_width = len(range(width)[band])

    def silhouettes(image: np.ndarray, start: int) -> list[_Silhouette]:
        dark = cv2.subtract(before[start:, band], image[start:, band])
        _, _, boxes, centers = cv2.connectedComponentsWithStats((dark >= _CONTRAST).astype(np.uint8))
        return [_Silhouette((u + .5) / width, (start + v + .5) / height,
                            x, start + y, x + w, start + y + h)
                for (x, y, w, h, area), (u, v) in zip(boxes[1:], centers[1:])
                if area >= _MIN_AREA]

    def compact(patch: _Silhouette) -> bool:
        return max(patch.right - patch.left, patch.bottom - patch.top) <= radius

    def interior(patch: _Silhouette, start: int) -> bool:
        return patch.left > 0 and patch.right < band_width and patch.top > start and compact(patch)

    first = next(i for i, (t, _) in enumerate(samples) if t == descent[-3][0])
    contact = first + 2
    after = samples[contact + 1:]
    if len(after) < 3:
        return False
    spares: list[tuple[float, _Silhouette]] = []
    edges: list[_Silhouette] = []
    for (t, image), (point_t, x, y) in zip(samples[first:contact + 1], descent[-3:], strict=True):
        patches = silhouettes(image, start_row)
        tx, ty = (x if left else 1 - x) * width, y * height
        if len(patches) != 2 or t != point_t:
            return False
        fall, spare = sorted(patches, key=lambda p: p.left)
        if not (fall.left <= tx < fall.right and fall.top <= ty < fall.bottom):
            return False
        if spare.left <= fall.right or not compact(fall) or not interior(spare, start_row):
            return False
        spares.append((t, spare))
        edges.append(fall)

    earlier_t, exit_t, clear_t = samples[contact - 1][0], samples[contact][0], after[0][0]
    # Extrapolate the inner boundary. The clipped centroid drifts away
    # from the true center as the silhouette shrinks.
    old_edge, clipped_edge = edges[-2:]
    if (edges[0].left == 0 or old_edge.left == 0 or clipped_edge.left != 0
            or clipped_edge.right * (exit_t - earlier_t)
            >= (old_edge.right - clipped_edge.right) * (clear_t - exit_t)):
        return False

    strip = np.s_[top:bottom, side]
    if np.count_nonzero(cv2.absdiff(before[strip], after[0][1][strip]) >= _CONTRAST / 4) >= _MIN_AREA:
        return False

    _, exit_x, exit_y = descent[-1]
    exit_u = exit_x if left else 1 - exit_x
    (_, earlier), (_, last) = spares[-2:]
    if hypot(last.u - earlier.u, last.v - earlier.v) > max_dist:
        return False
    # The earliest joint sighting corroborates two props. From the next
    # sighting onward link the spare through every frame past clearance.
    for i, (t, image) in enumerate(after):
        (prior_t, prior), (last_t, last) = spares[-2:]
        patches = silhouettes(image, 0)
        if not patches:
            if i < 2:
                return False
            speed = (last.top - prior.top) / (last_t - prior_t)
            # Disappearance is evidence only if the whole silhouette can
            # leave below the picture. Any later arrival breaks the proof.
            return (last.top + speed * (t - last_t) >= height
                    and not any(silhouettes(im, 0) for _, im in after[i + 1:])
                    and _fixed_texture(samples, obscured=2 if left else 3))
        if len(patches) != 1:
            return False
        spare = patches[0]
        if (not interior(spare, 0) or spare.v <= last.v
                or hypot(spare.u - last.u, spare.v - last.v) > max_dist):
            return False
        if i == 0 and hypot(spare.u - exit_u, spare.v - exit_y) <= max_dist:
            return False
        spares.append((t, spare))
    return False


def _stays_out(
    samples: list[_Frame], start: int, border: slice, duration: float, max_gap: float,
    *, contrast: float = _CONTRAST,
) -> bool:
    """A save just outside the picture can return higher up before confirmation."""
    previous = samples[start][0]
    if samples[-1][0] - previous < duration:
        return False
    before = samples[0][1][:, border]
    for t, image in samples[start + 1:]:
        if t - previous > max_gap:
            return False
        previous = t
        if np.count_nonzero(cv2.absdiff(before, image[:, border]) >= contrast) >= _MIN_AREA:
            return False
    return True


def _returns_above_exit(
    samples: list[_Frame], crossing: float, side: slice, rows: range, cleared: float,
    wait: float, max_gap: float, max_dist: float,
) -> bool:
    """A save outside the picture can come back above the original exit."""
    height, width = samples[0][1].shape
    reach = round(max_dist * max(width, height))
    # Measure inward from the edge on both sides. Leave enough room for
    # a whole ball and its neighbors in the preceding and following frames.
    band = slice(0, 3 * reach) if side.start == 0 else slice(-1, -3 * reach - 1, -1)
    before = samples[0][1][:, band]

    def patches(image: np.ndarray) -> list[_Patch]:
        dark = cv2.subtract(before, image[:, band]) >= _CONTRAST
        _, _, boxes, centers = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
        return [((u + .5) / width, (v + .5) / height, x == 0)
                for (x, _, w, h, area), (u, v) in zip(boxes[1:], centers[1:])
                if area >= _MIN_AREA and max(w, h) <= reach]

    def neighbors(x: float, y: float, frame: list[_Patch]) -> list[int]:
        return [j for j, (u, v, _) in enumerate(frame) if hypot(u - x, v - y) <= max_dist]

    start = next(i for i, (t, _) in enumerate(samples) if t >= crossing)
    prior = patches(samples[start][1])
    for i in range(start + 1, len(samples) - 1):
        t, image = samples[i]
        if t - cleared > 2 * wait or t - samples[i - 1][0] > max_gap:
            break
        current = patches(image)
        # A spare can briefly disappear at the hand and turn back in.
        # Don't attribute a later arrival to the saved ball in that case.
        matched: set[int] = set()
        for x, y, _ in prior:
            if int(y * height) in rows:
                links = neighbors(x, y, current)
                if len(links) != 1 or links[0] in matched:
                    return False
                matched.add(links[0])
        if t >= cleared and samples[i + 1][0] - t <= max_gap:
            for j, (x, y, edge) in enumerate(current):
                if not edge or int(y * height) not in rows or neighbors(x, y, prior):
                    continue
                # Link in both directions. A neighboring ball moving past
                # the edge cannot supply the inward step of a return.
                following = patches(samples[i + 1][1])
                links = neighbors(x, y, following)
                if len(links) != 1:
                    continue
                u, v, rim = following[links[0]]
                if not rim and u > x and v < y and neighbors(u, v, current) == [j]:
                    return True
        prior = current
    return False


def _clear_background(samples: list[_Frame], arc: Arc, crossing: float, tol: float,
                      points: list[tuple[float, float, float]], wait: float, max_gap: float,
                      max_dist: float) -> bool:
    """Veto a spare at the hand, a low save at the edge, or a camera pan."""
    _, before = samples[0]
    height, width = before.shape
    x, y = round(arc.x_at(crossing) * width), round(arc.y_at(crossing) * height)
    r = round(tol * max(width, height) / 2)
    if not (r > 0 and r < x < width - r and r < y < height - r):
        return False
    # Require the crossing to clear as soon as the falling patch is below it.
    clear = next((im for t, im in samples if t > crossing
                  and arc.y_at(t) - arc.y_at(crossing) >= 2 * tol), None)
    if clear is None:
        return False
    hand = np.s_[y - r:y + r + 1, x - r:x + r + 1]
    if cv2.absdiff(before[hand], clear[hand]).mean() >= _CONTRAST / 2:
        return False

    # A fixed border or scoreboard can survive a pan. Look for stable
    # detail in separate parts of the scene throughout the descent.
    def edges(im: np.ndarray) -> np.ndarray:
        patch = im[height // 10:9 * height // 10, width // 10:9 * width // 10]
        return cv2.morphologyEx(patch, cv2.MORPH_GRADIENT, None) >= _CONTRAST

    original = edges(before)
    blocks = np.array_split(original, 4, axis=1)
    side = slice(0, 4 * r) if arc.bx < 0 else slice(-4 * r, None)
    exit_t, _, exit_y = points[-1]
    row = int(exit_y * height)
    top = max(0, row - 4 * r)
    previous = samples[0][0]
    steady = True
    for i, (t, image) in enumerate(samples):
        if t - previous > max_gap:
            return False
        previous = t
        stable = np.array_split(original & edges(image), 4, axis=1)
        anchors = 0
        for early, both in zip(blocks, stable):
            n = np.count_nonzero(early)
            if n >= _MIN_AREA and np.count_nonzero(both) > n / 2:
                anchors += 1
        steady = steady and anchors >= 2
        if t <= exit_t:
            continue
        # A save can retreat by the last frame. Check each strip as the
        # ball descends, allowing a strip width for blur. Also look above
        # the exit point for a dark ball being pulled back into the picture.
        final = t >= exit_t + wait
        descent = int((arc.y_at(t) - arc.y_at(exit_t)) * height)
        bottom = 8 * r if final else min(descent - 4 * r, 8 * r)
        obstructed = False
        if row + bottom > top:
            cleared = np.s_[top:row + bottom, side]
            dark = cv2.subtract(before[cleared], image[cleared])
            obstructed = np.count_nonzero(dark >= _CONTRAST) >= _MIN_AREA
            if obstructed and not final:
                return False
        if bottom > 0:
            edge = np.s_[row:row + bottom, side]
            if cv2.absdiff(before[edge], image[edge]).mean() >= _CONTRAST / 2:
                return False
        if final:
            history = samples[:i + 1]
            if _returns_above_exit(samples, crossing, side, range(y, top), t, wait, max_gap, max_dist):
                return False
            if not obstructed and (steady or _fixed_texture(history)):
                return True
            if not _separate_spare(history, points, side, top, row + bottom, max_dist,
                                   clipped=not obstructed):
                if obstructed:
                    return False
                # Require later images to rule out an extra ball separating
                # from the tracked spare after the edge clears.
                early = [(when, im) for when, im in history if when <= crossing]
                border = slice(0, r) if arc.bx < 0 else slice(-r, None)
                return (len(early) >= 2 and _fixed_texture(early)
                        and _stays_out(samples, i, border, 2 * wait, max_gap)
                        and _clear_next_to_spare(samples, points, side, top, row + bottom, max_dist))
            first = points[-3][0]
            if obstructed and _fixed_texture([(t, im) for t, im in history if t <= first]):
                return True
            # The spare can already cover the corner at the first shared
            # sighting. Anchor all four corners up to the hand crossing.
            early = [(t, im) for t, im in history if t <= crossing]
            if len(early) < 2 or not _fixed_texture(early):
                return False
            # A light palm can hide the prop while carrying it back.
            # Require the first clear frame to match even faint detail.
            contact = next(j for j, (when, _) in enumerate(history) if when == exit_t)
            clear_at = contact + (1 if obstructed else 2)
            strip = np.s_[top:row + bottom, side]
            change = cv2.absdiff(before[strip], history[clear_at][1][strip])
            if np.count_nonzero(change >= _CONTRAST / 4) >= _MIN_AREA:
                return False
            border = slice(0, r) if arc.bx < 0 else slice(-r, None)
            return _stays_out(samples, i, border, 2 * wait, max_gap)
    return False


def _late_exit_clears(
    samples: list[_Frame], i: int, points: list[tuple[float, float, float]],
    arc: Arc, cfg: AnalyzeConfig, max_gap: float,
) -> bool:
    """A fast save can clear the narrow edge strip between two pictures."""
    height, width = samples[0][1].shape
    radius = round(cfg.link_max_dist * max(width, height))
    band = slice(0, 2 * radius) if arc.bx < 0 else slice(-1, -2 * radius - 1, -1)
    before = samples[0][1][:, band]
    (t0, _, y0), (t1, x1, y1) = points[-2:]
    inward = x1 if arc.bx < 0 else 1 - x1
    # Check the whole reachable band for a second patch or a faint
    # hand. Allow one shrinking sliver following the measured fall.
    contrast = _CONTRAST / 4
    last = i
    for j in (i, i + 1):
        t, image = samples[j]
        if t - t1 > max_gap:
            return False
        changed = cv2.absdiff(before, image[:, band]) >= contrast
        count = np.count_nonzero(changed)
        if j > i and count < _MIN_AREA:
            break
        _, _, boxes, centers = cv2.connectedComponentsWithStats(changed.astype(np.uint8))
        if len(boxes) == 1:
            return False
        patch = 1 + np.argmax(boxes[1:, 4])
        x, y, w, h, area = boxes[patch]
        if (x != 0 or y + h >= height or max(w, h) > radius
                or area < _MIN_AREA or count - area >= _MIN_AREA):
            return False
        if j == i:
            if not (inward * width < w and y <= y1 * height < y + h):
                return False
            initial_width, initial_area = w, area
        else:
            u, v = (centers[patch] + .5) / (width, height)
            expected = y1 + (t - t1) * ((y1 - y0) / (t1 - t0) + arc.ay * (t - t0))
            if (w >= initial_width or area >= initial_area or u >= inward or v <= y1
                    or abs(v - expected) > cfg.resid_tol
                    or hypot(u - inward, v - y1) > cfg.link_max_dist):
                return False
            last = j
    # Watch for a delayed return at any height until confirmation.
    return _stays_out(samples, last, band, cfg.min_duration, max_gap, contrast=contrast)


def _slower_exit(points: list[tuple[float, float, float]], arc: Arc, crossing: float,
                 tol: float, min_duration: float) -> bool:
    """A glancing contact can redirect the ball but cannot change gravity."""
    descent = [(t, x, y) for t, x, y in points if t >= crossing]
    if len(descent) < 3:
        return False
    start, x0, y0 = descent[0]
    end, x1, y1 = descent[-1]
    span = end - start
    if (span < min_duration or y1 >= arc.y_at(end) - tol
            or abs(x1 - x0) <= abs(arc.bx) * span + tol):
        return False

    # Between two sightings, a free ball bows above the straight line
    # by a known amount. A uniform carry should fit the line better.
    straight = falling = 0.
    contact = (crossing, arc.x_at(crossing), arc.y_at(crossing))
    for t, x, y in [contact, *descent[1:-1]]:
        f = (t - start) / span
        line = y0 + (y1 - y0) * f
        expected = line - arc.ay * (t - start) * (end - t)
        if abs(x - (x0 + (x1 - x0) * f)) > tol or abs(y - expected) > tol:
            return False
        if t > crossing:
            straight += (y - line) ** 2
            falling += (y - expected) ** 2
    return bool(falling < straight)


def _covers_fit(
    labels: np.ndarray, patch: int, arc: SupportedArc, t: float, tol: float,
) -> bool:
    """Require a single patch containing the detection and a pixel close to the fit."""
    h, w = labels.shape
    if not any(abs(s - t) <= .001 and 0 <= x < 1 and 0 <= y < 1
               and labels[int(y * h), int(x * w)] == patch for s, x, y in arc._members):
        return False
    rows, cols = np.nonzero(labels == patch)
    return bool(np.any(np.hypot((cols + .5) / w - arc.x_at(t),
                                (rows + .5) / h - arc.y_at(t)) <= tol))


def bottom_exit(
    samples: list[_Frame], contrast: deque[_Frame], colors: np.ndarray,
    arc: SupportedArc, crossing: float, cfg: AnalyzeConfig,
) -> bool:
    """Trace one isolated color from the incoming arc to a visible bottom exit."""
    if len(samples) < max(3, cfg.min_points) or not any(
        t > crossing and cv2.countNonZero(cv2.LUT(im[-1:], colors)) for t, im in samples
    ):
        return False
    step = median(b[0] - a[0] for a, b in pairwise(samples))
    max_gap = min(1.5 * step, cfg.min_duration / 2)
    if any(not 0 < b[0] - a[0] <= max_gap for a, b in pairwise(samples)):
        return False
    frames = list(contrast)[-len(samples):]
    if len(frames) != len(samples) or any(a[0] != b[0] for a, b in zip(frames, samples, strict=True)):
        return False
    height, width = samples[0][1].shape
    path = []
    contact = None
    used_patch = False
    disturbances = []
    prev = None
    for i, (t, image) in enumerate(samples):
        mask = cv2.LUT(image, colors)
        _, labels, boxes, centers = cv2.connectedComponentsWithStats(mask)
        patches = [j for j in range(1, len(boxes)) if boxes[j, 4] >= _MIN_AREA]
        if len(patches) != 1:
            return False
        j = patches[0]
        left, top, w, h, _ = boxes[j]
        x, y = (centers[j] + .5) / (width, height)
        if left == 0 or left + w == width or max(w / width, h / height) > cfg.link_max_dist:
            return False
        if t < crossing and hypot(x - arc.x_at(t), y - arc.y_at(t)) > cfg.resid_tol:
            # One noisy center can fall outside the fit even when the ball
            # overlaps it. Require ordinary centers on both sides before contact.
            if (used_patch or prev is None or samples[i + 1][0] >= crossing
                    or not _covers_fit(labels, j, arc, t, cfg.resid_tol)
                    or _moving_detail(_surround_change(frames, i, left, top, w, h))):
                return False
            used_patch = True
        if prev is not None:
            u, v = prev
            if y <= v or hypot(x - u, y - v) > cfg.link_max_dist:
                return False
        prev = (x, y)
        if t >= crossing:
            if not path:
                # Require a unique incoming detection on the colored
                # component before using this picture as a join.
                seen = [(u, v) for s, u, v in arc._members if abs(s - t) <= .001]
                if len(seen) == 1:
                    u, v = seen[0]
                    if 0 <= u < 1 and 0 <= v < 1 and labels[int(v * height), int(u * width)] == j:
                        contact = (u, v)
            # A palm moving with the ball can carry it out of view.
            # Look for moving detail just outside the colored patch.
            box = left, top, w, h
            change = _surround_change(frames, i, *box)
            if contact is not None:
                # With no agreement at the hand line, even a thin
                # fingertip moving beside the ball can mean a carry.
                # Keep connected detail before erosion removes it.
                weak = (change >= _CONTRAST / 4).astype(np.uint8)
                _, _, detail, _ = cv2.connectedComponentsWithStats(weak)
                if np.any(detail[1:, cv2.CC_STAT_AREA] >= _MIN_AREA):
                    contact = None
            if _moving_detail(change):
                disturbances.append((i, box, change))
            path.append((t, x, y, 1.))
        if top + h == height:
            break
    else:
        return False

    # A colored fingertip can also pull back briefly. A separate ball
    # must keep rising up to the falling ball's first edge contact.
    for start, box, change in disturbances:
        if not _rising_spare(samples[start:i + 1], colors, box, change):
            return False

    # A graze can change lateral speed. The new path must still fall from
    # the hand under the incoming gravity.
    if (len(path) < max(3, cfg.min_points) or t - crossing < cfg.min_duration
            or y - arc.y_at(crossing) <= 2 * FLOOR_MARGIN
            or samples[-1][0] - t < cfg.min_duration):
        return False
    tail = fit_arc(np.array(path))
    if (tail.vy_at(crossing) <= 0 or abs(tail.ay - arc.ay) > _GRAVITY_BAND * arc.ay
            or any(hypot(tail.x_at(s) - u, tail.y_at(s) - v) > cfg.resid_tol for s, u, v, _ in path)):
        return False
    if hypot(tail.x_at(crossing) - arc.x_at(crossing),
             tail.y_at(crossing) - arc.y_at(crossing)) > cfg.resid_tol:
        # A graze between pictures can change the velocity before
        # the first visible point below the hand. Check continuity on
        # that picture instead of extrapolating through the deflection.
        if contact is None:
            return False
        when, u, v, _ = path[0]
        points = [contact, (u, v), (arc.x_at(when), arc.y_at(when)),
                  (tail.x_at(when), tail.y_at(when))]
        if any(dist(a, b) > cfg.resid_tol for a, b in combinations(points, 2)):
            return False
    # The center can leave one frame before the trailing edge. Only
    # follow a shrinking patch on the predicted path. At most half the
    # disk should remain once its center is below the picture.
    radius = h / (2 * height)
    if tail.y_at(samples[i + 1][0]) < 1 + radius:
        i += 1
        last, image = samples[i]
        if (tail.y_at(last) < 1 or samples[-1][0] - last < cfg.min_duration
                or tail.y_at(samples[i + 1][0]) < 1 + radius):
            return False
        mask = cv2.LUT(image, colors)
        _, _, remaining, _ = cv2.connectedComponentsWithStats(mask)
        pieces = [box for box in remaining[1:] if box[4] >= _MIN_AREA]
        if len(pieces) != 1:
            return False
        x0, y0, dx, dy, area = pieces[0]
        if (y0 + dy != height or x0 == 0 or x0 + dx == width
                or dx > w or 2 * dy > h or area >= boxes[j, 4]
                or not x0 <= tail.x_at(last) * width < x0 + dx
                or abs(y0 / height - (tail.y_at(last) - radius)) > cfg.resid_tol
                or not _edge_clears(frames, i, x0, y0, dx, cfg)):
            return False
    # A low save may clip the frame and come back up. Require clear
    # pictures through confirmation, including the original hand.
    return (_fixed_texture(frames[:i + 2])
            and all(cv2.countNonZero(cv2.LUT(image, colors)) < _MIN_AREA for _, image in samples[i + 1:]))


def _edge_clears(
    frames: list[_Frame], i: int, x: int, y: int, w: int, cfg: AnalyzeConfig,
) -> bool:
    """A hand can hide the remaining color while lifting a low save."""
    height, width = frames[i][1].shape
    # Keep watching a full neighborhood even as the visible patch shrinks.
    reach = round(cfg.link_max_dist * max(width, height))
    top, left = max(0, y - reach), max(0, x - reach)
    edge = np.s_[top:, left:x + w + reach]
    before = frames[0][1][edge]
    for j in range(i, len(frames)):
        if frames[j][0] - frames[i][0] > cfg.min_duration:
            break
        change = cv2.absdiff(before, frames[j][1][edge])
        if j == i:
            change[max(0, y - top - 1):, max(0, x - left - 1):x - left + w + 1] = 0
        if _moving_detail(change):
            return False
    return True


def _surround_change(frames: list[_Frame], i: int, x: int, y: int, w: int, h: int) -> np.ndarray:
    left, top = max(0, x - w), max(0, y - h)
    region = np.s_[top:y + 2 * h, left:x + 2 * w]
    image = frames[i][1][region]
    change = cv2.min(cv2.absdiff(image, frames[0][1][region]),
                     cv2.absdiff(image, frames[-1][1][region]))
    # Exclude the patch and its one-pixel rim.
    change[max(0, y - top - 1):y - top + h + 1, max(0, x - left - 1):x - left + w + 1] = 0
    return change


def _rising_spare(
    samples: list[_Frame], colors: np.ndarray, box: tuple[int, int, int, int], change: np.ndarray,
) -> bool:
    """Can a separate rising ball account for the motion near the fall?"""
    # Require both colors in view for two steps of the rise.
    if len(samples) < 3:
        return False
    x, y, w, h = box
    left, top = max(0, x - w), max(0, y - h)
    rows, cols = change.shape
    hue = samples[0][1][top:top + rows, left:left + cols]
    moving = hue[(change >= _CONTRAST) & (hue < 180) & (colors[hue] == 0)]
    if len(moving) < _MIN_AREA:
        return False
    # Use the same hue tolerance as the incoming ball. Overlapping
    # ranges cannot establish which one fell.
    peak = int(np.bincount(moving).argmax())
    band = np.count_nonzero(colors) // 2
    other = np.zeros_like(colors)
    other[np.arange(peak - band, peak + band + 1) % 180] = 1
    if np.any(other & colors):
        return False

    # Start around the entire surround, then follow the rising patch.
    radius = 3 * max(w, h)
    cx, cy = x + w // 2, y + h // 2
    previous = None
    for _, frame in samples:
        x0, y0 = max(0, cx - radius), max(0, cy - radius)
        patch = frame[y0:cy + radius, x0:cx + radius]
        _, labels, boxes, positions = cv2.connectedComponentsWithStats(cv2.LUT(patch, other))
        ids = [j for j in range(1, len(boxes)) if boxes[j, 4] >= _MIN_AREA]
        if len(ids) != 1:
            return False
        j = ids[0]
        u, v, sw, sh, _ = boxes[j]
        if (u == 0 or v == 0 or u + sw == patch.shape[1] or v + sh == patch.shape[0]
                or sw > w + 2 or sh > h + 2):
            return False
        spare = cv2.dilate((labels == j).astype(np.uint8), None)
        if np.any(spare & cv2.LUT(patch, colors)):
            return False
        sx, sy = positions[j] + (x0, y0)
        if previous is None:
            # Recheck the same neighborhood, excluding only the spare
            # and its one-pixel rim. A moving hand still vetoes.
            mask = spare[top - y0:top - y0 + rows, left - x0:left - x0 + cols]
            if _moving_detail(np.where(mask, 0, change)):
                return False
            start_y = sy
        else:
            px, py = previous
            if sy >= py or hypot(sx - px, sy - py) > max(w, h):
                return False
        previous = sx, sy
        radius = 2 * max(w, h)
        cx, cy = round(sx), round(sy)
    return start_y - sy >= h


def _moving_detail(change: np.ndarray) -> bool:
    if np.count_nonzero(change >= _CONTRAST) >= _MIN_AREA:
        return True
    # A low-contrast hand can move with the ball. Use the same noise
    # floor as the camera check, ignoring thin compression artifacts.
    return np.count_nonzero(cv2.erode(change, None) >= _CONTRAST / 4) >= _MIN_AREA


class FallThrough:
    """Short, bounded contrast history for the experimental paired matcher."""

    def __init__(self, config: RealtimeConfig):
        self.config = config
        self.frames: deque[_Frame] = deque()

    def observe(self, frame: np.ndarray, t: float) -> None:
        # The darkest channel also picks up saturated props against light walls.
        b, g, r = cv2.split(frame)
        image = cv2.min(cv2.min(b, g), r)
        if self.frames and (t <= self.frames[-1][0] or image.shape != self.frames[-1][1].shape):
            self.frames.clear()
        self.frames.append((t, image))
        while self.frames and (self.frames[0][0] < t - self.config.window_s
                               or len(self.frames) * image.nbytes > 32 * 1024**2):
            self.frames.popleft()

    def continues(self, arc: Arc, crossing: float) -> bool:
        cfg = self.config.analyze
        if not (arc.ay > 0 and arc.t_start < arc.apex_t() < arc.t_end and arc.bx != 0
                and abs(arc.t_end - crossing) < cfg.min_duration):
            return False
        samples = [(t, im) for t, im in self.frames if arc.t_end - cfg.min_duration < t]
        end = next((i for i, (t, _) in enumerate(samples) if abs(t - arc.t_end) <= .001), -1)
        if end < 2 or samples[0][0] >= crossing:
            return False
        radius = round(cfg.link_max_dist * max(samples[0][1].shape))
        wait = cfg.min_duration / 2
        step = median(samples[j][0] - samples[j - 1][0] for j in range(1, end + 1))
        max_gap = min(wait, 1.5 * step)
        points: list[tuple[float, float, float]] = []
        deflected = at_edge = False
        for i in range(end - 1, len(samples) - 1):
            t = samples[i][0]
            if max(t - samples[i - 1][0], samples[i + 1][0] - t) > max_gap:
                return False
            # Anchor two observations on the fit. A graze may change lateral
            # speed, but the ball must keep descending under the fitted gravity.
            x = arc.x_at(t)
            slower_y = None
            if len(points) >= 2:
                t0, x0, y0 = points[-2]
                t1, x1, y1 = points[-1]
                x = x1 + (x1 - x0) * (t - t1) / (t1 - t0)
                if t1 >= crossing:
                    # Extrapolate the last two sightings with the incoming
                    # gravity. This allows a change in speed at the hand.
                    slope = (y1 - y0) / (t1 - t0)
                    slower_y = y1 + (t - t1) * (slope + arc.ay * (t - t0))
            patch = _passing_patch(samples, i, arc, x, cfg.resid_tol, radius, wait, slower_y=slower_y)
            if patch is None:
                return False
            u, v, touches_side = patch
            if points and (v <= points[-1][2] or (u - points[-1][1]) * arc.bx <= 0):
                return False
            if at_edge and not touches_side:
                return False
            deflected = deflected or arc.y_at(t) - v > cfg.resid_tol
            points.append((t, u, v))
            if touches_side:
                if v - arc.y_at(crossing) <= 2 * FLOOR_MARGIN:
                    if not deflected:
                        return False
                    # A slower ball can still be visible on the next frame.
                    at_edge = True
                    continue
                if deflected and not _slower_exit(points, arc, crossing, cfg.resid_tol, cfg.min_duration):
                    return False
                height = samples[i][1].shape[0]
                if round(arc.y_at(t) * height) >= height:
                    if not deflected or not _late_exit_clears(samples, i, points, arc, cfg, max_gap):
                        return False
                return (len(points) >= cfg.min_points and t - crossing >= cfg.min_duration
                        and _clear_background(samples, arc, crossing, cfg.resid_tol, points,
                                              wait, max_gap, cfg.link_max_dist))
        return False
