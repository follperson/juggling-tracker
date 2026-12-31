"""Turn the hand marks of the Meschke Juggling Data Set into ball boxes.

The data set gives one marked point per ball and frame. In most recordings the
marks sit a pixel or two beside the ball, and in some they belong to a
neighbouring frame. Nothing says how large the balls are. `measure_marks` finds
these three things for one recording by comparing its marks with the balls that
the picture shows in flight. `repaired_boxes` applies them to a frame.

A complete row of marks can still leave a ball out: two marks may sit on the same
flying ball while another ball has none. `frames_to_label` leaves such frames out,
and `UNUSABLE_RECORDINGS` names the recordings in which it happens all the time.

Marks are an array of shape (frames, balls, 2) in pixels, NaN where a ball has
no mark. Speeds are in pixels per frame.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from juggletrack.video.reader import VideoReader

# The label audit saw only recordings within these two limits.
MIN_BALLS = 60
MAX_ERROR = 4.5  # pixels

BACKGROUND_FRAMES = 45
MEASURED_FRAMES = 260
MIN_CONTRAST = 28  # grey levels between a ball and the still background

BOX_MARGIN = 2.0  # pixels added to the measured ball
MAX_GROWTH = 0.6  # a measured growth above this comes from a poor fit
CLIP_FROM = 0.45  # share of a ball in the picture from which its box is kept
DROP_BELOW = 0.08  # share up to which the ball counts as out of the picture

# Two marks on one flying ball: closer than this and both faster than this, in
# ball diameters, for so many frames in a row. The frames around them go too.
SAME_BALL_DISTANCE = 0.45
FLYING_SPEED = 0.3
SAME_BALL_FRAMES = 4
FRAMES_AROUND = 12
SAME_SPOT = 0.3  # two boxes closer than this share of their size show one ball
LEAST_MOTION = 0.12  # diameters per frame; below it nobody juggles

# They show balls held aside, marks beside the balls or a machine with loose balls.
# Found among 123 recordings, by eye or because a detector saw a ball without a
# mark in more than 30% of the pictures.
UNUSABLE_RECORDINGS = frozenset({
    "ss(4,2t)0_id_174", "ss3_id_987", "ss40[44]0_id_173", "ss645_id_092",
    "ss663_id_082", "ss6x4_id_124", "ss72727_id_095", "ss75751_id_004",
    "ss7070707_id_170", "ss861_id_887", "trick_5bHalfShower_id_085",
    "trick_6btransition_id_799", "trick_multi_id_175",
})

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class MarkFit:
    """How the marks of one recording relate to its balls."""

    balls: int  # how many balls in flight were measured
    lag: float = math.nan  # frames by which the marks trail the picture
    offset_x: float = math.nan  # pixels from the mark to a ball at rest
    offset_y: float = math.nan
    diameter: float = math.nan  # pixels
    growth: float = math.nan  # pixels of blur per pixel per frame of speed
    error: float = math.inf  # median distance from the repaired mark to the ball, pixels


def fit_problem(fit: MarkFit) -> str | None:
    """Why these marks cannot be repaired, or None when the fit can be trusted."""
    if fit.balls < MIN_BALLS:
        return f"only {fit.balls} balls could be measured, {MIN_BALLS} are needed"
    if not fit.error <= MAX_ERROR:
        return (f"repaired marks are still {fit.error:.1f} pixels away from the balls, "
                f"{MAX_ERROR} are allowed")
    return None


def measure_marks(marks: np.ndarray, video: VideoReader) -> MarkFit:
    """Compare the marks with the balls in flight that `video` shows.

    A ball in flight is what differs from the median picture near a mark. Balls
    close to another ball or joined to the juggler are left out.
    """
    rng = np.random.default_rng(0)  # the same recording always gets the same labels
    background = _still_background(video, _sample(rng, np.arange(len(marks)), BACKGROUND_FRAMES))
    reach = _search_reach(video.info.width)

    offsets, velocities, sizes = [], [], []
    inner_frames = np.arange(2, len(marks) - 2)  # a speed needs the marks before and after
    for index, frame in read_frames(video, _sample(rng, inner_frames, MEASURED_FRAMES)):
        difference = cv2.GaussianBlur(cv2.absdiff(frame, background).max(axis=2), (3, 3), 0)
        for ball, velocity in enumerate(_velocities(marks, index)):
            if not np.isfinite([marks[index, ball], velocity]).all():
                continue
            if _distance_to_next(marks[index], ball) < 2.2 * reach:
                continue
            blob = _ball_near(difference, marks[index, ball], reach)
            if blob is None:
                continue
            x, y, width, height = blob
            offsets.append((x + width / 2, y + height / 2) - marks[index, ball])
            velocities.append(velocity)
            sizes.append((width, height))

    if len(offsets) < MIN_BALLS:
        return MarkFit(balls=len(offsets))
    offsets, velocities, sizes = np.array(offsets), np.array(velocities), np.array(sizes)
    lag, rest = _fit_lag(offsets, velocities)
    diameter, growth = _fit_size(sizes, np.abs(velocities[:, 1]))
    left = offsets - (lag * velocities + rest)
    return MarkFit(
        balls=len(offsets), lag=lag, offset_x=float(rest[0]), offset_y=float(rest[1]),
        diameter=diameter, growth=growth, error=float(np.median(np.hypot(*left.T))),
    )


def frames_to_label(marks: np.ndarray, diameter: float) -> np.ndarray:
    """One flag per frame: a ball moves, and no two marks ride on one flying ball."""
    velocities = np.full_like(marks, np.nan)
    velocities[1:-1] = (marks[2:] - marks[:-2]) / 2
    moves = (np.abs(velocities) > LEAST_MOTION * diameter).any(axis=(1, 2))
    return moves & ~_doubly_marked(marks, diameter)


def repaired_boxes(
    marks: np.ndarray, fit: MarkFit, index: int, *, width: int, height: int,
) -> list[Box] | None:
    """The boxes of the balls in frame `index` as (left, top, width, height) in pixels.

    Balls on one spot, such as two in one hand, get one box.

    None when the frame cannot be labelled completely: a ball has no mark in it
    or in a frame next to it, or the picture edge cuts a ball so far that it is
    neither in the picture nor out of it.
    """
    if not 0 < index < len(marks) - 1 or not np.isfinite(marks[index - 1:index + 2]).all():
        return None
    velocities = _velocities(marks, index)
    centers = marks[index] + fit.lag * velocities + (fit.offset_x, fit.offset_y)
    growth = min(max(fit.growth, 0.0), MAX_GROWTH)
    sizes = fit.diameter + growth * np.abs(velocities) + BOX_MARGIN

    boxes = []
    for center, size in zip(centers, sizes):
        left, top = np.maximum(center - size / 2, 0.0)
        right, bottom = np.minimum(center + size / 2, (width, height))
        visible = max(0.0, right - left) * max(0.0, bottom - top) / size.prod()
        if visible >= CLIP_FROM:
            boxes.append((float(left), float(top), float(right - left), float(bottom - top)))
        elif visible > DROP_BELOW:
            return None
    return _one_box_per_spot(boxes)


def read_frames(video: VideoReader, indices: Iterable[int]) -> Iterator[tuple[int, np.ndarray]]:
    """The pictures with these indices in one pass, which ends with the last of them."""
    wanted = set(indices)
    if not wanted:
        return
    last = max(wanted)
    for index, _, frame in video.frames(wanted=lambda i, _: i in wanted):
        yield index, frame
        if index == last:
            return


def _doubly_marked(marks: np.ndarray, diameter: float) -> np.ndarray:
    step = np.diff(marks, axis=0, prepend=marks[:1])
    flying = np.hypot(step[..., 0], step[..., 1]) > FLYING_SPEED * diameter
    doubtful = np.zeros(len(marks), dtype=bool)
    for one, other in combinations(range(marks.shape[1]), 2):
        apart = np.hypot(*(marks[:, one] - marks[:, other]).T)
        together = (apart < SAME_BALL_DISTANCE * diameter) & flying[:, one] & flying[:, other]
        in_a_row = np.convolve(together, np.ones(SAME_BALL_FRAMES))[SAME_BALL_FRAMES - 1:]
        for start in np.flatnonzero(in_a_row == SAME_BALL_FRAMES):
            end = start + SAME_BALL_FRAMES + FRAMES_AROUND
            doubtful[max(0, start - FRAMES_AROUND):end] = True
    return doubtful


def _one_box_per_spot(boxes: list[Box]) -> list[Box]:
    """Of the boxes on one spot the largest, in the order of `boxes`."""
    kept: list[int] = []
    for i in sorted(range(len(boxes)), key=lambda i: -boxes[i][2] * boxes[i][3]):
        left, top, width, height = boxes[i]
        x, y = left + width / 2, top + height / 2
        if all(math.hypot((x - a - w / 2) / w, (y - b - h / 2) / h) > SAME_SPOT
               for a, b, w, h in (boxes[k] for k in kept)):
            kept.append(i)
    return [boxes[i] for i in sorted(kept)]


def _sample(rng: np.random.Generator, frames: np.ndarray, count: int) -> list[int]:
    return sorted(rng.choice(frames, min(count, len(frames)), replace=False).tolist())


def _still_background(video: VideoReader, indices: list[int]) -> np.ndarray:
    pictures = [frame for _, frame in read_frames(video, indices)]
    return np.median(np.stack(pictures), axis=0).astype(np.uint8)


def _search_reach(width: int) -> int:
    """Pixels around a mark in which its ball is looked for, about one large ball."""
    return int(0.075 * min(width, 480) * max(1.0, width / 720))


def _velocities(marks: np.ndarray, index: int) -> np.ndarray:
    return (marks[index + 1] - marks[index - 1]) / 2


def _distance_to_next(marks: np.ndarray, ball: int) -> float:
    others = np.delete(marks, ball, axis=0)
    others = others[np.isfinite(others).all(axis=1)]
    return min(np.hypot(*(others - marks[ball]).T), default=math.inf)


def _ball_near(difference: np.ndarray, mark: np.ndarray, reach: int) -> Box | None:
    """The changed area nearest to a mark, when it looks like a ball flying free."""
    side = 4 * reach
    left, top = (int(v) - 2 * reach for v in mark)
    window = difference[max(0, top):top + side, max(0, left):left + side]
    if window.shape != (side, side):
        return None
    changed = (window > MIN_CONTRAST).astype(np.uint8)
    count, _, areas, centers = cv2.connectedComponentsWithStats(changed)
    candidates = [i for i in range(1, count) if areas[i, cv2.CC_STAT_AREA] >= 20]
    if not candidates:
        return None
    nearest = min(candidates, key=lambda i: math.dist(centers[i], (side / 2, side / 2)))
    x, y, width, height, area = areas[nearest].tolist()
    touches_edge = x == 0 or y == 0 or x + width == side or y + height == side
    if touches_edge or area < 0.5 * width * height or max(width, height) > 2.2 * reach:
        return None
    return left + x, top + y, width, height


def _fit_lag(offsets: np.ndarray, velocities: np.ndarray) -> tuple[float, np.ndarray]:
    """Solve offset = lag * velocity + rest over both axes, without the outliers."""
    ones, zeros = np.ones(len(offsets)), np.zeros(len(offsets))
    known = np.concatenate([
        np.column_stack([velocities[:, 0], ones, zeros]),
        np.column_stack([velocities[:, 1], zeros, ones]),
    ])
    measured = np.concatenate([offsets[:, 0], offsets[:, 1]])
    used = np.ones(len(measured), dtype=bool)
    for _ in range(6):
        solution = np.linalg.lstsq(known[used], measured[used], rcond=None)[0]
        error = np.abs(measured - known @ solution)
        used = error < max(1.5, 3 * np.median(error))
    return float(solution[0]), solution[1:]


def _fit_size(sizes: np.ndarray, speed: np.ndarray) -> tuple[float, float]:
    """The ball's diameter, and how much motion blur lengthens it along its flight."""
    slow = speed <= np.quantile(speed, 0.35)
    diameter = float(np.median(sizes[slow, 0]))
    fast = speed > 3
    if fast.sum() <= 5:
        return diameter, 0.0
    return diameter, float(np.median((sizes[fast, 1] - diameter) / speed[fast]))
