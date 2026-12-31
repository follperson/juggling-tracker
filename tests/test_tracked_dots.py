import cv2
import numpy as np
import pytest

from juggletrack.pipeline.bridge import tracked
from juggletrack.types import Arc, Detection

WIDTH, HEIGHT = 160, 120
RADIUS = 4
CLOCKS = (0.0, 0.04, 0.075, 0.125, 0.166, 0.20, 0.24)
WITNESSES = (0, 1, 5, 6)
MARK = (0, 170, 255)


def scene(visibility="flight"):
    arc = Arc(
        id=0,
        t_start=0,
        t_end=CLOCKS[-1],
        ay=12,
        by=-2.88,
        cy=0.57,
        bx=2.7,
        cx=0.13,
        n_points=len(WITNESSES),
        rmse=0,
    )
    rng = np.random.default_rng(41)
    background = rng.integers(25, 220, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    centers = [(round(arc.x_at(t) * WIDTH), round(arc.y_at(t) * HEIGHT)) for t in CLOCKS]
    frames = []
    for idx, (clock, (x, y)) in enumerate(zip(CLOCKS, centers, strict=True)):
        frame = background.copy()
        if visibility == "held" or (visibility == "late_grip" and idx >= 3):
            cv2.rectangle(frame, (x - 9, y - 2), (x + 9, y + 10), (215, 240, 245), -1)
        if visibility == "offset" and idx == 3:
            x += 2
        if visibility == "static" and idx not in WITNESSES:
            x, y = centers[2]
        if visibility != "occluded" or idx != 3:
            cv2.circle(frame, (x, y), RADIUS, (245, 245, 245), -1)
        frames.append((idx, clock, frame))
    detections = [
        Detection(
            frame_idx=idx,
            t=CLOCKS[idx],
            x=centers[idx][0] / WIDTH,
            y=centers[idx][1] / HEIGHT,
            w=2 * RADIUS / WIDTH,
            h=2 * RADIUS / HEIGHT,
        )
        for idx in WITNESSES
    ]
    return frames, detections, arc, centers


def marked_frames(result):
    return [idx for idx, _, frame in result if np.any(np.all(frame == MARK, axis=2))]


def test_bridges_visible_flight_at_source_times_without_mutating_detections():
    frames, detections, arc, centers = scene()
    before = [d.model_dump() for d in detections]

    result = list(tracked(frames, detections, [0] * len(detections), {0: arc}, 0.95))

    assert [(idx, t) for idx, t, _ in result] == list(enumerate(CLOCKS))
    assert marked_frames(result) == [2, 3, 4]
    for idx, _, frame in result[2:5]:
        mark = np.argwhere(np.all(frame == MARK, axis=2))
        x, y = centers[idx]
        np.testing.assert_allclose(mark.mean(axis=0), (y, x), atol=1)
    assert [d.model_dump() for d in detections] == before


@pytest.mark.parametrize("visibility", ["held", "late_grip", "occluded", "static"])
def test_suppresses_marks_without_visible_free_flight(visibility):
    frames, detections, arc, _ = scene(visibility)

    result = list(tracked(frames, detections, [0] * len(detections), {0: arc}, 0.95))

    assert marked_frames(result) == []


@pytest.mark.parametrize(
    ("indices", "clearance", "expected"),
    [
        (range(7), 0, []),  # a thin finger follows the ball through the gap
        (range(3, 7), 0, [2]),  # contact halfway through the gap
        (range(1, 3), 0, [3, 4]),  # release after the first missing frame
        (range(2, 4), 0, [4]),  # a brief grip ends within the gap
        (range(3, 4), 0, [2, 3, 4]),  # a finger passes once
        (range(2, 5, 2), 0, [2, 3, 4]),  # two separate passes, no sustained contact
        (range(7), 4, [2, 3, 4]),  # nearby motion stays separate
    ],
)
def test_narrow_grip_during_missing_detections(indices, clearance, expected):
    frames, detections, arc, centers = scene()
    for i in indices:
        x, y = centers[i]
        start = (x, y + RADIUS + clearance)
        cv2.line(frames[i][2], start, (x, y + 4 * RADIUS), (112, 132, 145), 2)

    result = tracked(frames, detections, [0] * 4, {0: arc}, 0.95)
    assert marked_frames(result) == expected


def test_occupied_location_suppresses_only_its_mark():
    frames, detections, arc, centers = scene()
    x, y = centers[3]
    occupied = Detection(frame_idx=3, t=CLOCKS[3], x=x / WIDTH, y=y / HEIGHT)
    result = list(
        tracked(
            frames,
            [*detections, occupied],
            [0] * len(detections) + [-1],
            {0: arc},
            0.95,
        )
    )

    assert marked_frames(result) == [2, 4]


def test_overlapping_candidates_suppress_both_marks():
    frames, detections, arc, _ = scene()
    result = list(
        tracked(
            frames,
            detections * 2,
            [0] * len(detections) + [1] * len(detections),
            {0: arc, 1: arc.model_copy(update={"id": 1})},
            0.95,
        )
    )

    assert marked_frames(result) == []


def test_gap_without_a_decoded_endpoint_is_not_bridged():
    frames, detections, arc, _ = scene()
    result = list(tracked(frames[:5], detections, [0] * len(detections), {0: arc}, 0.95))

    assert [(idx, t) for idx, t, _ in result] == list(enumerate(CLOCKS[:5]))
    assert marked_frames(result) == []


def test_refines_an_interpolated_position_from_the_visible_ball():
    frames, detections, arc, centers = scene("offset")
    result = list(tracked(frames, detections, [0] * 4, {0: arc}, 0.95))
    mark = np.argwhere(np.all(result[3][2] == MARK, axis=2))
    x, y = centers[3]
    np.testing.assert_allclose(mark.mean(axis=0), (y, x + 2), atol=0.5)


@pytest.mark.parametrize("width", [0.0, 1e308])
def test_unusable_box_size_skips_the_gap(width):
    frames, detections, arc, _ = scene()
    detections[1].w = width
    assert marked_frames(tracked(frames, detections, [0] * 4, {0: arc}, 0.95)) == []


def test_owning_runs_hand_line_keeps_estimates_out_of_contact():
    frames, detections, arc, _ = scene()
    result = tracked(frames, detections, [0] * 4, {0: arc}, 0.95, hand_by_arc={0: 0.4})
    assert marked_frames(result) == []


@pytest.mark.parametrize("stop, late_endpoint, expected", [
    (.12, False, []), (.25, True, []), (.25, False, [2, 3, 4]),
])
def test_tracked_overlay_respects_observation_and_video_cutoffs(
    monkeypatch, tmp_path, stop, late_endpoint, expected,
):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from juggletrack.pipeline import overlay
    from juggletrack.types import SessionResult

    frames, detections, arc, _ = scene()
    if late_endpoint:
        # The sidecar places both witnesses before the cutoff but their
        # source images are outside the requested interval.
        frames = [(i, t if i < 5 else t + .07, image) for i, t, image in frames]
    original = [image.copy() for _, _, image in frames]
    reader = SimpleNamespace(info=SimpleNamespace(fps=25.), frames=lambda: iter(frames))
    monkeypatch.setattr(overlay, "VideoReader", lambda path: nullcontext(reader))
    saved = []

    def write(image, t):
        saved.append((len(saved), t, image))

    monkeypatch.setattr(overlay, "_timestamp_writer", lambda *args: nullcontext(write))
    session = SessionResult(arcs=[arc], hand_line_y=.95, meta={"analysis_to_s": stop})
    overlay.render_overlay(tmp_path / "src.mp4", session, tmp_path / "out.mp4",
                           detections=detections, dots="tracked")
    assert [t for _, t, _ in saved] == [t for _, t, _ in frames]
    assert all(np.array_equal(original[i], image) for i, t, image in saved if t >= stop)
    assert marked_frames(saved) == expected


@pytest.mark.parametrize(
    ("contact", "expected"),
    [(range(7), []), (range(1, 3), [3, 4]), (range(3, 7), [2]), (range(0), [2, 3, 4])],
)
def test_grip_with_a_noisy_strip_near_the_ball(contact, expected):
    frames, detections, arc, centers = scene()
    rng = np.random.default_rng(87)
    background = rng.integers(45, 95, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    for i, _, frame in frames:
        frame[:] = background
        x, y = centers[i]
        # A nearby finger keeps moving in the same direction after release.
        start = y + RADIUS if i in contact else y + 2 * RADIUS
        cv2.line(frame, (x, start), (x, y + 4 * RADIUS), (132, 152, 156), 2)
        if i in contact:
            # Vary one row between frames without breaking the grip.
            frame[y + 7, x - 1:x + 2] = (132 + (-25 if i % 2 else 25), 152, 156)
        cv2.circle(frame, (x, y), RADIUS, (245, 245, 245), -1)

    result = tracked(frames, detections, [0] * 4, {0: arc}, 0.95)
    assert marked_frames(result) == expected


def test_different_colored_balls_cross_without_a_grip():
    from juggletrack.pipeline.bridge import _has_grip

    # The two balls trade horizontal positions. The same gray background
    # reappears between them on opposite sides of the crossing.
    points = []
    for x, other in [(35, 29), (29, 35)]:
        frame = np.full((64, 64, 3), 148, dtype=np.uint8)
        cv2.circle(frame, (other, 22), 5, (48, 52, 62), -1, cv2.LINE_AA)
        cv2.circle(frame, (x, 35), 5, (80, 150, 200), -1, cv2.LINE_AA)
        points.append((frame, x, 35))

    assert not _has_grip(points[0], points[1], 5)
