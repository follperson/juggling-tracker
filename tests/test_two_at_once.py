"""Two balls thrown at the same time are two flights. Two boxes on one ball are one."""
import json
import math
import random
from collections import Counter

import pytest
from typer.testing import CliRunner

from juggletrack.analyze import analyze_detections
from juggletrack.arcs.extract import (
    ball_box, dedup_parallel_arcs, extract_arcs, side_by_side, without_shadows,
)
from juggletrack.events.catches import derive_events, landing_catches
from juggletrack.events.runs import estimate_period, segment_runs
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.pipeline.realtime import RealtimeAnalyzer
from juggletrack.types import Arc, Detection, ThrowEvent
from tests.helpers import write_test_video

BALL_W, BALL_H = 0.022, 0.039  # 7 cm in a 16:9 picture 1.8 m high
PAIRS, BEAT, FLIGHT, G, HAND = 12, 0.95, 0.65, 5.45, 0.78
FRAME_RATES = [24.0, 30.0, 60.0]


def _pairs(apart, *, cross=False, fps=30.0, echo=False, boxes=True, balls=(0, 1), seen=None,
           hand=False, miss=False, sure=(0.9, 0.9), lag=0.0):
    """Both hands throw every BEAT seconds and carry the balls in between.

    ``seen`` limits ball 1 to that part of its flights. ``hand`` adds a box on the
    hand that threw ball 0. It swings up under the ball and is back sooner.
    With ``miss`` ball 1 falls on after its last flight. ``sure`` is the confidence
    of the boxes on each ball. Ball 1 leaves ``lag`` seconds after ball 0.
    """
    rng = random.Random(0)
    hands = (0.5 - apart / 2, 0.5 + apart / 2)
    box = dict(w=BALL_W, h=BALL_H) if boxes else {}
    dets = []
    for i in range(round(PAIRS * BEAT * fps)):
        for ball in (0, 1):
            n, s = divmod(i / fps - lag * ball, BEAT)
            here = hands[int(ball + n) % 2 if cross else ball]
            there = 1.0 - here if cross else here
            missed = miss and ball == 1 and n == PAIRS - 1
            if s <= FLIGHT or missed:
                x, y = here + (there - here) * s / FLIGHT, HAND - G / 2 * s * (FLIGHT - s)
            else:
                x, y = there, HAND + 0.03 * math.sin(math.pi * (s - FLIGHT) / (BEAT - FLIGHT))
            x, y = x + rng.gauss(0, 0.05 * BALL_W), y + rng.gauss(0, 0.05 * BALL_H)
            second = rng.random() < 0.8
            if ball not in balls or n < 0 or y > 1 or (
                    ball == 1 and seen and not seen[0] <= s / FLIGHT <= seen[1]):
                continue
            dets.append(Detection(frame_idx=i, t=i / fps, x=x, y=y, confidence=sure[ball], **box))
            if echo and second:
                dets.append(Detection(frame_idx=i, t=i / fps, x=x + 0.6 * BALL_W,
                                      y=y + 0.5 * BALL_H, confidence=0.3, **box))
        if hand:
            s, swing = i / fps % BEAT, 0.65 * FLIGHT
            y = HAND - 0.04 + G / 2 * (s - swing) * (s if s <= swing else 0.4 * (BEAT - s))
            dets.append(Detection(frame_idx=i, t=i / fps, x=hands[0] + rng.gauss(0, 0.05 * BALL_W),
                                  y=y + rng.gauss(0, 0.05 * BALL_H), confidence=0.5, **box))
    return dets


def _with_still_things(dets):
    """Two boxes on large things in the background, in every frame."""
    return dets + [
        Detection(frame_idx=i, t=i / 30, x=x, y=0.315, w=4 * BALL_W, h=4 * BALL_H, confidence=0.4)
        for i in range(max(d.frame_idx for d in dets) + 1) for x in (0.165, 0.795)]


def _offline(dets):
    return len(landing_catches(analyze_detections(dets)))


def _replay(dets, fps=30.0):
    frames = {}
    for d in dets:
        frames.setdefault(d.frame_idx, []).append(d)
    live = RealtimeAnalyzer()
    for i in range(max(frames) + round(2 * fps)):
        live.feed(frames.get(i, []), i / fps)
    return live, live.finalize()


def _live(dets, fps=30.0):
    _, state = _replay(dets, fps)
    return state.catches_total, state.drops_total


HANDS = [
    pytest.param(dict(apart=0.05), id="columns-0.05"),
    pytest.param(dict(apart=0.1), id="columns-0.10"),
    pytest.param(dict(apart=0.13), id="columns-0.13"),
    pytest.param(dict(apart=0.2), id="columns-0.20"),
    pytest.param(dict(apart=0.13, lag=0.05), id="late-0.13"),
    pytest.param(dict(apart=0.07, cross=True), id="crossing-0.07"),
    pytest.param(dict(apart=0.13, cross=True), id="crossing-0.13"),
]


@pytest.mark.parametrize("fps", FRAME_RATES)
@pytest.mark.parametrize("hands", HANDS)
def test_both_balls_count(hands, fps):
    assert _offline(_pairs(**hands, fps=fps)) == 2 * PAIRS


@pytest.mark.parametrize("hands", HANDS)
def test_both_balls_count_live(hands):
    assert _live(_pairs(**hands)) == (2 * PAIRS, 0)


@pytest.mark.parametrize("apart", [0.05, 0.13])
def test_a_second_box_on_one_ball_does_not_count(apart):
    dets = _pairs(apart, balls=(0,), echo=True)
    assert len(dets) > 1.5 * len(_pairs(apart, balls=(0,)))
    assert (_offline(dets), _live(dets)) == (PAIRS, (PAIRS, 0))


@pytest.mark.parametrize("apart", [0.1, 0.13])
def test_a_second_box_on_each_of_two_balls_does_not_count(apart):
    dets = _pairs(apart, echo=True)
    assert (_offline(dets), _live(dets)) == (2 * PAIRS, (2 * PAIRS, 0))


@pytest.mark.parametrize("hands", [dict(apart=0.07), dict(apart=0.2, lag=0.05)])
def test_both_last_catches_are_in_the_saved_streak(hands):
    """The first streak closes in the pause, the second one with the session."""
    dets = _pairs(**hands)
    pause = round(PAIRS * BEAT + 5) * 30
    later = [d.model_copy(update={"frame_idx": d.frame_idx + pause, "t": d.t + pause / 30})
             for d in dets]
    live, state = _replay(dets + later)
    first, second = live.run_records
    assert (first.catches, second.catches, state.catches_total) == (2 * PAIRS, 2 * PAIRS, 4 * PAIRS)
    assert (first.throws, second.throws) == (2 * PAIRS, 2 * PAIRS)
    last = (PAIRS - 1) * BEAT + FLIGHT + hands.get("lag", 0.0)
    assert first.last_catch_t == pytest.approx(last, abs=0.05)
    assert second.last_catch_t == pytest.approx(last + pause / 30, abs=0.05)


@pytest.mark.parametrize("apart", [0.07, 0.13])
def test_a_miss_does_not_hide_the_ball_caught_beside_it(apart):
    dets = _pairs(apart, miss=True)
    session = analyze_detections(dets)
    assert (len(landing_catches(session)), len(session.drops)) == (2 * PAIRS - 1, 1)
    assert _live(dets) == (2 * PAIRS - 1, 1)


def test_a_hand_that_swings_under_a_ball_does_not_count():
    dets = _pairs(0.2, balls=(0,), hand=True)
    assert (_offline(dets), _live(dets)) == (PAIRS, (PAIRS, 0))


@pytest.mark.parametrize("seen", [1.0, 0.8])
@pytest.mark.parametrize("apart", [2 * BALL_W, 4 * BALL_W])
def test_a_shadow_beside_the_ball_does_not_count(apart, seen):
    """It moves as a second ball would, but the detector is less sure of it.

    Offline this needs the test twice, because the step that adds missed
    flights proposes again what ``dedup_parallel_arcs`` dropped.
    """
    rng = random.Random(1)
    dets = [d for d in _pairs(apart, sure=(0.9, 0.3)) if d.confidence > 0.5 or rng.random() < seen]
    assert (_offline(dets), _live(dets)) == (PAIRS, (PAIRS, 0))


@pytest.mark.parametrize("known, sure, kept", [
    (1, (0.9, 0.3), [0]),
    (0, (0.9, 0.3), [0]),  # a missed ball and its shadow, both new
    (1, (0.3, 0.9), [0]),
    (1, (0.9, 0.8), [0, 1]),
    (2, (0.9, 0.3), [0, 1]),
])
def test_a_shadow_is_not_added_to_the_flights(known, sure, kept):
    flights = [_flight(0, 0.4), _flight(1, 0.4 + 3 * BALL_W)]
    dets = _boxes(*flights, sure=sure)
    assert [a.id for a in without_shadows(flights, known, dets)] == kept
    assert [a.id for a in without_shadows(flights, known, [])] == [0, 1]


def test_large_things_that_stand_still_do_not_hide_a_ball():
    """The size of a ball comes from the boxes that move."""
    dets = _with_still_things(_pairs(0.07))
    assert (_offline(dets), _live(dets)) == (2 * PAIRS, (2 * PAIRS, 0))


def test_without_boxes_close_balls_count_as_one():
    """Nothing shows the size of a ball, so the distance in the picture decides."""
    assert _offline(_pairs(0.07, boxes=False)) == PAIRS


def _flight(id, x, *, y=HAND, t_end=FLIGHT, n_points=20):
    return Arc(id=id, t_start=0.0, t_end=t_end, ay=G / 2, by=-G / 2 * FLIGHT, cy=y, bx=0.0,
               cx=x, n_points=n_points, rmse=0.003)


def _boxes(*flights, sure=(0.9, 0.9)):
    """A box on each flight in every frame."""
    return [Detection(frame_idx=i, t=i / 30, x=f.x_at(i / 30), y=f.y_at(i / 30), w=BALL_W, h=BALL_H,
                      confidence=c)
            for f, c in zip(flights, sure) for i in range(60) if f.t_start <= i / 30 <= f.t_end]


@pytest.mark.parametrize("widths, kept", [(1.3, [0]), (1.7, [0, 1])])
def test_the_gap_between_two_balls_is_measured_in_ball_widths(widths, kept):
    first = _flight(0, 0.4)
    across = _flight(1, 0.4 + widths * BALL_W, n_points=15)
    down = _flight(1, 0.4, y=HAND + widths * BALL_H, n_points=15)
    for second in (across, down):
        dets = _boxes(first, second)
        assert [a.id for a in dedup_parallel_arcs([first, second], dets=dets)] == kept
        assert [a.id for a in dedup_parallel_arcs([first, second])] == [0]


@pytest.mark.parametrize("sure, kept", [
    ((0.9, 0.7), [0, 1]), ((0.9, 0.5), [0]), ((0.5, 0.9), [0]), ((0.3, 0.3), [0, 1])])
def test_a_second_ball_is_about_as_sure_as_the_first(sure, kept):
    flights = [_flight(0, 0.4), _flight(1, 0.4 + 3 * BALL_W, n_points=15)]
    dets = _boxes(*flights, sure=sure)
    assert [a.id for a in dedup_parallel_arcs(flights, dets=dets)] == kept
    assert [a.id for a in dedup_parallel_arcs(flights, dets=dets[::-1])] == kept


def test_a_piece_without_its_top_is_no_second_ball():
    first, piece = _flight(0, 0.4), _flight(1, 0.5, t_end=0.45 * FLIGHT, n_points=8)
    assert [a.id for a in dedup_parallel_arcs([first, piece], dets=_boxes(first, piece))] == [0]


@pytest.mark.parametrize("piece", [
    pytest.param(dict(t_end=0.45 * FLIGHT), id="rise"),
    pytest.param(dict(t_start=0.55 * FLIGHT, t_end=FLIGHT, by=0.05 * G * FLIGHT,
                      cy=HAND - 0.55 * 0.45 * G / 2 * FLIGHT**2), id="fall"),
    pytest.param(dict(ay=-1.0, by=FLIGHT, cy=0.5), id="upside-down"),
])
@pytest.mark.parametrize("together", [False, True])
def test_only_flights_that_show_their_top_are_two_balls(piece, together):
    other = _flight(1, 0.5).model_copy(update=piece)
    assert not side_by_side(_flight(0, 0.4), other, (BALL_W, BALL_H), together=together)


def test_the_order_of_two_flights_seen_for_equally_long_does_not_matter():
    """Both are thrown at once. The second is seen later, and it falls past the hand."""
    late = 0.2 * FLIGHT
    caught, missed = _flight(0, 0.4), _flight(1, 0.4 + 4 * BALL_W)
    missed = missed.model_copy(update=dict(
        t_start=late, t_end=late + FLIGHT, by=missed.by + G * late, cy=missed.y_at(late)))
    ball = (BALL_W, BALL_H)
    assert side_by_side(caught, missed, ball, together=True)
    assert side_by_side(missed, caught, ball, together=True)


def test_a_flight_that_ends_in_the_air_beside_a_whole_one_does_not_move_the_hands():
    dets = _pairs(0.1, seen=(0.1, 0.9))
    session = analyze_detections(dets)
    assert len(session.arcs) == 2 * PAIRS
    assert session.hand_line_y == pytest.approx(HAND, abs=0.02)


@pytest.mark.parametrize("start, end, back, overlap, together", [
    (0.1, 1.1, 1.0, True, True),
    (0.4, 1.4, 1.0, False, False),
    (0.0, 0.7, 0.7, True, False),  # a hand that is back before the ball
    (0.0, 1.6, 1.0, True, True),  # a missed ball that falls on
])
def test_flights_side_by_side_share_most_of_their_time(start, end, back, overlap, together):
    """The second flight is back at the height of its throw after ``back`` flight times."""
    first, second = _flight(0, 0.4), _flight(1, 0.4 + 2 * BALL_W)
    second.t_start, second.t_end = start * FLIGHT, end * FLIGHT
    second.by = -G / 2 * back * FLIGHT
    ball = (BALL_W, BALL_H)
    assert side_by_side(first, second, ball) is overlap
    assert side_by_side(first, second, ball, together=True) is together
    kept = dedup_parallel_arcs([first, second], dets=_boxes(first, second), traj_tol=0.2)
    assert len(kept) == 2 - (overlap and not together)


def test_ball_box_ignores_detections_without_a_box():
    dets = _pairs(0.1)
    assert ball_box(dets + _pairs(0.1, boxes=False)) == (BALL_W, BALL_H)
    assert ball_box(_pairs(0.1, boxes=False)) is None


@pytest.mark.parametrize("seen", [None, (0.25, 0.75)])
def test_balls_from_close_hands_are_not_joined_into_one_flight(seen):
    arcs = extract_arcs(_pairs(0.05, seen=seen))
    assert len(arcs) == 2 * PAIRS
    assert all(min(abs(a.x_at(a.apex_t()) - x) for x in (0.475, 0.525)) < 0.2 * BALL_W for a in arcs)


@pytest.mark.parametrize("times, period", [
    ([0.0, 0.02, 0.9, 0.93, 1.8, 1.8], 0.875),  # both hands throw together
    ([0.0, 0.2, 0.4, 0.6], 0.2),  # a fast pattern
    ([0.0, 0.01, 5.0, 5.01], 0.5),  # one gap does not show the usual one
    ([0.0, 1.7], 0.5),
    ([0.0, 0.03, 1.7], 0.85),  # half of the wait, so the late ball stays in the run
])
def test_balls_thrown_together_are_one_throw_of_the_period(times, period):
    throws = [ThrowEvent(t=t, x=0.5, arc_id=i) for i, t in enumerate(times)]
    assert estimate_period(throws) == pytest.approx(period)


@pytest.mark.parametrize("times, period", [
    ([0.0, 0.01, 0.02], None),  # three balls in one moment
    ([0.0, 0.03, 1.7], 1.67),  # a pair and one late ball
])
def test_three_throws_are_one_run(times, period):
    arcs = [_flight(i, 0.2 + 0.2 * i).model_copy(update=dict(t_start=t, t_end=t + FLIGHT))
            for i, t in enumerate(times)]
    [run] = segment_runs(arcs, *derive_events(arcs, HAND), HAND)
    assert (run.throws, run.catches) == (3, 3)
    assert run.period_s == (period and pytest.approx(period, abs=0.02))


def test_a_run_of_double_throws_has_the_time_between_them_as_period():
    [run] = analyze_detections(_pairs(0.2)).runs
    assert (run.throws, run.catches) == (2 * PAIRS, 2 * PAIRS)
    assert run.period_s == pytest.approx(BEAT, abs=0.02)


def test_label_boxes_both_balls(tmp_path):
    from juggletrack.cli import app

    dets = _with_still_things(_pairs(0.07))
    video, replay, out = tmp_path / "pairs.mp4", tmp_path / "dets.jsonl", tmp_path / "labels"
    write_test_video(video, n_frames=max(d.frame_idx for d in dets) + 1, fps=30.0)
    save_detections_jsonl(dets, replay)
    result = CliRunner().invoke(app, [
        "label", str(video), "--out", str(out), "--detections", str(replay)])
    assert result.exit_code == 0, result.output
    coco = json.loads((out / "annotations.json").read_text())
    per_frame = Counter(Counter(a["image_id"] for a in coco["annotations"]).values())
    assert per_frame[2] > 0.9 * sum(per_frame.values())
