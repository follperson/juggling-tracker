"""Two balls thrown at the same time are two flights. Two boxes on one ball are one."""
import json
import math
import random
from collections import Counter

import pytest
from typer.testing import CliRunner

from juggletrack.analyze import (
    AnalyzeConfig, _events_from_arcs, _keeps_events, _with_second_balls, analyze_detections,
)
from juggletrack.arcs.extract import (
    ball_box, dedup_parallel_arcs, extract_arcs, second_flights, shows_copies, side_by_side,
    without_repeats, without_shadows,
)
from juggletrack.events.catches import derive_events, landing_catches
from juggletrack.events.runs import estimate_period, segment_runs
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.pipeline.realtime import RealtimeAnalyzer
from juggletrack.types import Arc, Detection, DropEvent, Run, SessionResult, ThrowEvent
from tests.helpers import write_test_video

BALL_W, BALL_H = 0.022, 0.039  # 7 cm in a 16:9 picture 1.8 m high
PAIRS, BEAT, FLIGHT, G, HAND = 12, 0.95, 0.65, 5.45, 0.78
FRAME_RATES = [24.0, 30.0, 60.0]


def _pairs(apart, *, cross=False, fps=30.0, echo=False, boxes=True, balls=(0, 1), seen=None,
           hand=False, miss=False, sure=(0.9, 0.9), lag=0.0, uneven=0.015):
    """Both hands throw every BEAT seconds and carry the balls in between.

    ``seen`` limits ball 1 to that part of its flights. ``hand`` adds a box on the
    hand that threw ball 0. It swings up under the ball and is back sooner.
    With ``miss`` ball 1 falls on after its last flight. ``sure`` is the confidence
    of the boxes on each ball. Ball 1 leaves ``lag`` seconds after ball 0, give or
    take ``uneven``. In the labelled clips two such balls are about 10 ms apart.
    """
    rng, hand_rng = random.Random(0), random.Random(3)
    late = [lag + hand_rng.uniform(-uneven, uneven) for _ in range(PAIRS)]
    hands = (0.5 - apart / 2, 0.5 + apart / 2)
    box = dict(w=BALL_W, h=BALL_H) if boxes else {}
    dets = []
    for i in range(round(PAIRS * BEAT * fps)):
        for ball in (0, 1):
            n, s = divmod(i / fps, BEAT)
            if ball:
                s -= late[int(n)]
                if s < 0:
                    n, s = n - 1, s + BEAT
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


def _replay(dets, fps=30.0, on_catch=None):
    frames = {}
    for d in dets:
        frames.setdefault(d.frame_idx, []).append(d)
    live = RealtimeAnalyzer()
    live.on_catch_confirmed = on_catch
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
    pytest.param(dict(apart=0.2, cross=True, lag=0.05, uneven=0.01), id="crossing-0.20"),
]


@pytest.mark.parametrize("fps", FRAME_RATES)
@pytest.mark.parametrize("hands", HANDS)
def test_both_balls_count(hands, fps):
    assert _offline(_pairs(**hands, fps=fps)) == 2 * PAIRS


@pytest.mark.parametrize("hands", HANDS)
def test_both_balls_count_live(hands):
    assert _live(_pairs(**hands)) == (2 * PAIRS, 0)


@pytest.mark.parametrize("apart", [0.08, 0.09])
def test_close_hands_that_throw_a_moment_apart_count_live(apart):
    """As one throw they would give the streak its beat a second earlier. The first ball
    then counts before the second one lands, and hides it."""
    assert _live(_pairs(apart, lag=0.09)) == (2 * PAIRS, 0)


@pytest.mark.parametrize("fps", FRAME_RATES)
def test_most_balls_that_meet_in_the_air_count(fps):
    """Near the top both flights share boxes, and a flight can join the two balls."""
    assert 1.6 * PAIRS < _offline(_pairs(0.13, cross=True, fps=fps)) <= 2 * PAIRS


@pytest.mark.parametrize("sure", [1.0, 0.6, 0.45])
@pytest.mark.parametrize("apart", [0.08, 0.13])
def test_a_ball_seen_less_surely_counts_with_two_balls_in_each_hand(apart, sure):
    """The detector is rarely equally sure of two real balls. Here the count without
    the test for shadows is right already, and it must not get worse."""
    rng, dets, beat, flight = random.Random(0), [], 0.48, 0.75
    for i in range(round((PAIRS * beat + 1) * 30)):
        for hand in (0, 1):
            for n in range(PAIRS):
                s = i / 30 - n * beat
                if 0 <= s <= flight:
                    dets.append(Detection(
                        frame_idx=i, t=i / 30, x=0.5 + (hand - 0.5) * apart + rng.gauss(0, 0.001),
                        y=HAND - G / 2 * s * (flight - s) + rng.gauss(0, 0.002), w=BALL_W, h=BALL_H,
                        confidence=0.9 * (sure if hand else 1.0)))
    assert _offline(dets) >= 2 * PAIRS - 1


@pytest.mark.parametrize("apart", [0.05, 0.13])
def test_a_second_box_on_one_ball_does_not_count(apart):
    dets = _pairs(apart, balls=(0,), echo=True)
    assert len(dets) > 1.5 * len(_pairs(apart, balls=(0,)))
    assert (_offline(dets), _live(dets)) == (PAIRS, (PAIRS, 0))


@pytest.mark.parametrize("widths", [0.9, 1.1, 1.3])
def test_a_steady_second_box_beside_a_large_ball_does_not_count(widths):
    """An upright picture, and a second box that is seen in each frame."""
    rng, dets, w, throws = random.Random(0), [], 0.07, 14
    for i in range(round(throws * BEAT * 30)):
        s, sure = i / 30 % BEAT, min(1.0, rng.gauss(0.85, 0.05))
        y = (HAND - G / 2 * s * (FLIGHT - s) if s <= FLIGHT
             else HAND + 0.03 * math.sin(math.pi * (s - FLIGHT) / (BEAT - FLIGHT)))
        dets += [Detection(frame_idx=i, t=i / 30, x=0.5 + dx * w + rng.gauss(0, 0.05 * w),
                           y=y + rng.gauss(0, 0.05 * BALL_H), w=w, h=BALL_H, confidence=c)
                 for dx, c in ((0, sure), (widths, 0.8 * sure))]
    assert (_offline(dets), _live(dets)) == (throws, (throws, 0))


@pytest.mark.parametrize("sure", [0.7, 0.9])
def test_a_reflection_seen_as_surely_as_the_ball_does_not_count(sure):
    """It keeps its gap to the ball. Two hands never throw that evenly."""
    assert _offline(_pairs(0.13, sure=(0.9, sure), uneven=0.0)) == PAIRS
    assert _offline(_pairs(0.13, sure=(0.9, sure))) == 2 * PAIRS


def _in_turn(*parts):
    """One recording of several parts, each (throws, boxes), with 4 s after each part."""
    dets, first = [], 0
    for throws, part in parts:
        last = round(throws * BEAT * 30)
        dets += [d.model_copy(update=dict(frame_idx=first + d.frame_idx, t=(first + d.frame_idx) / 30))
                 for d in part if d.frame_idx < last]
        first += last + 120
    return dets


@pytest.mark.parametrize("reflected", [4, 12])
@pytest.mark.parametrize("turn", [1, -1])
def test_a_reflection_in_one_run_does_not_decide_for_the_other(reflected, turn):
    """Neither run is judged by the pairs of the other, whichever has more."""
    parts = [(reflected, _pairs(0.13, uneven=0.0)), (8, _pairs(0.13))]
    assert _offline(_in_turn(*parts[::turn])) == reflected + 2 * 8


@pytest.mark.parametrize("uneven, counted", [(0.0, 0), (0.04, 4 * 4)])
def test_runs_too_short_to_tell_are_judged_together(uneven, counted):
    """Two throws are no run, and their reflections must not make one."""
    assert _offline(_in_turn(*[(2, _pairs(0.13, uneven=uneven))] * 4)) == counted


@pytest.mark.parametrize("apart", [0.12, 0.13])
def test_a_second_box_on_each_of_two_balls_does_not_count(apart):
    dets = _pairs(apart, echo=True)
    assert (_offline(dets), _live(dets)) == (2 * PAIRS, (2 * PAIRS, 0))


@pytest.mark.parametrize("hands", [dict(apart=0.07, uneven=0.01), dict(apart=0.2, lag=0.05)])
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


def _with_box_between(sure, on, second):
    """Two balls, and a box one ball width from ball ``on`` towards the other ball.

    The detector misses ball ``on`` in every eighth picture, so the second box
    has the longer flight. It is close enough to the other ball to be compared
    with it. The two balls are too far apart for that.
    """
    rng, towards = random.Random(1), (1 - 2 * on) * 0.069
    dets = []
    for d in _pairs(0.19, sure=sure):
        d = d.model_copy(update=dict(w=0.069, h=0.123))
        mine = (d.x > 0.5) == bool(on)
        if not mine or d.frame_idx % 8:
            dets.append(d)
        if mine:
            dets.append(d.model_copy(update=dict(
                x=d.x + towards + rng.gauss(0, 0.001), y=d.y + rng.gauss(0, 0.001),
                confidence=second)))
    return dets


BOX_BETWEEN = [
    pytest.param((0.9, 0.45), 0, 0.72, id="second-box-on-the-surer-ball"),
    pytest.param((0.45, 0.9), 1, 0.72, id="second-box-on-the-surer-ball-mirrored"),
    pytest.param((0.9, 0.9), 1, 0.4, id="shadow-of-one-ball"),
    pytest.param((0.9, 0.9), 0, 0.4, id="shadow-of-one-ball-mirrored"),
]


@pytest.mark.parametrize("sure, on, second", BOX_BETWEEN)
def test_a_box_between_two_balls_hides_neither(sure, on, second):
    caught = Counter()
    _, state = _replay(_with_box_between(sure, on, second),
                       on_catch=lambda catch, *_: caught.update([catch.x > 0.5]))
    assert caught == {False: PAIRS, True: PAIRS}
    assert state.drops_total == 0


@pytest.mark.parametrize("known, sure, kept", [
    (1, (0.9, 0.3), [0]),
    (0, (0.9, 0.3), [0]),  # a missed ball and its shadow, both new
    (1, (0.3, 0.9), [0]),  # one of the two counts already
    (1, (0.9, 0.8), [0, 1]),
    (2, (0.9, 0.3), [0, 1]),
])
@pytest.mark.parametrize("widths", [3, 10])
def test_a_shadow_is_not_added_to_the_flights(known, sure, kept, widths):
    """At 10 widths it is further away than two flights that count as one."""
    flights = [_flight(0, 0.4), _flight(1, 0.4 + widths * BALL_W)]
    dets = _boxes(*flights, sure=sure)
    assert [a.id for a in without_repeats(flights, known, dets)] == kept
    assert [a.id for a in without_repeats(flights, known, [])] == [0, 1][:max(known, 1)]


@pytest.mark.parametrize("widths, kept", [(1.3, [0]), (1.7, [0, 1])])
def test_a_second_box_is_not_added_to_the_flights(widths, kept):
    flights = [_flight(0, 0.4), _flight(1, 0.4 + widths * BALL_W)]
    assert [a.id for a in without_repeats(flights, 1, _boxes(*flights))] == kept


def test_a_flight_that_meets_few_boxes_is_not_added_beside_a_ball():
    ball, between = _flight(0, 0.4), _flight(1, 0.4 + 3 * BALL_W)
    dets = [d for i, d in enumerate(_boxes(ball, between)) if d.x < 0.41 or i % 3 == 0]
    dets += [d.model_copy(update={"x": 0.8}) for d in dets]
    assert [a.id for a in without_repeats([ball, between], 1, dets)] == [0]
    assert [a.id for a in without_repeats([between, ball], 1, dets)] == [1, 0]


def test_each_flight_takes_the_nearest_and_the_second_balls_are_left():
    balls = [_flight(0, 0.4), _flight(1, 0.5), _flight(2, 0.9)]
    dets = _boxes(*balls, sure=(0.9, 0.9, 0.9))
    near = _flight(7, 0.41)
    first, left = second_flights([near], balls, dets)
    assert (first, [a.id for a in left]) == ([near], [1, 2])
    # It joins two balls and lies on neither. A ball takes its place under its number.
    joined = _flight(7, 0.46)
    first, left = second_flights([joined], balls, dets)
    assert [(a.id, a.cx) for a in first] == [(7, 0.5)]
    assert [a.id for a in left] == [0, 2]
    # Without boxes nothing shows that it lies on neither.
    assert second_flights([joined], balls, [])[0] == [joined]
    # A flight at another time or place takes none.
    for update in (dict(t_start=2.0, t_end=2.6), dict(cx=0.7)):
        far = joined.model_copy(update=update)
        assert [a.id for a in second_flights([far], balls, dets)[1]] == [0, 1, 2]


def test_two_flights_of_one_place_take_two_balls():
    balls = [_flight(0, 0.4), _flight(1, 0.5)]
    dets = _boxes(*balls)
    # Both are nearest to the first ball. The nearer one takes it.
    assert second_flights([_flight(7, 0.42), _flight(8, 0.41)], balls, dets)[1] == []


def test_flights_are_matched_where_they_come_down():
    """Balls that cross swap places, and the catch is what counts."""
    balls = [_flight(0, 0.4), _flight(1, 0.5)]
    balls[0].bx, balls[1].bx = 0.1 / FLIGHT, -0.1 / FLIGHT
    caught = _flight(7, 0.5)  # leaves with ball 1 and comes down with ball 0
    assert [a.id for a in second_flights([caught], balls, _boxes(*balls))[1]] == [1]


@pytest.mark.parametrize("changes, copies", [
    ([0.0, 0.0], False),  # two pairs do not tell
    ([0.0, 0.0, 0.0], True),
    ([0.2, 0.2, 0.2], True),
    ([0.4, 0.4, 0.4], False),
    ([0.0, 0.0, 2.0, 2.0], True),
    ([0.0, 2.0, 2.0], False),
])
@pytest.mark.parametrize("widths", [3, 10])
def test_a_copy_keeps_its_gap_to_the_ball(changes, copies, widths):
    """``changes`` are in ball widths, from the throw to the catch."""
    flights = []
    for i, change in enumerate(changes):
        ball = _flight(2 * i, 0.4)
        copy = _flight(2 * i + 1, 0.4 + widths * BALL_W)
        copy.bx = change * BALL_W / FLIGHT
        flights += [a.model_copy(update=dict(t_start=i, t_end=i + FLIGHT)) for a in (ball, copy)]
    dets = [Detection(frame_idx=i, t=i / 30, x=f.x_at(i / 30), y=f.y_at(i / 30), w=BALL_W, h=BALL_H,
                      confidence=0.9)
            for f in flights for i in range(30 * len(changes)) if f.t_start <= i / 30 <= f.t_end]
    assert shows_copies(flights, dets) is copies
    assert not shows_copies(flights, [])


def _session(*starts, runs, drops=()):
    arcs = [_flight(i, 0.2 + 0.1 * i).model_copy(update=dict(t_start=t, t_end=t + FLIGHT))
            for i, t in enumerate(starts)]
    return SessionResult(
        arcs=arcs, throws=[], catches=[], hand_line_y=HAND,
        runs=[Run(start_t=0, end_t=9, throws=len(r), catches=len(r), arc_ids=r) for r in runs],
        drops=[DropEvent(t=t, x=0.5, arc_id=None) for t in drops])


@pytest.mark.parametrize("after, keeps", [
    (dict(runs=[[0, 1, 2, 3]], drops=[3.0]), True),
    (dict(runs=[[0, 1, 2, 3, 4]], drops=[3.05, 5.0]), True),
    (dict(runs=[[0, 1, 2]], drops=[3.0]), False),  # a catch is gone
    (dict(runs=[[0, 1], [2, 3]], drops=[3.0]), False),  # the run is split
    (dict(runs=[[0, 1, 2, 3]], drops=[]), False),
    (dict(runs=[[0, 1, 2, 3]], drops=[3.5]), False),
])
def test_second_balls_leave_the_other_events_as_they_were(after, keeps):
    starts = (0.0, 0.5, 1.0, 1.5, 1.6)
    before = _session(*starts, runs=[[0, 1, 2, 3]], drops=[3.0])
    assert _keeps_events(before, _session(*starts, **after)) is keeps


def test_a_catch_that_moves_in_time_is_not_the_same_catch():
    before = _session(0.0, 0.5, 1.0, runs=[[0, 1, 2]])
    assert _keeps_events(before, _session(0.0, 0.5, 1.05, runs=[[0, 1, 2]]))
    assert not _keeps_events(before, _session(0.0, 0.5, 1.2, runs=[[0, 1, 2]]))


def test_a_count_that_would_lose_an_event_stays_without_second_balls(monkeypatch):
    dets = _pairs(0.13)
    assert _offline(dets) == 2 * PAIRS
    monkeypatch.setattr("juggletrack.analyze._keeps_events", lambda before, after: False)
    assert _offline(dets) == PAIRS


def test_a_run_is_checked_for_copies_once(monkeypatch):
    """Not once per flight. The check compares all flights of the run with each other."""
    checked = []
    monkeypatch.setattr("juggletrack.analyze.shows_copies",
                        lambda arcs, dets: checked.append(len(arcs)) or shows_copies(arcs, dets))
    assert _offline(_pairs(0.13)) == 2 * PAIRS
    assert checked == [2 * PAIRS, 2 * PAIRS]  # the only run, then all that counts


@pytest.mark.parametrize("size, scene", [
    (0.3, dict(apart=0.2)),
    (0.4, dict(apart=0.13, fps=60.0, lag=0.03, uneven=0.04)),
])
def test_second_balls_far_from_the_camera_are_all_found(size, scene):
    """Small flights are missed more often, so the step that looks for them runs again."""
    dets = [d.model_copy(update=dict(
        x=0.5 + (d.x - 0.5) * size, y=0.5 + (d.y - 0.5) * size, w=d.w * size, h=d.h * size))
        for d in _pairs(**scene)]
    assert _offline(dets) == 2 * PAIRS


def _streaks(count, *, drop=False):
    """Two balls in each hand, and both hands throw together. One ball rests in each
    hand, also in the pauses between the streaks. With ``drop`` the last ball is missed."""
    rng, dets, landings = random.Random(1), [], []
    hands, sure = (0.45, 0.55), [rng.uniform(0.55, 0.9) for _ in range(4)]
    flight, beat, throws = 0.75, 0.5, 12
    for streak in range(count):
        first = 1.0 + streak * (throws * beat + flight + 4.0)
        for k in range(throws):
            for hand in (0, 1):
                start = first + k * beat + rng.gauss(0, 0.012)
                length = flight * rng.gauss(1, 0.02)
                missed = drop and streak == count - 1 and (k, hand) == (throws - 1, 1)
                if not missed:
                    landings.append(start + length)
                for i in range(math.ceil(start * 30), math.ceil((start + length + 0.4 * missed) * 30)):
                    s = i / 30 - start
                    y = HAND - G / 2 * s * (length - s)
                    if y < 1:
                        dets.append((i, hands[hand], y, sure[(2 * k + hand) % 4]))
    end = max(d[0] for d in dets) + 90
    dets += [(i, x, HAND + 0.035, 0.4) for i in range(end) for x in hands if rng.random() < 0.7]
    dets = [Detection(frame_idx=i, t=i / 30, x=x + rng.gauss(0, 0.0012), y=y + rng.gauss(0, 0.002),
                      w=BALL_W, h=BALL_H, confidence=c) for i, x, y, c in dets]
    return dets, len(landings)


@pytest.mark.parametrize("streaks", [dict(count=3), dict(count=1, drop=True)], ids=["three", "drop"])
def test_both_balls_count_in_several_streaks_and_before_a_drop(streaks):
    """The recovery for a single streak without a drop does not run here."""
    dets, landings = _streaks(**streaks)
    result = analyze_detections(dets)
    assert len(result.runs) == streaks["count"]
    assert (len(landing_catches(result)), len(result.drops)) == (landings, bool(streaks.get("drop")))


def test_second_balls_keep_the_notes_on_the_first_count():
    used = []
    dets, cfg = _pairs(0.13), AnalyzeConfig()
    flights = extract_arcs(dets, used=used)
    first = _events_from_arcs([a for a in flights if a.cx < 0.5], dets[-1].t, cfg)
    first.meta["regular_cascade_recovered"] = 1
    both = _with_second_balls(first, flights, dets, used, dets[-1].t, cfg)
    assert (len(landing_catches(first)), len(landing_catches(both))) == (PAIRS, 2 * PAIRS)
    assert both.meta["regular_cascade_recovered"] == 1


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
        assert [a.id for a in dedup_parallel_arcs([first, second], ball=(BALL_W, BALL_H))] == kept
        assert [a.id for a in dedup_parallel_arcs([first, second])] == [0]


@pytest.mark.parametrize("sure, kept", [
    ((0.9, 0.7), [0, 1]), ((0.9, 0.5), [0]), ((0.5, 0.9), [1]), ((0.3, 0.3), [0, 1]),
    ((0.35, 0.12), [0])])
def test_a_second_ball_is_about_as_sure_as_the_first(sure, kept):
    flights = [_flight(0, 0.4), _flight(1, 0.4 + 3 * BALL_W, n_points=15)]
    dets = _boxes(*flights, sure=sure)
    dets += [d.model_copy(update={"t": d.t + dt}) for d in dets for dt in (-1, 1, 2)]
    for order in (sorted(dets, key=lambda d: d.t), dets, dets[::-1]):
        assert [a.id for a in without_shadows(flights, order)] == kept
    assert without_shadows(flights, []) == flights


@pytest.mark.parametrize("extra, kept", [
    (dict(x=0.8, confidence=0.9), [0]),  # surer boxes 0.8 balls beside the shadow
    (dict(x=0.0, confidence=0.9, only=3), [0]),  # a few surer boxes on the shadow
    (dict(x=0.0, confidence=0.9), [0, 1]),
])
def test_the_usual_box_on_the_flight_shows_how_sure_it_is(extra, kept):
    ball, shadow = _flight(0, 0.4), _flight(1, 0.4 + 3 * BALL_W, n_points=15)
    dets = _boxes(ball, shadow, sure=(0.9, 0.3))
    more = _boxes(_flight(2, shadow.cx + extra["x"] * BALL_W))[:extra.get("only")]
    dets += [d.model_copy(update={"confidence": extra["confidence"]}) for d in more]
    assert [a.id for a in without_shadows([ball, shadow], dets)] == kept


def test_a_shadow_takes_no_flight_of_its_ball_along():
    """The ball has two flights, and the poorer one passes for a shadow."""
    poor, good, other = (_flight(i, x) for i, x in enumerate((0.4, 0.401, 0.4 + 3 * BALL_W)))
    poor.t_end = 0.5
    good.t_start = 0.1
    dets = _boxes(good, sure=(0.7,)) + _boxes(other, sure=(0.9,))
    dets += [d.model_copy(update={"t": 0.05 + d.t / 100, "x": poor.x_at(0.05), "y": poor.y_at(
        0.05 + d.t / 100), "confidence": 0.3}) for d in dets[:20]]
    kept = without_shadows([poor, good, other], dets)
    assert [a.id for a in kept] == [1, 2]
    assert [a.id for a in dedup_parallel_arcs(kept, ball=ball_box(dets))] == [1, 2]


@pytest.mark.parametrize("surer, stays", [
    (dict(widths=-1, distance=7), True),  # a second box, and its ball is too far from the third flight
    (dict(widths=-1, distance=3), False),  # its ball is close enough, so the third flight is a shadow
    (dict(widths=-5, distance=3), False),  # another ball, not the one that has this box
    (dict(widths=-1, distance=7, sure=0.72), True),  # as sure as the box
    (dict(widths=-1, distance=7, sure=0.6), False),  # the box itself is the ball
])
def test_a_second_box_does_not_reach_further_than_its_ball(surer, stays):
    """Flights 0 and 1 lie ``widths`` apart, and flight 2 lies ``distance`` from flight 1."""
    box = 0.4
    own, other = box + surer["widths"] * BALL_W, box + surer["distance"] * BALL_W * 0.95
    flights = [_flight(0, own), _flight(1, box), _flight(2, other)]
    dets = [d for flight, sure in zip(flights, (surer.get("sure", 0.9), 0.72, 0.4))
            for d in _boxes(flight, sure=(sure,))]
    assert [a.id for a in without_shadows(flights, dets)] == ([0, 1, 2] if stays else [0, 1])


@pytest.mark.parametrize("ends", [0.35, 0.15])
def test_a_short_second_box_does_not_keep_the_shadow_of_its_ball(ends):
    """It shares too little time with the shadow to be compared with it, at any distance."""
    late = 0.1
    shadow = _flight(1, 0.4 + 3 * BALL_W).model_copy(update=dict(
        t_start=late, by=G * (late - FLIGHT / 2), cy=HAND - G / 2 * late * (FLIGHT - late)))
    flights = [_flight(0, 0.4), shadow, _flight(2, 0.4 + 0.3 * BALL_W, t_end=ends)]
    dets = [d for flight, sure in zip(flights, (0.9, 0.3, 0.9)) for d in _boxes(flight, sure=(sure,))]
    assert [a.id for a in without_shadows(flights, dets)] == [0, 2]


def test_the_throw_before_is_not_the_ball_of_a_second_box():
    """It lands where the next one of a quick hand starts, but it is another flight."""
    ball, shadow = _flight(0, 0.4), _flight(1, 0.4 + 3 * BALL_W)
    ago = FLIGHT + 0.02
    before = ball.model_copy(update=dict(id=2, t_start=-ago, t_end=-0.02))
    dets = _boxes(ball, shadow, sure=(0.8, 0.3))
    dets += [d.model_copy(update=dict(t=d.t - ago)) for d in _boxes(ball)]
    assert [a.id for a in without_shadows([ball, shadow, before], dets)] == [0, 2]


def test_a_piece_without_its_top_is_no_second_ball():
    first, piece = _flight(0, 0.4), _flight(1, 0.5, t_end=0.45 * FLIGHT, n_points=8)
    assert [a.id for a in dedup_parallel_arcs([first, piece], ball=(BALL_W, BALL_H))] == [0]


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
    session = analyze_detections(dets, whole_recording=False)
    assert len(session.arcs) == 2 * PAIRS
    assert session.hand_line_y == pytest.approx(HAND, abs=0.02)


@pytest.mark.parametrize("first, last, two", [(1, 4, True), (0.2, 2.2, False)])
def test_the_gap_between_two_flights_is_the_mean_over_their_time(first, last, two):
    """The flights drift apart from ``first`` to ``last`` ball widths."""
    other = _flight(1, 0.4 + first * BALL_W)
    other.bx = (last - first) * BALL_W / FLIGHT
    assert side_by_side(_flight(0, 0.4), other, (BALL_W, BALL_H)) is two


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
    kept = dedup_parallel_arcs([first, second], ball=(BALL_W, BALL_H), traj_tol=0.2)
    assert len(kept) == 2 - (overlap and not together)


def test_a_few_large_boxes_do_not_change_the_size_of_a_ball():
    dets = _pairs(0.07)
    dets += [d.model_copy(update={"x": 0.9, "w": 6 * BALL_W, "h": 6 * BALL_H}) for d in dets[:10]]
    assert ball_box(dets) == (BALL_W, BALL_H)
    assert _offline(dets) == 2 * PAIRS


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
    ([0.0, 0.06, 0.9, 0.96, 1.8, 1.86], 0.84),  # still together
    ([0.0, 0.08, 0.9, 0.98, 1.8, 1.88], 0.08),  # one hand after the other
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


def _labels(dets, tmp_path):
    from juggletrack.cli import app

    video, replay, out = tmp_path / "pairs.mp4", tmp_path / "dets.jsonl", tmp_path / "labels"
    write_test_video(video, n_frames=max(d.frame_idx for d in dets) + 1, fps=30.0)
    save_detections_jsonl(dets, replay)
    result = CliRunner().invoke(app, [
        "label", str(video), "--out", str(out), "--detections", str(replay)])
    assert result.exit_code == 0, result.output
    return json.loads((out / "annotations.json").read_text())


def _per_picture(coco):
    return Counter(Counter(a["image_id"] for a in coco["annotations"]).values())


def test_label_boxes_both_balls(tmp_path):
    per_picture = _per_picture(_labels(_with_still_things(_pairs(0.07)), tmp_path))
    assert per_picture[2] > 0.9 * sum(per_picture.values())


def test_label_boxes_the_ball_and_not_its_shadow(tmp_path):
    coco = _labels(_pairs(3 * BALL_W, sure=(0.9, 0.3)), tmp_path)
    width = {i["id"]: i["width"] for i in coco["images"]}
    middle = [(a["bbox"][0] + a["bbox"][2] / 2) / width[a["image_id"]] for a in coco["annotations"]]
    assert len(middle) > 100
    assert max(middle) < 0.5


@pytest.mark.parametrize("sure, on, second", BOX_BETWEEN)
def test_label_boxes_both_balls_with_a_box_between(sure, on, second, tmp_path):
    coco = _labels(_with_box_between(sure, on, second), tmp_path)
    width = {i["id"]: i["width"] for i in coco["images"]}
    sides = Counter((a["bbox"][0] + a["bbox"][2] / 2) / width[a["image_id"]] > 0.5
                    for a in coco["annotations"])
    assert min(sides[False], sides[True]) > 100


def test_label_does_not_box_a_reflection_beside_its_ball(tmp_path):
    per_picture = _per_picture(
        _labels(_pairs(3 * BALL_W, sure=(0.9, 0.8), uneven=0.0), tmp_path))
    assert set(per_picture) == {1} and per_picture[1] > 100
