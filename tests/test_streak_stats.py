import json
from math import sqrt

import pytest
from typer.testing import CliRunner

from juggletrack import cli
from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline.offline import analyze_video, save_detections_jsonl
from juggletrack.practice.streak_stats import describe, streak_stats
from juggletrack.sim import CascadeParams, simulate_cascade
from juggletrack.types import Arc, Run, SessionResult
from tests.helpers import write_test_video
from tests.test_patterns import alternating

BEAT = 0.4
HAND_Y = 0.8


def flight(i, height_cm, *, t=None, picture_m=2.5, sideways=0.3, hand_y=HAND_Y):
    """A throw that peaks at beat ``i``. Even throws land on the right of the picture."""
    rise = height_cm / 100 / picture_m
    ay = 9.81 / (2 * picture_m)
    half = sqrt(rise / ay)
    top = 1 + i * BEAT if t is None else t
    bx = (-1 if i % 2 else 1) * sideways / (2 * half)
    return Arc(id=i, t_start=top - half, t_end=top + half, ay=ay, by=-2 * ay * half, cy=hand_y,
               bx=bx, cx=0.5, n_points=20, rmse=0.001)


def measure(arcs, end_t=1e3):
    run = Run(start_t=0, end_t=end_t, catches=len(arcs), throws=len(arcs), arc_ids=[a.id for a in arcs])
    return next(iter(streak_stats(SessionResult(runs=[run], arcs=arcs, hand_line_y=HAND_Y))), None)


def test_even_streak_reports_its_tempo_and_nothing_to_work_on():
    stats = measure([flight(i, 60) for i in range(30)])
    assert stats.throws_used == stats.throws_expected == 30
    assert stats.throws_per_s == pytest.approx(1 / BEAT)
    assert stats.picture_height_m == pytest.approx(2.5)
    assert stats.height_change_cm == pytest.approx(0, abs=1e-6)
    assert stats.climb_cm == pytest.approx(0, abs=1e-6)
    assert stats.left_minus_right_cm == pytest.approx(0, abs=1e-6)
    assert describe(stats) == ("heights to each side vary by about 0 cm, "
                               "2.5 throws a second (from 30 throws)")


@pytest.mark.parametrize("sign, word", [(1, "higher"), (-1, "lower")])
def test_climb_compares_the_last_third_with_the_first(sign, word):
    stats = measure([flight(i, 70 + sign * (i - 15)) for i in range(31)])
    assert stats.climb_cm == pytest.approx(sign * 20)
    assert stats.left_minus_right_cm == pytest.approx(0, abs=1e-6)
    assert describe(stats).startswith(f"20 cm {word} at the end than at the start, ")


@pytest.mark.parametrize("left, right, word", [(75, 60, "left"), (60, 75, "right")])
def test_side_difference_survives_a_climb(left, right, word):
    stats = measure([flight(i, (left if i % 2 else right) + i) for i in range(30)])
    assert stats.left_minus_right_cm == pytest.approx(left - right, abs=1.01)
    assert stats.height_change_cm == pytest.approx(2)
    assert f" cm higher to the {word} of the picture" in describe(stats)


@pytest.mark.parametrize("count", [29, 32])
def test_side_difference_is_not_a_climb(count):
    # A third holds 11 throws with 32, and 9 neighboring pairs with 29, so one side
    # has the majority.
    stats = measure([flight(i, 75 if i % 2 else 60) for i in range(count)])
    assert stats.climb_cm == pytest.approx(0, abs=1e-6)
    assert describe(stats).startswith("15 cm higher to the left of the picture, ")


@pytest.mark.parametrize("count", [30, 109])
def test_high_and_low_throws_that_stay_the_same_are_not_a_climb(count):
    # 55514 without the 1, which is passed from hand to hand. High and low pairs are equally common.
    # The short streak needs the wide margin, the long one the mean of the middle half.
    arcs = []
    for beat in range(2 * count):
        throw = (5, 5, 5, 1, 4)[beat % 5]
        if throw != 1:
            arc = flight(len(arcs), 98 if throw == 5 else 54, t=1 + (beat + throw / 2) * 0.26)
            arc.bx = abs(arc.bx) * (1 if (beat + throw) % 2 else -1)
            arcs.append(arc)
    stats = measure(arcs[:count])
    assert stats.climb_cm is not None
    assert "at the end" not in describe(stats)


@pytest.mark.parametrize("count", [12, 15, 16, 18, 24, 36])
@pytest.mark.parametrize("height", [20, 120, 200])
def test_one_wild_throw_is_not_a_climb(count, height):
    for wild in range(count):
        stats = measure([flight(i, height if i == wild else 60) for i in range(count)])
        assert "at the end" not in describe(stats), f"throw {wild}"


@pytest.mark.parametrize("missed", [3, 14])
def test_wild_throw_near_a_missed_one_is_not_a_climb(missed):
    # The missed throw leaves three neighboring pairs in its third.
    for wild in set(range(18)) - {missed}:
        stats = measure([flight(i, 200 if i == wild else 60) for i in range(18) if i != missed])
        assert "at the end" not in describe(stats), f"throw {wild}"


@pytest.mark.parametrize("count, claimed", [(15, False), (16, True)])
def test_climb_needs_16_throws(count, claimed):
    stats = measure([flight(i, 60 + 20 * (i >= count / 2)) for i in range(count)])
    assert (stats.climb_cm is not None) is claimed
    assert ("20 cm higher at the end" in describe(stats)) is claimed


@pytest.mark.parametrize("heights, climb, claimed", [
    ((60, 72), 12, False),
    ((60, 72), 18, True),
    # Steps of 6 and 14 cm are ordinary scatter.
    ((60, 66, 60, 74), 12, True),
])
def test_uneven_throws_need_a_larger_climb(heights, climb, claimed):
    # Both sides go through the same heights.
    stats = measure([flight(i, heights[i // 2 % len(heights)] + climb * (i >= 24)) for i in range(48)])
    assert stats.climb_cm == pytest.approx(climb, abs=1)
    assert ("higher at the end" in describe(stats)) is claimed


@pytest.mark.parametrize("drift", [(0.02, 0.02), (0.04, -0.04), (-0.04, 0.04)])
@pytest.mark.parametrize("higher, word", [(0, "left"), (1, "right")])
def test_fountain_side_comes_from_the_landing_place(drift, higher, word):
    # Every ball stays on its side, whichever way it drifts.
    session = alternating(cross=False, count=30)
    for i, arc in enumerate(session.arcs):
        arc.bx = drift[i % 2] / arc.duration()
        if i % 2 == higher:
            arc.cy -= 0.03  # 15 cm in a picture 4.9 m high
    stats, = streak_stats(session)
    assert abs(stats.left_minus_right_cm) == pytest.approx(14.7, abs=0.1)
    assert stats.height_change_cm == pytest.approx(0, abs=1e-6)
    assert describe(stats).startswith(f"15 cm higher to the {word} of the picture, heights to each side vary by about 0 cm")


def test_no_side_difference_when_the_landing_side_is_unclear():
    # Launches spread over 0.6 of the picture, and all throws land near their middle.
    arcs = [flight(i, 75 if i % 2 else 60) for i in range(30)]
    for i, arc in enumerate(arcs):
        arc.cx, arc.bx = (0.2, 0.31 / arc.duration()) if i % 2 else (0.8, -0.31 / arc.duration())
    stats = measure(arcs)
    assert stats.left_minus_right_cm is stats.left_minus_right_margin_cm is None
    assert describe(stats).startswith("heights vary by about 15 cm, ")


@pytest.mark.parametrize("count", [30, 31, 62])
def test_high_and_low_throws_in_turn_to_each_side_are_not_a_side_difference(count):
    # 423 seen as flights: the 2 is held, and the landings go right, left, left, right.
    arcs = [flight(i, 45 if i % 2 else 100) for i in range(count)]
    for i, arc in enumerate(arcs):
        arc.bx = abs(arc.bx) * (1, -1, -1, 1)[i % 4]
    stats = measure(arcs)
    assert stats.left_minus_right_cm is None
    assert stats.climb_cm == pytest.approx(0, abs=1e-6)
    assert describe(stats).startswith("heights vary by about 55 cm, ")


def test_cascade_that_turns_into_423_does_not_look_even():
    arcs = [flight(i, 60) for i in range(18)] + [flight(i, 45 if i % 2 else 100) for i in range(18, 36)]
    for i, arc in enumerate(arcs[18:]):
        arc.bx = abs(arc.bx) * (1, -1, -1, 1)[i % 4]
    stats = measure(arcs)
    assert stats.left_minus_right_cm is None
    assert stats.height_change_cm > 25


def test_side_difference_needs_ten_neighboring_throws_to_opposite_sides():
    # Ten clear landings in a row give nine pairs. The other clear ones are three beats apart.
    clear, missed = {*range(10), 14, 17, 22, 25}, {15, 16, 23, 24}
    arcs = [flight(i, 75 if i % 2 else 60, sideways=0.3 if i in clear else 0)
            for i in range(32) if i not in missed]
    assert measure(arcs).left_minus_right_cm is None


def test_missed_throws_keep_the_side_difference():
    # Across a missed throw, the second flight after a throw lands on the other side.
    stats = measure([flight(i, 75 if i % 2 else 60) for i in range(41) if i % 6 != 5])
    assert describe(stats).startswith("15 cm higher to the left of the picture, heights to each side vary by about 0 cm")


def test_a_few_throws_to_the_wrong_side_keep_the_side_difference():
    arcs = [flight(i, 75 if i % 2 else 60) for i in range(30)]
    for i in (8, 19):
        arcs[i].bx = -arcs[i].bx
    assert describe(measure(arcs)).startswith("15 cm higher to the left of the picture, heights to each side ")


def test_two_balls_in_one_hand_vary_by_their_difference():
    arcs = [flight(i, 75 if i % 2 else 60) for i in range(30)]
    for arc in arcs:
        arc.bx = abs(arc.bx)
    assert describe(measure(arcs)).startswith("heights vary by about 15 cm, ")


def test_no_side_difference_when_the_juggler_walks_past_the_middle():
    # At both ends of the walk every throw lands on one side of the middle.
    arcs = [flight(i, 75 if i % 2 else 60, sideways=0.1) for i in range(60)]
    for i, arc in enumerate(arcs):
        arc.cx = 0.2 + 0.01 * i
    assert measure(arcs).left_minus_right_cm is None


def test_fewer_comparable_throws_need_a_larger_side_difference():
    heights = [60 + 12 * (i // 2 % 2) for i in range(36)]
    full = measure([flight(i, h) for i, h in enumerate(heights)])
    # Every third throw lands in the middle, so one neighboring pair in three is left.
    sparse = measure([flight(i, h, sideways=0.3 if i % 3 else 0) for i, h in enumerate(heights)])
    assert sparse.height_change_cm == full.height_change_cm
    assert sparse.left_minus_right_margin_cm > 1.5 * full.left_minus_right_margin_cm


def test_uneven_heights_are_the_typical_step_between_throws_to_one_side():
    # Throws to one side alternate between 60 and 72 cm.
    stats = measure([flight(i, 60 + 12 * (i // 2 % 2)) for i in range(32)])
    assert stats.height_change_cm == pytest.approx(12)
    assert abs(stats.climb_cm) <= stats.climb_margin_cm
    assert describe(stats).startswith("heights to each side vary by about 12 cm")


def test_difference_within_chance_is_not_claimed():
    # Heights to each side step by 40 cm, so a side difference of 10 cm says little.
    stats = measure([flight(i, 50 + 40 * (i // 2 % 2) + 10 * (i % 2)) for i in range(32)])
    assert 8 < stats.left_minus_right_cm < stats.left_minus_right_margin_cm
    assert describe(stats).startswith("heights to each side vary by about 40 cm")


@pytest.mark.parametrize("difference, claimed", [(7, False), (9, True)])
def test_differences_are_claimed_from_8_cm(difference, claimed):
    climb = measure([flight(i, 60 + difference * (i >= 15)) for i in range(30)])
    side = measure([flight(i, 60 + difference * (i % 2)) for i in range(30)])
    assert climb.climb_cm == pytest.approx(difference)
    assert side.left_minus_right_cm == pytest.approx(difference)
    assert ("at the end" in describe(climb)) is ("to the left" in describe(side)) is claimed


@pytest.mark.parametrize("bad", [
    {"ay": 0.0},  # a flat fit
    {"by": 1.0},  # seen only after the top
    {"t_end": 4.0},  # seen only before the top
])
def test_flights_without_a_visible_top_do_not_count(bad):
    arcs = [flight(i, 60) for i in range(30)]
    top = 1 + 10.4 * BEAT
    arcs.append(flight(100, 60, t=top).model_copy(update=bad))
    assert measure(arcs).throws_used == 30


def test_missed_throws_leave_the_tempo_and_are_reported():
    stats = measure([flight(i, 60) for i in range(40) if i % 10 != 5])
    assert (stats.throws_used, stats.throws_expected) == (36, 40)
    assert stats.throws_per_s == pytest.approx(1 / BEAT)
    assert describe(stats).endswith("(from 36 of about 40 throws)")


def test_false_flight_between_two_throws_does_not_raise_the_tempo():
    arcs = [flight(i, 60) for i in range(30)]
    arcs.append(flight(100, 10, t=1 + 10.4 * BEAT))
    assert measure(arcs).throws_per_s == pytest.approx(1 / BEAT)


def test_beat_may_slow_down_during_the_streak():
    tops = [1.0]
    for i in range(39):
        tops.append(tops[-1] + 0.35 + 0.25 * i / 38)
    stats = measure([flight(i, 60, t=t) for i, t in enumerate(tops)])
    assert stats.throws_expected == 40


@pytest.mark.parametrize("kept", [range(11), [i for i in range(40) if i % 4 != 3]])
def test_too_few_throws_report_nothing(kept):
    assert measure([flight(i, 60) for i in kept]) is None


@pytest.mark.parametrize("picture_m, measured", [(5.5, True), (8.7, False)])
def test_slow_motion_reports_nothing(picture_m, measured):
    stats = measure([flight(i, 60, picture_m=picture_m) for i in range(30)])
    assert (stats is not None) is measured


@pytest.mark.parametrize("gone", [{42, 45, 48, 51, 54, 57}, {2, 5, 8, 11, 14, 17}])
@pytest.mark.parametrize("false_flights", [0, 2])
def test_no_climb_when_the_last_or_the_first_third_misses_throws(gone, false_flights):
    arcs = [flight(i, 60) for i in range(60) if i not in gone]
    # A false flight beside a throw does not replace a missed one.
    arcs += [flight(100 + i, 60, t=1 + (i + 1.1) * BEAT) for i in sorted(gone)[:false_flights]]
    stats = measure(arcs)
    assert stats.throws_expected == 60
    assert stats.climb_cm is stats.climb_margin_cm is None
    assert stats.left_minus_right_cm is not None


@pytest.mark.parametrize("toward", [1, -1])
@pytest.mark.parametrize("above_eye_level_cm", [300, 100, -120])
def test_walking_toward_or_away_from_the_camera_is_not_a_climb(toward, above_eye_level_cm):
    eye_level = {300: 1.3, 100: 0.8, -120: 0.0}[above_eye_level_cm]
    arcs = []
    for i in range(30):
        picture_m = 2.5 - toward * 0.4 * i / 29
        top_y = eye_level - above_eye_level_cm / 100 / picture_m
        arcs.append(flight(i, 60, picture_m=picture_m, hand_y=top_y + 0.6 / picture_m))
    stats = measure(arcs)
    assert 8 < abs(stats.climb_cm) < stats.climb_margin_cm
    assert "at the end" not in describe(stats)


def test_large_climb_in_a_camera_that_looks_up_is_reported():
    # High balls are farther away, so the picture shows more meters at them.
    stats = measure([flight(i, 60 + 2 * i, picture_m=2.5 + 0.3 * i / 29) for i in range(30)])
    assert describe(stats).startswith("33 cm higher at the end than at the start, ")


def test_no_side_difference_without_throws_to_both_sides():
    arcs = [flight(2 * i, 60, t=1 + i * BEAT) for i in range(50)]
    # False flights to the other side.
    arcs += [flight(101 + 2 * i, 10, t=1 + (8 * i + 3.4) * BEAT) for i in range(6)]
    stats = measure(arcs)
    assert stats.left_minus_right_cm is stats.left_minus_right_margin_cm is None
    assert describe(stats).endswith("(from about 50 throws)")


def test_flights_after_the_end_of_the_streak_do_not_count():
    arcs = [flight(i, 60 if i < 20 else 100) for i in range(30)]
    stats = measure(arcs, end_t=1 + 19.5 * BEAT)
    assert stats.throws_used == 20
    assert stats.climb_cm == pytest.approx(0, abs=1e-6)


def test_result_without_stats_keeps_its_saved_form():
    run = Run(start_t=0, end_t=5, catches=3, throws=3, arc_ids=[0, 1, 2])
    session = SessionResult(runs=[run], arcs=[flight(i, 60) for i in range(3)])
    saved = session.model_dump_json()
    assert "streak_stats" not in json.loads(saved)
    assert SessionResult.model_validate_json(saved) == session


def test_stats_name_the_run_they_describe():
    short, long = [flight(i, 60) for i in range(3)], [flight(i, 60) for i in range(20, 50)]
    runs = [Run(start_t=0, end_t=99, catches=len(a), throws=len(a), arc_ids=[f.id for f in a])
            for a in (short, long)]
    stats, = streak_stats(SessionResult(runs=runs, arcs=short + long))
    assert (stats.run_number, stats.throws_used) == (2, 30)


@pytest.fixture()
def recording(tmp_path):
    # A picture 9.81 / 4 = 2.45 m high.
    sim = simulate_cascade(n_throws=20, params=CascadeParams(g=4.0, hand_y=0.9, period_s=0.4), noise=0.001)
    video = tmp_path / "practice.mp4"
    write_test_video(video, n_frames=max(d.frame_idx for d in sim.detections) + 1)
    return video, sim


def test_analysis_file_holds_the_stats(tmp_path, recording):
    video, sim = recording
    result = analyze_video(video, FakeDetector(sim.detections), out_dir=tmp_path / "out")
    saved = SessionResult.model_validate_json((tmp_path / "out/analysis.json").read_text())
    assert saved == result
    stats, = saved.streak_stats
    assert stats.run_number == 1
    assert stats.throws_used == 20
    assert stats.throws_per_s == pytest.approx(2.5, rel=0.01)
    assert stats.picture_height_m == pytest.approx(9.81 / 4, rel=0.02)
    assert stats.height_change_cm < 1


def test_analyze_prints_a_line_for_the_streak(tmp_path, recording):
    video, sim = recording
    detections = tmp_path / "detections.jsonl"
    save_detections_jsonl(sim.detections, detections)
    result = CliRunner().invoke(cli.app, ["analyze", str(video), "--detections", str(detections),
                                         "--out", str(tmp_path / "out"), "--no-overlay"])
    assert result.exit_code == 0, result.output
    assert "  throws: heights to each side vary by about 0 cm, 2.5 throws a second" in result.output
