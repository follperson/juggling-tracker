"""Throws that the count lacks because they do not fit the values of the rest."""
import re

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.analyze import AnalyzeConfig, analyze_detections
from juggletrack.arcs.extract import extract_arcs
from juggletrack.arcs.uncounted import around_missing, lacks_catches, uncounted_stretches
from juggletrack.cli import _uncounted_notice, app
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.sim import CascadeParams, simulate_cascade
from juggletrack.types import Arc, PartStreak, Run, SessionResult, UncountedPart

FPS = 30.0
NEAR = CascadeParams()
# Half as far away: gravity, throws and the way between the hands look twice as large.
CLOSE = CascadeParams(g=4.0, hand_sep=.36, hand_y=.8, period_s=.3, dwell_s=.2, floor_y=.98)
TILTED = CascadeParams(hand_y=.4, floor_y=.67)
HIGH_THROWS = CascadeParams(period_s=.55, dwell_s=.3)


def _streak(params, throws=14, drop=None, seed=1):
    return simulate_cascade(n_throws=throws, fps=FPS, params=params, noise=.002, dropout=.05,
                            drop_at_throw=drop, seed=seed).detections


def _after(first, second, pause=4.0):
    """Both streaks in one recording, the second one after a pause."""
    frames = max(d.frame_idx for d in first) + round(pause * FPS)
    return first + [d.model_copy(update={"frame_idx": d.frame_idx + frames, "t": d.t + frames / FPS})
                    for d in second]


def _flights(dets):
    flights = []
    extract_arcs(dets, before_gravity=flights)
    return flights


@pytest.mark.parametrize("first, second", [(NEAR, CLOSE), (CLOSE, NEAR), (NEAR, TILTED)])
def test_the_streak_from_another_place_is_named(first, second):
    a, b = _streak(first), _streak(second, throws=20, seed=2)
    dets = _after(a, b)
    result = analyze_detections(dets)
    missing = analyze_detections(a).runs[0]
    part, = result.uncounted
    assert part.start_t == pytest.approx(max(missing.start_t - 1, 0), abs=.4)
    assert part.end_t == pytest.approx(missing.end_t + 1, abs=.4)
    assert part.catches == missing.catches
    assert SessionResult.model_validate_json(result.model_dump_json()).uncounted == result.uncounted


@pytest.mark.parametrize("second", [NEAR, HIGH_THROWS])
def test_a_complete_count_names_nothing(second):
    result = analyze_detections(_after(_streak(NEAR), _streak(second, throws=20, drop=19, seed=2), pause=20.0))
    assert result.uncounted is None and "uncounted" not in result.model_dump()


def test_a_part_that_shows_no_more_alone_is_not_named(monkeypatch):
    dets = _after(_streak(NEAR), _streak(CLOSE, throws=20, seed=2))
    missing, = analyze_detections(dets).uncounted
    spans = [(missing.start_t, missing.end_t), (missing.end_t + 1, max(d.t for d in dets) + 1)]
    monkeypatch.setattr("juggletrack.analyze.uncounted_stretches",
                        lambda flights, result: spans if result.meta["n_detections"] == len(dets) else [])
    assert analyze_detections(dets).uncounted == [missing]


@pytest.mark.parametrize("alone, shown, lacks", [(3, 0, True), (2, 0, True), (1, 0, False), (16, 15, False),
                                                 (16, 14, True), (100, 95, False), (100, 94, True)])
def test_a_part_lacks_catches_from_two_missing_and_more_than_a_twentieth(alone, shown, lacks):
    run = Run(start_t=5, end_t=9, catches=shown, throws=shown, arc_ids=[0], end_reason="stop")
    after = run.model_copy(update={"start_t": 12.0, "end_t": 20.0, "catches": 50})
    assert lacks_catches(UncountedPart(start_t=4, end_t=10, catches=alone), [run, after]) == lacks


def test_the_part_is_counted_with_the_given_settings(monkeypatch):
    dets = _after(_streak(NEAR), _streak(CLOSE, throws=20, seed=2))
    span = analyze_detections(dets).uncounted[0]
    strict = AnalyzeConfig(min_arcs=15)
    monkeypatch.setattr("juggletrack.analyze.uncounted_stretches",
                        lambda flights, result: ([(span.start_t, span.end_t)]
                                                 if result.meta["n_detections"] == len(dets) else []))
    assert analyze_detections(dets, strict).uncounted is None


def test_missing_catches_need_values_that_do_not_fit():
    near = _streak(NEAR)
    alone = analyze_detections(near)
    # The count lacks a streak from the same place for another reason.
    assert uncounted_stretches(_flights(_after(near, _streak(NEAR, throws=20, seed=2))), alone) == []
    assert uncounted_stretches(_flights(near), SessionResult(hand_line_y=.1)) == []


def test_a_few_flights_alone_are_no_streak():
    # Balls that someone shows to the camera while talking look like this.
    near = _streak(NEAR)
    for throws, stretches in [(5, 0), (12, 1)]:
        dets = _after(near, _streak(CLOSE, throws=throws, seed=2))
        assert len(uncounted_stretches(_flights(dets), analyze_detections(near))) == stretches


def test_other_movements_in_the_pause_do_not_join_the_streaks():
    near = _streak(NEAR)
    dets = _after(near, _streak(CLOSE, throws=20, seed=2), pause=8.0)
    end = max(d.t for d in near)
    carried = [
        Arc(id=0, t_start=end + .5 + k, t_end=end + 1 + k, ay=ay, by=-.5 * ay, cy=.6, bx=0, cx=.4,
            n_points=15, rmse=.002)
        for k, ay in enumerate([.2, .9, .4, 2.5, .1, .6, 1.4])]
    (start, _), = uncounted_stretches([*_flights(dets), *carried], analyze_detections(near))
    assert start > end + 6


@pytest.mark.parametrize("options", [{"whole_recording": False}, {"recover_merged_flights": False}])
def test_live_windows_and_enrollment_name_nothing(options):
    dets = _after(_streak(NEAR), _streak(CLOSE, throws=20, seed=2))
    assert analyze_detections(dets).uncounted and not analyze_detections(dets, **options).uncounted


def test_the_count_itself_does_not_change(monkeypatch):
    dets = _after(_streak(NEAR), _streak(CLOSE, throws=20, seed=2))
    named = analyze_detections(dets)
    monkeypatch.setattr("juggletrack.analyze.uncounted_stretches", lambda flights, result: [])
    assert analyze_detections(dets) == named.model_copy(update={"uncounted": None})


@pytest.fixture
def analyze(tmp_path):
    """Runs the command on these boxes over a black video. Returns its messages and the saved result."""
    def run(dets, out, *options):
        video, boxes = tmp_path / "practice.mp4", tmp_path / "boxes.jsonl"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 48))
        for _ in range(max(d.frame_idx for d in dets) + 30):
            writer.write(np.zeros((48, 64, 3), np.uint8))
        writer.release()
        save_detections_jsonl(dets, boxes)
        done = CliRunner().invoke(app, ["analyze", str(video), "--detections", str(boxes), "--no-overlay",
                                        "--out", str(tmp_path / out), *options])
        assert done.exit_code == 0, done.output
        saved = (tmp_path / out / "analysis.json").read_bytes()
        return " ".join(done.stderr.split()), SessionResult.model_validate_json(saved)
    return run


def _suggested(messages):
    """The options as a user would copy them, up to the next space."""
    return [m.split() for m in re.findall(r"--from-s \S+ --to-s \S+", messages)]


def test_the_suggested_options_show_the_missing_catches(analyze):
    dets = _after(_after(_streak(NEAR), _streak(CLOSE, throws=40, seed=2)), _streak(NEAR, throws=17, seed=3))
    messages, whole = analyze(dets, "whole")
    parts = _suggested(messages)
    assert [r.catches for r in whole.runs] == [40] and len(parts) == 2
    assert re.findall(r"--out (\w+)", messages) == ["part1", "part2"]
    for part, options, catches in zip(whole.uncounted, parts, [14, 17]):
        messages, alone = analyze(dets, "part", *options)
        assert _suggested(messages) == [] and [r.catches for r in alone.runs] == [catches]
        assert part.catches == catches and [float(options[i]) for i in (1, 3)] == [part.start_t, part.end_t]


def _two_places(first, pause):
    """A counted streak, soon after it one from nearer, and later the longest one."""
    both = _after(first, _streak(CLOSE, throws=20, seed=2), pause=pause)
    return _after(both, _streak(NEAR, throws=30, seed=3), pause=6.)


def test_the_options_leave_a_counted_streak_out_of_the_part(analyze):
    dets = _two_places(_streak(NEAR, 11, drop=10), 1.)
    messages, whole = analyze(dets, "whole")
    assert [(r.catches, r.end_reason) for r in whole.runs] == [(10, "drop"), (30, "stop")]
    options, = _suggested(messages)
    assert float(options[1]) > whole.runs[0].end_t
    assert "1 more streak of 20 catches" in messages and "does not show" not in messages
    _, alone = analyze(dets, "part", *options)
    assert [r.catches for r in alone.runs] == [20]


def test_the_message_names_a_streak_that_the_options_hide(analyze):
    # Without a real pause the margin of the part reaches into the counted streak.
    dets = _two_places(_streak(NEAR), .1)
    messages, whole = analyze(dets, "whole")
    counted = whole.runs[0]
    assert counted.catches == 14 and whole.uncounted[0].start_t == 0
    _, alone = analyze(dets, "part", *_suggested(messages)[0])
    assert [r.catches for r in alone.runs] == [20]
    assert "1 more streak of 20 catches" in messages and "--out part1." in messages
    assert (f"does not show the whole streak of 14 catches from {counted.start_t:.1f}s "
            f"to {counted.end_t:.1f}s.") in messages


def test_a_shorter_part_must_show_the_missing_streak(monkeypatch):
    dets = _two_places(_streak(NEAR), 1.)
    assert analyze_detections(dets).uncounted[0].start_t > 7
    monkeypatch.setattr("juggletrack.analyze.around_missing", lambda part, runs: (17., 19.))
    part, = analyze_detections(dets).uncounted
    assert part.start_t == 0 and part.catches == 20


def test_a_shorter_part_must_show_every_missing_streak(monkeypatch):
    # The shorter part cuts into the first of two missing streaks.
    dets = _after(_streak(NEAR), _streak(CLOSE, throws=8, seed=4), pause=.1)
    dets = _after(_after(dets, _streak(CLOSE, throws=20, seed=2), pause=1.8), _streak(NEAR, throws=30, seed=3), pause=6.)
    monkeypatch.setattr("juggletrack.analyze.around_missing", lambda part, runs: (9.5, 21.))
    part, = analyze_detections(dets).uncounted
    assert part.start_t == 0 and [s.catches for s in part.streaks] == [8, 20]


def test_a_part_that_hides_nothing_keeps_its_times(monkeypatch):
    dets = _after(_streak(NEAR), _streak(CLOSE, throws=20, seed=2))
    named = analyze_detections(dets)
    monkeypatch.setattr("juggletrack.analyze.around_missing", lambda part, runs: (0., 7.5))
    assert analyze_detections(dets) == named


def _part(*streaks):
    streaks = [PartStreak(start_t=a, end_t=b, catches=n) for a, b, n in streaks]
    return UncountedPart(start_t=9, end_t=41, catches=sum(s.catches for s in streaks), streaks=streaks)


def _run(start, end, catches):
    return Run(start_t=start, end_t=end, catches=catches, throws=catches, end_reason="stop", arc_ids=[])


@pytest.mark.parametrize("streaks, runs, adds", [
    ([(10, 20, 14)], [], "has 1 more streak of 14 catches."),
    ([(10, 20, 14)], [(10, 19, 0), (50, 60, 30)], "has 1 more streak of 14 catches."),
    ([(10, 20, 14), (25, 30, 9), (35, 40, 3)], [], "has 3 more streaks of 14, 9 and 3 catches."),
    ([(10, 20, 14), (25, 30, 1), (35, 36, 0)], [], "has 2 more streaks of 14 and 1 catches."),
    ([(10, 20, 17)], [(10, 13, 4), (14, 16, 2), (25, 26, 0), (50, 60, 30)], "has 17 catches instead of 6."),
    ([(10, 20, 17), (30, 31, 1)], [(10, 13, 4)],
     "has 1 more streak of 1 catch and 17 catches instead of 4 in the others."),
    ([(10, 20, 17), (30, 40, 14)], [(10, 13, 4)],
     "has 1 more streak of 14 catches and 17 catches instead of 4 in the others."),
    ([(10, 20, 17), (30, 40, 14)], [(11, 19, 17)], "has 1 more streak of 14 catches."),
    ([(10, 20, 17), (30, 40, 14)], [(11, 19, 16)], "has 1 more streak of 14 catches."),
])
def test_the_message_says_what_the_part_adds(streaks, runs, adds):
    message = _uncounted_notice(_part(*streaks), [_run(*run) for run in runs], 1)
    assert f"between 9s and 41s, that part {adds}" in message and "does not show" not in message


@pytest.mark.parametrize("streaks, times", [
    ([(12, 15, 8), (20.04, 25, 9), (30, 35.02, 3)], (19., 36.)),
    ([(9.5, 11.5, 8), (25, 40.5, 9)], (9, 41)),
    ([(12, 15, 8)], None),
])
def test_the_shorter_part_reaches_around_all_missing_streaks(streaks, times):
    assert around_missing(_part(*streaks), [_run(13, 14, 8)]) == times


def test_the_message_names_each_streak_that_would_be_hidden():
    runs = [_run(10, 15, 8), _run(20, 25, 12), _run(30, 35, 5), _run(45, 50, 9)]
    message = _uncounted_notice(_part((10, 15, 30), (20, 25, 11)), runs, 2)
    assert re.findall(r"whole streak of (\d+) catches from (\S+)s to (\S+)s", message) == [
        ("12", "20.0", "25.0"), ("5", "30.0", "35.0")]
    assert "--out part2." in message


def test_a_streak_that_overlaps_a_counted_one_a_little_is_another_streak():
    message = _uncounted_notice(_part((15, 30, 26)), [_run(-.1, 20, 13)], 1)
    assert "has 1 more streak of 26 catches." in message
    assert "does not show the whole streak of 13 catches from 0.0s to 20.0s." in message


@pytest.mark.parametrize("start, adds", [(6, "1 more streak of 26 catches"), (3, "26 catches instead of 13")])
def test_two_counts_of_one_streak_share_four_fifths_of_the_shorter_one(start, adds):
    assert f" has {adds}." in _uncounted_notice(_part((start, 30, 26)), [_run(0, 20, 13)], 1)


def test_a_part_without_missing_catches_is_not_named(monkeypatch, analyze):
    # --recover-low-catches can raise a run after the parts were chosen.
    monkeypatch.setattr("juggletrack.arcs.uncounted.lacks_catches", lambda part, runs: False)
    messages, whole = analyze(_after(_streak(NEAR), _streak(CLOSE, throws=20, seed=2)), "whole")
    assert whole.uncounted and "that part has" not in messages


def test_a_part_saved_without_its_streaks_can_be_read():
    part = UncountedPart.model_validate({"start_t": 1., "end_t": 2., "catches": 3})
    assert part.streaks == []


def test_the_suggested_options_stay_within_the_given_times(analyze):
    dets = _after(_streak(NEAR), _streak(CLOSE, throws=20, seed=2))
    messages, _ = analyze(dets, "late", "--from-s", "2.25")
    assert _suggested(messages)[0][1] == "2.25"
    dets = _after(_streak(CLOSE, throws=20, seed=2), _streak(NEAR))
    end = f"{max(d.t for d in dets) - .3:.1f}7"
    messages, _ = analyze(dets, "early", "--to-s", end)
    assert _suggested(messages)[0][3] == end
