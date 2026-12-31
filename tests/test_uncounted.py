"""Throws that the count lacks because they do not fit the values of the rest."""
import re

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.analyze import AnalyzeConfig, analyze_detections
from juggletrack.arcs.extract import extract_arcs
from juggletrack.arcs.uncounted import lacks_catches, uncounted_stretches
from juggletrack.cli import app
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.sim import CascadeParams, simulate_cascade
from juggletrack.types import Arc, Run, SessionResult, UncountedPart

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
    for part, options, catches in zip(whole.uncounted, parts, [14, 17]):
        messages, alone = analyze(dets, "part", *options)
        assert _suggested(messages) == [] and [r.catches for r in alone.runs] == [catches]
        assert part.catches == catches and [float(options[i]) for i in (1, 3)] == [part.start_t, part.end_t]


def test_the_suggested_options_stay_within_the_given_times(analyze):
    dets = _after(_streak(NEAR), _streak(CLOSE, throws=20, seed=2))
    messages, _ = analyze(dets, "late", "--from-s", "2.25")
    assert _suggested(messages)[0][1] == "2.25"
    dets = _after(_streak(CLOSE, throws=20, seed=2), _streak(NEAR))
    end = f"{max(d.t for d in dets) - .3:.1f}7"
    messages, _ = analyze(dets, "early", "--to-s", end)
    assert _suggested(messages)[0][3] == end
