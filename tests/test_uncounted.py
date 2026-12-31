"""Throws that the count lacks because they do not fit the values of the rest."""
import re

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.analyze import AnalyzeConfig, analyze_detections
from juggletrack.arcs.extract import extract_arcs
from juggletrack.arcs.uncounted import uncounted_stretches
from juggletrack.cli import app
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.sim import CascadeParams, simulate_cascade
from juggletrack.types import Arc, SessionResult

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
    (start, end), = result.uncounted
    assert start == pytest.approx(max(missing.start_t - 1, 0), abs=.4)
    assert end == pytest.approx(missing.end_t + 1, abs=.4)
    assert SessionResult.model_validate_json(result.model_dump_json()).uncounted == result.uncounted


@pytest.mark.parametrize("second", [NEAR, HIGH_THROWS])
def test_a_complete_count_names_nothing(second):
    result = analyze_detections(_after(_streak(NEAR), _streak(second, throws=20, drop=19, seed=2), pause=20.0))
    assert result.uncounted is None and "uncounted" not in result.model_dump()


def test_a_part_that_shows_no_more_alone_is_not_named(monkeypatch):
    dets = _after(_streak(NEAR), _streak(CLOSE, throws=20, seed=2))
    missing, = analyze_detections(dets).uncounted
    counted = (missing[1] + 1, max(d.t for d in dets) + 1)
    monkeypatch.setattr("juggletrack.analyze.uncounted_stretches",
                        lambda flights, result: ([missing, counted] if result.meta["n_detections"] == len(dets)
                                                 else []))
    assert analyze_detections(dets).uncounted == [missing]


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


def test_analyze_says_how_to_count_the_part_alone(tmp_path):
    video, boxes = tmp_path / "two.mp4", tmp_path / "boxes.jsonl"
    first = _streak(NEAR)
    dets = _after(first, _streak(CLOSE, throws=20, seed=2))
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 48))
    for _ in range(max(d.frame_idx for d in dets) + 30):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    save_detections_jsonl(dets, boxes)

    def run(out, *options):
        return CliRunner().invoke(app, ["analyze", str(video), "--detections", str(boxes), "--no-overlay",
                                        "--out", str(tmp_path / out), *options])

    whole = run("whole")
    assert whole.exit_code == 0, whole.output
    # Copied as a user would, up to the next space.
    options = re.search(r"--from-s \S+ --to-s \S+", whole.stderr.replace("\n", " ")).group().split()
    part = run("part", *options)
    assert part.exit_code == 0 and "are not in the count" not in part.stderr
    counted = SessionResult.model_validate_json((tmp_path / "part" / "analysis.json").read_bytes())
    alone = analyze_detections(first, AnalyzeConfig())
    assert [r.catches for r in counted.runs] == [r.catches for r in alone.runs]
