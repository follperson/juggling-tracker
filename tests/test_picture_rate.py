"""The hint of `live` when a webcam gives fewer pictures a second than the counter needs."""
import json
from itertools import count, cycle
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline import live
from juggletrack.pipeline.framing import PictureRate
from juggletrack.sim import simulate_cascade


def _feed(gaps):
    rate, t = PictureRate(), 0.
    answers = [rate.feed(t, 0.)]
    for gap in gaps:
        t += gap
        answers.append(rate.feed(t, waited=gap))
    return rate, answers


@pytest.mark.parametrize("per_second,slow", [(30, False), (24, False), (20, False), (19, True), (15, True), (7.5, True)])
def test_only_a_rate_below_20_is_too_low(per_second, slow):
    rate, answers = _feed([1 / per_second] * round(12 * per_second))
    assert bool(answers[-1]) == slow
    assert rate.slowest == pytest.approx(per_second)
    if slow:
        assert answers[-1].per_second == pytest.approx(per_second)


@pytest.mark.parametrize("stall", [3.5, 60.])
def test_one_stall_is_no_slow_camera(stall):
    rate, answers = _feed([1 / 30] * 300 + [stall] + [1 / 30] * 300)
    assert not any(answers)
    assert rate.slowest == pytest.approx(30)


def test_pictures_that_come_in_pairs_are_judged_by_their_average():
    # Most gaps are short, but only 15 pictures a second arrive.
    _, answers = _feed([1 / 60, 1 / 60, 1 / 6] * 60)
    assert answers[-1].per_second == pytest.approx(15, abs=.5)
    assert not answers[-1].computer_busy


def test_the_answer_ends_with_the_slow_time_and_the_slowest_rate_stays():
    rate, answers = _feed([1 / 10] * 120 + [1 / 30] * 330)
    assert answers[120] and not answers[-1]
    assert rate.slowest == pytest.approx(10)


def test_a_few_slow_seconds_are_not_enough():
    _, answers = _feed([1 / 30] * 300 + [1 / 10] * 45 + [1 / 30] * 300)
    assert not any(answers)
    _, answers = _feed([1 / 10] * 45)
    assert not any(answers)


def _webcam(monkeypatch, rate, work=.02, detector=None):
    """A webcam and a clock. Each picture takes `work` seconds, and the next comes when the camera sends it."""
    work = cycle(work if isinstance(work, tuple) else [work])
    now, left = [0.], [round(15 * rate)]

    def read():
        if not left[0]:
            return False, None
        left[0] -= 1
        # Only a picture that comes after the call is handed over.
        now[0] = (int(now[0] * rate + 1e-6) + 1) / rate
        return True, np.zeros((240, 320, 3), np.uint8)

    def detect(frame, idx, t):
        now[0] += next(work)
        return detector.detect(frame, idx, t) if detector else []

    camera = SimpleNamespace(isOpened=lambda: True, read=read, get=lambda _: rate, release=lambda: None)
    monkeypatch.setattr(live.cv2, "VideoCapture", lambda _: camera)
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(live, "perf_counter", lambda: now[0])
    return SimpleNamespace(detect=detect)


@pytest.mark.parametrize("rate,work,hint", [
    (30, .02, None),
    (30, .04, "hint: this computer is too busy and counts only 15 pictures a second, which can "
              "cost catches and drops: close other programs"),
    # The computer is ready in time for two of three pictures. The third costs the rate.
    (30, (.025, .025, .1), "hint: this computer is too busy and counts only 15 pictures a second, "
                           "which can cost catches and drops: close other programs"),
    # This camera sends nearly 20, and every second picture takes too long.
    (19.6, (.02, .06), "hint: this computer is too busy and counts only 13 pictures a second, "
                       "which can cost catches and drops: close other programs"),
    (10, .02, "hint: the camera sends only 10 pictures a second, which can cost catches and "
              "drops: add light"),
])
def test_live_names_the_cause_once_and_shows_it_in_the_break(monkeypatch, capsys, rate, work, hint):
    drawn = []
    monkeypatch.setattr(live, "draw_hud", lambda frame, text, y: drawn.append(text))
    live.run_live(0, _webcam(monkeypatch, rate, work), display=False)
    assert capsys.readouterr().err.splitlines() == ([hint] if hint else [])
    shown = {text for text in drawn if "pictures a second" in text}
    assert shown == ({f"Only {hint.split('only ')[1][:2]} pictures a second: {hint.split(': ')[-1]}"}
                     if hint else set())


def test_a_failed_read_counts_as_waiting_for_the_camera(monkeypatch, capsys):
    detector = _webcam(monkeypatch, 10)
    camera, tries = live.cv2.VideoCapture(0), count()
    working = camera.read
    camera.read = lambda: (False, None) if next(tries) % 2 and working()[0] else working()
    live.run_live(0, detector, display=False)
    assert "the camera sends only 5 pictures" in capsys.readouterr().err


def test_the_window_shows_it_only_between_streaks(monkeypatch):
    sim = simulate_cascade(n_throws=20, fps=15., seed=1)
    drawn, seen = [], []
    monkeypatch.setattr(live, "draw_hud", lambda frame, text, y: drawn.append(text))

    def on_state(state, frame):
        seen.append((state.run_active, any("pictures a second" in text for text in drawn)))
        drawn.clear()

    live.run_live(0, _webcam(monkeypatch, 15, detector=FakeDetector(sim.detections)),
                  display=False, on_state=on_state)
    first = seen.index((False, True))
    assert (True, False) in seen[75:first]
    assert (True, True) not in seen


def test_a_slow_video_file_gives_no_hint(monkeypatch, capsys):
    live.run_live("practice.mp4", _webcam(monkeypatch, 10), display=False)
    assert "pictures a second" not in capsys.readouterr().err


@pytest.mark.parametrize("source,options,saved", [
    ("0", [], {"mean": 10., "slowest_10_s": 10.}),
    ("0", ["--catch-matching", "time"], {"mean": 10., "slowest_10_s": 10.}),
    ("0", ["--max-frames", "3"], {"mean": 10., "slowest_10_s": None}),
    ("clip.mp4", [], None),
])
def test_the_session_file_keeps_the_rate_of_a_webcam(monkeypatch, tmp_path, source, options, saved):
    detector = _webcam(monkeypatch, 10)
    monkeypatch.setattr("juggletrack.detect.yolo.YOLODetector", lambda *_, **__: detector)
    weights = tmp_path / "best.pt"
    weights.touch()
    result = CliRunner().invoke(app, ["live", source, "--no-display", "--model", str(weights),
                                      "--out", str(tmp_path), *options])
    assert result.exit_code == 0, result.output
    assert json.loads((tmp_path / "live_session.json").read_text()).get("pictures_per_second") == saved
