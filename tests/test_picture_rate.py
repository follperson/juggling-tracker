"""The hint of `live` when a webcam gives fewer pictures a second than the counter needs."""
import json
import signal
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


def _feed(gaps, worked=0.):
    rate, t = PictureRate(), 0.
    answers = [rate.feed(t, 0.)]
    for gap in gaps:
        t += gap
        answers.append(rate.feed(t, worked))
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
    assert answers[-1].cause == "unclear"


def test_a_camera_that_gets_slower_is_named_after_both_advices():
    _, answers = _feed([1 / 30] * 600 + [1 / 15] * 300, worked=.029)
    causes = [answer.cause for answer in answers if answer]
    assert set(causes) == {"unclear", "camera"}
    assert set(causes[-150:]) == {"camera"}


@pytest.mark.parametrize("too_long,cause", [(6, "computer"), (4, "camera")])
def test_most_of_the_late_pictures_name_the_cause(too_long, cause):
    rate = PictureRate()
    answers = [rate.feed(i / 15, .04 if i % 10 < too_long else .02) for i in range(200)]
    assert answers[-1].cause == cause


@pytest.mark.parametrize("in_time,cause", [(1, "camera"), (3, "unclear")])
def test_a_slow_camera_may_be_in_time_now_and_then(in_time, cause):
    _, answers = _feed(([1 / 14] * (10 - in_time) + [1 / 21] * in_time) * 20, worked=.02)
    assert answers[-1].cause == cause


def test_pictures_with_the_same_time_do_not_end_the_session():
    rate = PictureRate()
    answers = [rate.feed(t, worked) for step in range(100) for t, worked in [(step * .12, .05), (step * .12, .001)]]
    assert answers[-1].cause == "computer"


def test_the_answer_ends_with_the_slow_time_and_the_slowest_rate_stays():
    rate, answers = _feed([1 / 10] * 120 + [1 / 30] * 330)
    assert answers[120] and not answers[-1]
    assert rate.slowest == pytest.approx(10)


def test_a_few_slow_seconds_are_not_enough():
    _, answers = _feed([1 / 30] * 300 + [1 / 10] * 45 + [1 / 30] * 300)
    assert not any(answers)
    _, answers = _feed([1 / 10] * 45)
    assert not any(answers)


def _webcam(monkeypatch, rate, work=.02, detector=None, keeps_newest=False, uneven=(0.,)):
    """A webcam and a clock. Each picture takes `work` seconds, and the next comes when the camera
    sends it. `uneven` is by how many seconds its pictures are late, in turn."""
    work = cycle(work if isinstance(work, tuple) else [work])
    now, left, last = [0.], [round(15 * rate)], [0]

    def sent(number):
        return number / rate + uneven[number % len(uneven)]

    def read():
        if not left[0]:
            return False, None
        left[0] -= 1
        newest = last[0]
        while sent(newest + 1) <= now[0] + 1e-6:
            newest += 1
        # OpenCV on a Mac hands over only a picture that comes after the call.
        if not keeps_newest or newest == last[0]:
            newest += 1
            now[0] = sent(newest)
        last[0] = newest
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
    monkeypatch.setattr(live, "draw_live_text", lambda frame, large, lines: drawn.extend(lines))
    live.run_live(0, _webcam(monkeypatch, rate, work), display=False)
    assert capsys.readouterr().err.splitlines() == ([hint] if hint else [])
    shown = {text for text in drawn if "pictures a second" in text}
    assert shown == ({f"Only {hint.split('only ')[1][:2]} pictures a second: {hint.split(': ')[-1]}"}
                     if hint else set())


@pytest.mark.parametrize("uneven", [(0., .004, .008, .002, .006), (0., .012, .003, .009)])
@pytest.mark.parametrize("rate,work,causes", [
    # Work around 1/30 s already misses many pictures.
    (30, (.031, .036, .039, .034, .038, .033, .037), {"this computer", "the counter"}),
    (30, (.032, .05, .03, .07, .031, .06, .03), {"this computer", "the counter"}),
    # Work just under 1/30 s does as well, and then the camera looks like a slow one.
    (30, .031, {"the counter"}),
    (15, (.02, .024, .022), {"the camera"}),
    (15, (.027, .031, .029), {"the camera"}),
    # One picture in four takes too long, but the camera is late for the others as well.
    (15, (.02, .024, .05, .022), {"the camera"}),
    (15, (.036, .044, .04), {"this computer"}),
])
def test_an_uneven_camera_is_blamed_only_when_it_is_slow(monkeypatch, capsys, uneven, rate, work, causes):
    live.run_live(0, _webcam(monkeypatch, rate, work, uneven=uneven), display=False)
    printed = capsys.readouterr().err.splitlines()
    assert printed
    assert {" ".join(line.split()[1:3]) for line in printed} <= causes


def test_live_gives_the_advice_for_both_when_it_cannot_tell(monkeypatch, capsys):
    drawn = []
    monkeypatch.setattr(live, "draw_live_text", lambda frame, large, lines: drawn.extend(lines))
    live.run_live(0, _webcam(monkeypatch, 30, .031, uneven=(0., .004)), display=False)
    assert capsys.readouterr().err.splitlines() == [
        "hint: the counter gets only 15 pictures a second, which can cost catches and drops: "
        "close other programs first, then add light"]
    assert "Only 15 pictures a second: close other programs first, then add light" in drawn


@pytest.mark.parametrize("rate,work,hint", [
    (30, .04, ""),
    (30, .06, "this computer is too busy and counts only 17 pictures"),
    (10, .02, "the camera sends only 10 pictures"),
])
def test_the_cause_holds_for_a_webcam_that_keeps_its_newest_picture(monkeypatch, capsys, rate, work, hint):
    live.run_live(0, _webcam(monkeypatch, rate, work, keeps_newest=True), display=False)
    printed = capsys.readouterr().err
    assert hint in printed and bool(hint) == bool(printed)


def test_the_hint_costs_nothing_when_the_terminal_is_gone(monkeypatch):
    def write(_text):
        raise OSError("the terminal is gone")

    detector = _webcam(monkeypatch, 10)
    monkeypatch.setattr("sys.stderr", SimpleNamespace(write=write))
    _, fps = live.run_live(0, detector, display=False)
    assert fps == pytest.approx(10)


def test_a_failed_read_counts_as_waiting_for_the_camera(monkeypatch, capsys):
    detector = _webcam(monkeypatch, 10)
    camera, tries = live.cv2.VideoCapture(0), count()
    working = camera.read
    camera.read = lambda: (False, None) if next(tries) % 2 and working()[0] else working()
    live.run_live(0, detector, display=False)
    assert "the camera sends only 5 pictures" in capsys.readouterr().err


@pytest.mark.parametrize("rate,work,uneven,hint", [
    (15, .06, (0.,), "close apps"),
    (15, .02, (0.,), "add light"),
    (30, .031, (0., .004), "close apps"),
])
def test_the_juggler_can_read_what_to_do_after_the_streak(monkeypatch, rate, work, uneven, hint):
    first = simulate_cascade(n_throws=10, fps=15., seed=1).detections
    again = [d.model_copy(update={"frame_idx": d.frame_idx + 135, "t": d.t + 9}) for d in first]
    read, running = [], []
    monkeypatch.setattr(live, "draw_live_text", lambda frame, large, lines: read.append(large))
    live.run_live(0, _webcam(monkeypatch, rate, work, FakeDetector(first + again), uneven=uneven), display=False,
                  on_state=lambda state, _: running.append(state.run_active))
    # The next streak hides it like the small line, even before its first catch.
    assert {(run, large.final, large.hint) for run, large in zip(running, read, strict=True) if large} == {
        (True, False, ""), (False, False, ""), (False, True, hint), (True, True, "")}


def test_the_large_hint_does_not_flicker_when_the_rate_is_just_at_the_limit(monkeypatch):
    slow = cycle([True, False])
    monkeypatch.setattr(PictureRate, "feed", lambda *_: SimpleNamespace(cause="camera", per_second=19.6)
                        if next(slow) else None)
    sim, read = simulate_cascade(n_throws=10, seed=1), []
    monkeypatch.setattr(live, "draw_live_text", lambda frame, large, lines: read.append(large))
    live.run_live(0, _webcam(monkeypatch, 30, detector=FakeDetector(sim.detections)), display=False)
    assert {large.hint for large in read if large and large.final} == {"add light"}


def test_the_window_shows_it_only_between_streaks(monkeypatch):
    sim = simulate_cascade(n_throws=20, fps=15., seed=1)
    drawn, seen = [], []
    monkeypatch.setattr(live, "draw_live_text", lambda frame, large, lines: drawn.extend(lines))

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
    ("0", ["--max-frames", "1"], None),
    ("0", ["--max-frames", "45"], None),
    ("clip.mp4", [], None),
])
def test_the_session_file_keeps_the_rate_of_a_webcam(monkeypatch, tmp_path, source, options, saved):
    result, session = _live_command(monkeypatch, tmp_path, _webcam(monkeypatch, 10), source, *options)
    assert result.exit_code == 0, result.output
    assert session.get("pictures_per_second") == saved


@pytest.mark.usefixtures("unhandled_signals_fail_the_test")
@pytest.mark.parametrize("ending", ["SIGINT", "SIGTERM", "SIGHUP", "error"])
@pytest.mark.parametrize("last,saved", [(100, {"mean": 10., "slowest_10_s": 10.}), (20, None)])
def test_the_rate_is_saved_however_the_session_ends(monkeypatch, tmp_path, ending, last, saved):
    detector = _webcam(monkeypatch, 10)
    detect, seen = detector.detect, []

    def detect_and_end(frame, idx, t):
        seen.append(idx)
        if idx == last:
            if ending == "error":
                raise RuntimeError("the detector failed")
            signal.raise_signal(getattr(signal, ending))
        return detect(frame, idx, t)

    detector.detect = detect_and_end
    _, session = _live_command(monkeypatch, tmp_path, detector, "0")
    assert seen[-1] == last
    assert session.get("pictures_per_second") == saved


def _live_command(monkeypatch, folder, detector, source, *options):
    monkeypatch.setattr("juggletrack.detect.yolo.YOLODetector", lambda *_, **__: detector)
    weights = folder / "best.pt"
    weights.touch()
    result = CliRunner().invoke(app, ["live", source, "--no-display", "--model", str(weights),
                                      "--out", str(folder), *options])
    return result, json.loads((folder / "live_session.json").read_text())
