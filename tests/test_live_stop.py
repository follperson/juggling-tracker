"""However a live session ends, the command keeps what it counted."""
import json
import os
import signal
from functools import cache
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack import cli
from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline import live
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.pipeline.realtime import RealtimeAnalyzer
from tests.helpers import write_test_video
from tests.test_realtime import _two_run_stream

SIGNALS = [signal.SIGINT, signal.SIGTERM, signal.SIGHUP]
# Pictures of the made-up practice, which has two streaks and three seconds of pause.
BEFORE_CATCHES, IN_STREAK, IN_PAUSE = 5, 80, 180


pytestmark = pytest.mark.usefixtures("unhandled_signals_fail_the_test")


@pytest.fixture(autouse=True)
def leave_the_screen_alone(monkeypatch):
    monkeypatch.setattr(live, "_keep_screen_on", lambda: None)


@pytest.fixture(scope="module")
def practice(tmp_path_factory):
    folder = tmp_path_factory.mktemp("practice")
    detections = _two_run_stream(gap_s=3.0)
    video, boxes = folder / "practice.mp4", folder / "boxes.jsonl"
    write_test_video(video, n_frames=max(d.frame_idx for d in detections) + 1, size=(64, 48))
    save_detections_jsonl(detections, boxes)

    def run(out, *options):
        return CliRunner().invoke(cli.app, [
            "live", str(video), "--detections", str(boxes), "--out", str(out), "--no-display", *options])
    return run


@pytest.fixture(scope="module")
def stopped_after(tmp_path_factory, practice):
    """The saved session and the printed streaks of a run with that --max-frames."""
    @cache
    def run(pictures):
        out = tmp_path_factory.mktemp("expected")
        result = practice(out, "--max-frames", str(pictures))
        assert result.exit_code == 0, result.output
        return saved(out), streaks(result)
    return run


def saved(out):
    session = json.loads((out / "live_session.json").read_text())
    del session["last_analysis_ms"]
    return session


def streaks(result):
    return [line for line in result.output.splitlines() if line.startswith("run ")]


def at_picture(monkeypatch, number, action):
    detect = FakeDetector.detect

    def patched(self, frame, idx, t):
        if idx == number:
            action()
        return detect(self, frame, idx, t)

    monkeypatch.setattr(FakeDetector, "detect", patched)


def before(monkeypatch, owner, name, action):
    original = getattr(owner, name)

    def patched(*args, **kwargs):
        action()
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, patched)


@pytest.mark.parametrize(("number", "times"), [(signal.SIGINT, 1), *((number, 2) for number in SIGNALS)])
@pytest.mark.parametrize(("moment", "n_streaks"), [
    (BEFORE_CATCHES, 0), (IN_STREAK, 1), (IN_PAUSE, 1), ("finishing", 1), ("saving", 1)])
def test_a_signal_saves_the_session_up_to_that_picture(
        tmp_path, monkeypatch, practice, stopped_after, moment, n_streaks, number, times):
    (tmp_path / "live_session.json").write_text("earlier")
    options = []

    def send():
        for _ in range(times):
            os.kill(os.getpid(), number)

    if isinstance(moment, int):
        session, lines = stopped_after(moment + 1)
        at_picture(monkeypatch, moment, send)
    else:
        session, lines = stopped_after(IN_STREAK)
        options = ["--max-frames", str(IN_STREAK)]
        before(monkeypatch, *((RealtimeAnalyzer, "finalize") if moment == "finishing" else (cli, "_set_aside")), send)
    result = practice(tmp_path, *options)

    assert result.exit_code == 0, result.output
    assert saved(tmp_path) == session
    assert streaks(result) == lines
    assert len(lines) == n_streaks
    assert (tmp_path / "live_session-1.json").read_text() == "earlier"


def test_only_a_later_repeat_interrupts(monkeypatch):
    now = 100.0
    monkeypatch.setattr(live.time, "monotonic", lambda: now)
    stop = live.SessionStop()
    with stop.on_signals():
        assert not stop.requested
        os.kill(os.getpid(), signal.SIGINT)
        assert stop.requested
        now = 100.9
        os.kill(os.getpid(), signal.SIGTERM)
        now = 101.1
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGINT)
        now = 102.0
        os.kill(os.getpid(), signal.SIGINT)


def test_a_later_repeat_gets_out_of_a_detector_that_hangs(tmp_path, monkeypatch, practice, stopped_after):
    session, _ = stopped_after(IN_STREAK)
    monkeypatch.setattr(live, "_REPEAT_S", 0)

    def hang():
        while True:
            os.kill(os.getpid(), signal.SIGINT)

    at_picture(monkeypatch, IN_STREAK, hang)
    assert practice(tmp_path).exit_code == 0
    assert saved(tmp_path) == session


def test_a_later_repeat_while_the_camera_closes_keeps_the_session(tmp_path, monkeypatch, practice, stopped_after):
    session, _ = stopped_after(IN_STREAK + 1)
    monkeypatch.setattr(live, "_REPEAT_S", 0)
    capture = live.cv2.VideoCapture
    stopping = False

    def press():
        nonlocal stopping
        stopping = True
        os.kill(os.getpid(), signal.SIGINT)

    def open_slow_camera(source):
        cap = capture(source)

        def release():
            cap.release()
            if stopping:
                os.kill(os.getpid(), signal.SIGINT)

        return SimpleNamespace(isOpened=cap.isOpened, get=cap.get, grab=cap.grab, read=cap.read, release=release)

    monkeypatch.setattr(live.cv2, "VideoCapture", open_slow_camera)
    at_picture(monkeypatch, IN_STREAK, press)
    before(monkeypatch, RealtimeAnalyzer, "finalize", press)
    assert practice(tmp_path).exit_code == 0
    assert saved(tmp_path) == session


@pytest.mark.parametrize(("owner", "name"), [(RealtimeAnalyzer, "finalize"), (cli, "_set_aside")])
def test_one_later_repeat_during_the_saving_keeps_the_session(
        tmp_path, monkeypatch, practice, stopped_after, owner, name):
    session, _ = stopped_after(IN_STREAK + 1)
    monkeypatch.setattr(live, "_REPEAT_S", 0)

    def press():
        os.kill(os.getpid(), signal.SIGINT)

    at_picture(monkeypatch, IN_STREAK, press)
    before(monkeypatch, owner, name, press)
    assert practice(tmp_path).exit_code == 0
    assert saved(tmp_path) == session


def test_a_second_later_repeat_gets_out_of_a_save_that_hangs(tmp_path, monkeypatch, practice):
    (tmp_path / "live_session.json").write_text("earlier")
    monkeypatch.setattr(live, "_REPEAT_S", 0)

    def hang():
        while True:
            os.kill(os.getpid(), signal.SIGINT)

    before(monkeypatch, cli, "_set_aside", hang)
    assert practice(tmp_path).exit_code == 130
    assert [(p.name, p.read_text()) for p in tmp_path.glob("*.json")] == [("live_session.json", "earlier")]


def test_an_ignored_signal_stays_ignored(tmp_path, monkeypatch, practice, stopped_after):
    """nohup starts the command with SIGHUP ignored, so that practice goes on."""
    session, _ = stopped_after(IN_STREAK)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    at_picture(monkeypatch, BEFORE_CATCHES, lambda: os.kill(os.getpid(), signal.SIGHUP))
    practice(tmp_path, "--max-frames", str(IN_STREAK))
    assert saved(tmp_path) == session


def test_a_detector_error_saves_the_session_and_is_shown(tmp_path, monkeypatch, practice, stopped_after):
    def fail():
        raise RuntimeError("out of memory")

    session, lines = stopped_after(IN_PAUSE)
    at_picture(monkeypatch, IN_PAUSE, fail)
    result = practice(tmp_path)
    assert result.exit_code == 1
    assert str(result.exception) == "out of memory" and "out of memory" not in result.output
    assert saved(tmp_path) == session
    assert streaks(result) == lines != []


@pytest.mark.parametrize(("later", "shown", "exit_code"), [
    (ValueError("not finite"), "not finite", 1),
    (cli.typer.BadParameter("source changed"), "source changed", 2),
    (KeyboardInterrupt(), "130", 130)])
@pytest.mark.parametrize(("owner", "name"), [(RealtimeAnalyzer, "finalize"), (cli, "_set_aside")])
def test_a_later_error_does_not_hide_the_one_of_the_detector(
        tmp_path, monkeypatch, practice, owner, name, later, shown, exit_code):
    def fail(error):
        raise error

    at_picture(monkeypatch, IN_PAUSE, lambda: fail(RuntimeError("out of memory")))
    before(monkeypatch, owner, name, lambda: fail(later))
    result = practice(tmp_path)
    assert result.exit_code == exit_code
    everything = f"{result.output}{result.exception!r}"
    assert everything.count("RuntimeError: out of memory") == 1
    assert everything.index("RuntimeError: out of memory") < everything.index(shown)


def test_a_full_disk_does_not_hide_the_error_of_the_detector(tmp_path, monkeypatch, practice):
    def fail(error):
        raise error

    at_picture(monkeypatch, IN_PAUSE, lambda: fail(RuntimeError("out of memory")))
    before(monkeypatch, cli, "_set_aside", lambda: fail(OSError(28, "No space left on device")))
    result = practice(tmp_path)
    assert (result.exit_code, str(result.exception)) == (1, "out of memory")
    assert "this session could not be saved: No space left on device" in result.output


def test_a_window_error_saves_the_session(tmp_path, monkeypatch, practice, stopped_after):
    session, _ = stopped_after(IN_STREAK + 1)
    shown = []

    def show(_title, _image):
        shown.append(True)
        if len(shown) > IN_STREAK:
            raise RuntimeError("window is gone")

    monkeypatch.setattr(live.cv2, "imshow", show)
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: -1)
    monkeypatch.setattr(live.cv2, "destroyAllWindows", lambda: None)
    result = practice(tmp_path, "--display", "--review-score")
    assert result.exit_code == 1
    assert str(result.exception) == "window is gone"
    assert saved(tmp_path) == session


@pytest.mark.parametrize("number", SIGNALS)
def test_a_signal_before_the_first_picture_saves_nothing(tmp_path, monkeypatch, practice, number):
    (tmp_path / "live_session.json").write_text("earlier")
    before(monkeypatch, live, "RealtimeAnalyzer", lambda: os.kill(os.getpid(), number))
    result = practice(tmp_path)
    assert result.exit_code == 1
    assert result.output == "Stopped before the first picture. No practice session saved.\n"
    assert [(p.name, p.read_text()) for p in tmp_path.glob("*.json")] == [("live_session.json", "earlier")]


def test_an_error_before_the_first_counted_picture_saves_nothing(tmp_path, monkeypatch, practice):
    (tmp_path / "live_session.json").write_text("earlier")

    def fail():
        raise RuntimeError("no such device")

    at_picture(monkeypatch, 0, fail)
    result = practice(tmp_path)
    assert str(result.exception) == "no such device"
    assert [(p.name, p.read_text()) for p in tmp_path.glob("*.json")] == [("live_session.json", "earlier")]


@pytest.mark.parametrize("number", SIGNALS)
def test_a_signal_during_camera_setup_cancels_it(monkeypatch, number):
    def read():
        os.kill(os.getpid(), number)
        return True, np.zeros((48, 64, 3), dtype=np.uint8)

    camera = SimpleNamespace(isOpened=lambda: True, get=lambda _: 30, read=read, release=lambda: None)
    monkeypatch.setattr(live.cv2, "VideoCapture", lambda _: camera)
    monkeypatch.setattr(live.cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: -1)
    monkeypatch.setattr(live.cv2, "destroyAllWindows", lambda: None)
    stop = live.SessionStop()
    with stop.on_signals(), pytest.raises(live.SetupCancelled, match="Setup cancelled"):
        live.run_live(0, FakeDetector([]), check_framing=True, stop=stop)


@pytest.mark.parametrize("while_the_camera_closes", [True, False])
def test_a_signal_closes_the_score_window(tmp_path, monkeypatch, practice, stopped_after, while_the_camera_closes):
    session, _ = stopped_after(IN_STREAK)
    monkeypatch.setattr(live, "_REPEAT_S", 0)
    titles = []

    def press():
        os.kill(os.getpid(), signal.SIGTERM)

    def wait(_delay):
        if titles[-1] == "juggletrack score":
            assert titles.count("juggletrack score") == 1 and not while_the_camera_closes
            press()
        return -1

    monkeypatch.setattr(live.cv2, "imshow", lambda title, _image: titles.append(title))
    monkeypatch.setattr(live.cv2, "waitKeyEx", wait)
    monkeypatch.setattr(live.cv2, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(live.cv2, "destroyWindow", lambda _: press())
    monkeypatch.setattr(live.cv2, "destroyAllWindows", press if while_the_camera_closes else lambda: None)
    before(monkeypatch, cli, "_set_aside", press)
    options = ["--display", "--review-score", "--max-frames", str(IN_STREAK)]
    assert practice(tmp_path, *options).exit_code == 0
    assert titles[-1] == "juggletrack score"
    assert saved(tmp_path) == session
