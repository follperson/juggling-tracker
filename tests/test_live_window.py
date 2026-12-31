"""`live` as its owner starts it: with a camera, a window and a recording.

The tests say what a person gets, not how the loop works. They also run with a loop whose
detector works in a thread of its own while the window shows the picture before. When `q` or a
signal comes, such a loop can already hold the next picture. It may then end one picture later
than the numbers here, but it has to count, record and show that picture as well.
"""
import json
import signal
import threading
from contextlib import nullcontext
from itertools import cycle
from math import floor
from types import SimpleNamespace

import numpy as np
import pytest

from juggletrack.pipeline import live
from juggletrack.pipeline.realtime import RealtimeAnalyzer
from juggletrack.sim import simulate_cascade
from tests.test_picture_rate import _live_command


def picture(n):
    """A picture that carries its number."""
    return np.full((240, 320, 3), (n % 256, n // 256, 90), np.uint8)


def number(image):
    """The number of a picture, from its last pixel, which the text of the counter does not reach."""
    low, high, _ = image[-1, -1].tolist()
    return low + 256 * high


def plain(state):
    return json.loads(state.model_dump_json(exclude={"last_analysis_ms"}))


class Practice:
    """A made-up camera, detector, window and recording, which share one made-up clock.

    Only the main thread moves the clock. A detector in another thread notes when its boxes
    are ready, and the clock goes there once their picture is counted. So the numbers do not
    depend on how fast the threads run. A loop that waits for such boxes and looks at the time
    before it counts them needs a clock that moves where the loop waits.
    """

    def __init__(self, monkeypatch, *, pictures=200, rate=30, detect=(.01,), window=.005, during=None):
        self.pictures, self.rate, self.work, self.window = pictures, rate, cycle(detect), window
        # What happens while a picture is detected, counted or shown, such as ("shown", 89).
        self.during = during or {}
        self.boxes = [[] for _ in range(pictures)]
        for box in simulate_cascade(n_throws=12, seed=1).detections:
            if box.frame_idx < pictures:
                self.boxes[box.frame_idx].append(box)
        self.now, self.came, self.ready, self.free = 0., [], {}, 0.
        self.detected, self.states, self.recorded, self.shown = [], [], [], []
        self.marked, self.window_threads, self.is_open, self.opened = set(), set(), False, 0

        run_live = live.run_live

        def watched(*args, config, **options):
            self.config = config
            return run_live(*args, config=config, on_state=self._count, **options)

        camera = SimpleNamespace(isOpened=lambda: True, read=self._read, get=lambda _: rate, release=lambda: None)
        recording = SimpleNamespace(error=None, saved=False, lost=0, close=lambda: None, add=self._record)
        monkeypatch.setattr("juggletrack.video.recording.LiveRecording", lambda *_, **__: nullcontext(recording))
        monkeypatch.setattr(live.cv2, "VideoCapture", lambda _: camera)
        for name, made_up in {
            "run_live": watched, "_keep_screen_on": lambda: None, "draw_detections": self._mark,
            "time": SimpleNamespace(monotonic=lambda: self.now), "perf_counter": lambda: self.now,
        }.items():
            monkeypatch.setattr(live, name, made_up)
        for name, made_up in {
            "imshow": self._show, "waitKeyEx": self._wait, "destroyAllWindows": lambda: None,
            "getWindowProperty": lambda *_: float(self.is_open),
        }.items():
            monkeypatch.setattr(live.cv2, name, self._on_screen(made_up))

    @property
    def steps(self):
        """The pictures that went through each step, in order."""
        return dict(read=[*range(len(self.came))], detected=self.detected, counted=[n for n, _ in self.states],
                    recorded=[n for n, *_ in self.recorded], shown=[n for n, _ in self.shown])

    def counted_alone(self):
        """The states and the end of a counter that gets each recorded picture's own boxes."""
        analyzer = RealtimeAnalyzer(self.config)
        states = [plain(analyzer.feed(self.boxes[n], t)) for n, _, t, _ in self.recorded]
        return states, plain(analyzer.finalize())

    def _happens(self, step, n):
        return self.during.get((step, n), lambda _: None)(self)

    def _read(self):
        n = len(self.came)
        if n == self.pictures:
            return False, None
        # Like OpenCV on a Mac, it hands over the next picture that the camera sends.
        self.now = (floor(self.now * self.rate + 1e-6) + 1) / self.rate
        self.came.append(self.now)
        return True, picture(n)

    def detect(self, frame, idx, t):
        n = number(frame)
        assert (idx, t) == (n, self.came[n] - self.came[0])
        self._happens("detected", n)
        if threading.current_thread() is threading.main_thread():
            self.now = self.ready[n] = self.now + next(self.work)
        else:
            self.free = self.ready[n] = max(self.free, self.came[n]) + next(self.work)
        self.detected.append(n)
        return self.boxes[n]

    def _record(self, frame, idx, t, *, wait):
        n = number(frame)
        self.recorded.append((n, idx, t, np.array_equal(frame, picture(n))))

    def _count(self, state, frame):
        n = number(frame)
        self.now = max(self.now, self.ready[n])
        self.states.append((n, plain(state)))
        self._happens("counted", n)

    def _mark(self, frame, boxes):
        self.marked |= {(number(frame), box.frame_idx) for box in boxes}

    def _on_screen(self, action):
        def call(*args):
            self.window_threads.add(threading.current_thread())
            return action(*args)
        return call

    def _show(self, _title, image):
        n = number(image)
        self.shown.append((n, np.array_equal(image, picture(n))))
        self.opened += not self.is_open
        self.is_open = True

    def _wait(self, _delay):
        self.now += self.window
        return self._happens("shown", self.shown[-1][0]) or -1


@pytest.fixture()
def practice(monkeypatch, tmp_path):
    """Runs the command on a made-up practice, whose only streak has 12 catches."""
    def run(*options, **made_up):
        with monkeypatch.context() as patch:
            session = Practice(patch, **made_up)
            session.result, session.saved = _live_command(
                patch, tmp_path, session, "0", "--display", "--record", *options)
        session.saved.pop("last_analysis_ms", None)
        return session
    return run


def sends(name):
    return lambda _: signal.raise_signal(getattr(signal, name))


@pytest.mark.usefixtures("unhandled_signals_fail_the_test")
@pytest.mark.parametrize(("made_up", "options", "pictures", "catches"), [
    pytest.param(dict(during={("shown", 89): lambda _: ord("q")}), [], 90, 4, id="q"),
    pytest.param(dict(during={("counted", 89): sends("SIGINT")}), [], 90, 4, id="Ctrl-C"),
    pytest.param(dict(during={("counted", 89): sends("SIGTERM")}), [], 90, 4, id="SIGTERM"),
    pytest.param(dict(during={("counted", 89): sends("SIGHUP")}), [], 90, 4, id="closed terminal"),
    pytest.param(dict(pictures=90), [], 90, 4, id="camera gone"),
    pytest.param({}, ["--max-frames", "90"], 90, 4, id="--max-frames"),
    pytest.param(dict(pictures=1), [], 1, 0, id="one picture"),
    pytest.param(dict(pictures=0), [], 0, 0, id="no picture"),
])
def test_no_end_loses_a_picture(practice, made_up, options, pictures, catches):
    session = practice(*options, **made_up)
    assert session.result.exit_code == 0, session.result.output
    assert session.steps == dict.fromkeys(session.steps, [*range(pictures)])
    _, end = session.counted_alone()
    assert end.items() <= session.saved.items()
    assert session.saved["catches_total"] == catches


def test_a_detector_error_costs_only_its_own_picture(practice):
    def fail(_):
        raise RuntimeError("out of memory")

    session = practice(during={("detected", 90): fail})
    assert (session.result.exit_code, str(session.result.exception)) == (1, "out of memory")
    steps = session.steps
    assert steps["counted"] == steps["shown"] == [*range(90)]
    # The video also has the picture on which it failed. A loop that records as it reads may have one more.
    assert steps["recorded"] == [*range(91)]
    assert session.saved["catches_total"] == 4


def test_a_closed_window_opens_again_and_the_count_goes_on(practice):
    session = practice(during={("shown", 89): lambda session: setattr(session, "is_open", False)})
    assert session.opened == 2
    assert session.steps == dict.fromkeys(session.steps, [*range(200)])
    assert session.saved["catches_total"] == 12


def test_a_key_corrects_the_score(practice):
    session = practice(rate=15, during={("shown", 150): lambda _: ord("-")})
    assert session.saved["practice"] == {"catches_total": 11, "manually_removed": 1}


def test_the_window_changes_neither_the_count_nor_the_recording(practice):
    shown, hidden = practice(), practice("--no-display")
    assert (len(shown.shown), len(hidden.shown)) == (200, 0)
    assert shown.states == hidden.states
    assert shown.saved == hidden.saved
    assert shown.saved["catches_total"] == 12
    # The last value says that nothing is drawn on the picture, as it is on each that is shown.
    assert shown.recorded == hidden.recorded == [(n, n, pytest.approx(n / 30), True) for n in range(200)]
    assert not any(undrawn for _, undrawn in shown.shown)


def test_boxes_are_counted_and_drawn_with_their_own_picture(practice):
    session = practice()
    states, _ = session.counted_alone()
    assert [state for _, state in session.states] == states
    # Live marks a box once its flight is known, which it checks at every third picture.
    assert len(session.marked) > 50 and all(shown == found for shown, found in session.marked)


def test_only_the_main_thread_uses_the_window(practice):
    assert practice().window_threads == {threading.main_thread()}


BUSY = ("hint: this computer is too busy and counts only {} pictures a second, which can cost catches and drops: "
        "close other programs")
CAMERA = "hint: the camera sends only {} pictures a second, which can cost catches and drops: add light"
UNCLEAR = ("hint: the counter gets only {} pictures a second, which can cost catches and drops: "
           "close other programs first, then add light")


@pytest.mark.parametrize(("rate", "detect", "window", "hint"), [
    pytest.param(30, (.01,), .005, None, id="fast enough"),
    pytest.param(30, (.066,), .0005, BUSY.format(15), id="computer"),
    pytest.param(30, (.01,), .04, BUSY.format(15), id="slow window"),
    pytest.param(15, (.02,), .005, CAMERA.format(15), id="camera"),
    # The work of the picture before or after would not name the computer.
    pytest.param(30, (.033, .033, .133), .0003, BUSY.format(15), id="every third picture is slow"),
    # A loop that shows a picture beside the detector may blame the camera for these two.
    pytest.param(15, (.0265,), .005, UNCLEAR.format(15), id="unclear"),
    pytest.param(15, (.04,), .005, BUSY.format(15), id="slow camera and slow detector"),
])
def test_the_hint_names_what_costs_the_pictures(practice, rate, detect, window, hint):
    session = practice(rate=rate, detect=detect, window=window)
    assert session.result.exit_code == 0, session.result.output
    assert [line for line in session.result.output.splitlines() if line.startswith("hint")] == [hint] * bool(hint)


def test_the_slow_first_detection_is_not_in_the_mean_rate(practice):
    session = practice(detect=(1.5, *[.01] * 199))
    assert session.saved["pictures_per_second"] == {"mean": 30., "slowest_10_s": 30.}
    assert "@ 30 fps" in session.result.output
