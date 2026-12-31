"""A practice with the webcam keeps the Mac's screen on."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline import live


@pytest.fixture()
def helper(monkeypatch):
    """Records the helper program instead of starting it, with a made-up camera and window."""
    log = []

    class Popen:
        def __init__(self, command):
            log.append(command)

        def kill(self):
            log.append("kill")

        def wait(self):
            log.append("wait")

    picture = np.zeros((48, 64, 3), dtype=np.uint8)
    camera = SimpleNamespace(isOpened=lambda: True, get=lambda _: 0, release=lambda: None,
                             read=lambda: (True, picture.copy()))
    monkeypatch.setattr(live.cv2, "VideoCapture", lambda _: camera)
    monkeypatch.setattr(live.cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: -1)
    monkeypatch.setattr(live.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(live, "subprocess", SimpleNamespace(Popen=Popen))
    monkeypatch.setattr(sys, "platform", "darwin")
    return log


KEEP_ON = ["/usr/bin/caffeinate", "-d", "-w", str(os.getpid())]


def test_the_helper_runs_as_long_as_the_loop(helper):
    during = []
    live.run_live(0, FakeDetector([]), max_frames=2, on_state=lambda *_: during.append(list(helper)))
    assert during == [[KEEP_ON], [KEEP_ON]]
    assert helper == [KEEP_ON, "kill", "wait"]


def test_the_helper_starts_before_the_camera_setup(helper, monkeypatch):
    started = []
    monkeypatch.setattr(live.cv2, "waitKeyEx", lambda _: ord(" "))
    detector = SimpleNamespace(detect=lambda *_: started.append(list(helper)) or [])
    live.run_live(0, detector, check_framing=True, max_frames=1)
    assert started == [[KEEP_ON], [KEEP_ON]]


def test_the_helper_ends_after_an_error(helper):
    def fail(*_):
        raise RuntimeError("detector broke")

    with pytest.raises(RuntimeError, match="detector broke"):
        live.run_live(0, SimpleNamespace(detect=fail))
    assert helper == [KEEP_ON, "kill", "wait"]


def test_the_helper_ends_when_the_window_fails(helper, monkeypatch):
    def fail(*_):
        raise live.cv2.error("no window")

    monkeypatch.setattr(live.cv2, "imshow", fail)
    during = []
    live.run_live(0, FakeDetector([]), max_frames=2, on_state=lambda *_: during.append(list(helper)))
    assert during == [[KEEP_ON], [KEEP_ON, "kill"]]
    assert helper[-1] == "wait"


@pytest.mark.parametrize(("source", "display", "platform"), [
    ("practice.mp4", True, "darwin"), (0, False, "darwin"), (0, True, "linux")])
def test_no_helper_for_files_without_a_window_or_on_other_systems(helper, monkeypatch, source, display, platform):
    monkeypatch.setattr(sys, "platform", platform)
    live.run_live(source, FakeDetector([]), display=display, max_frames=2)
    assert helper == []


def test_practice_goes_on_without_the_helper(helper, monkeypatch, capsys):
    def missing(_command):
        raise FileNotFoundError("caffeinate")

    monkeypatch.setattr(live.subprocess, "Popen", missing)
    pictures = []
    live.run_live(0, FakeDetector([]), max_frames=2, on_state=lambda *_: pictures.append(True))
    assert len(pictures) == 2
    assert capsys.readouterr() == ("", "")
