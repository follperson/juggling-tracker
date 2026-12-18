from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline import live
from juggletrack.pipeline.framing import FramingCheck
from juggletrack.sim import simulate_cascade
from juggletrack.types import Detection


@pytest.mark.parametrize("edge,cue", [("top", "Tilt up"), ("bottom", "Step back"),
                                      ("left", "Step back"), ("right", "Step back")])
@pytest.mark.parametrize("fps", [15, 30, 60])
def test_repeated_edge_exits(edge, cue, fps):
    check = FramingCheck()
    for throw in range(2):
        for i in range(4):
            d = (3.5 - i) / fps
            x, y = {"top": (.5, d), "left": (d, .5), "right": (1-d, .5),
                    "bottom": (.5, 1-d)}[edge]
            t = throw + i / fps
            assert "Inconclusive" in check.feed(t, [Detection(frame_idx=i, t=t, x=x, y=y)])
        hint = check.feed(throw + 4 / fps, [])
        assert hint.startswith(cue if throw else "Inconclusive")
    assert "Inconclusive" in check.feed(6, [])


@pytest.mark.parametrize("path", [
    [.15, .09, .04, .02, .05, .08, .12],
    [.02] * 8,
    [.12, .08, None, .02],
])
def test_turnaround_idle_or_sparse_observations(path):
    check = FramingCheck()
    for i, y in enumerate((path + [None]) * 5):
        points = [] if y is None else [Detection(frame_idx=i, t=i/30, x=.5, y=y)]
        assert "Inconclusive" in check.feed(i/30, points)


def test_warmup_never_enters_practice(monkeypatch):
    sim = simulate_cascade(n_throws=12, fps=30., seed=1)
    n = max(d.frame_idx for d in sim.detections) + 1
    raw = np.zeros((240, 320, 3), dtype=np.uint8)
    monkeypatch.setattr(live.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(live.cv2, "destroyAllWindows", lambda: None)

    def run(setup):
        keys = iter(([-1] * 30 + [ord("r"), ord(" ")] if setup else []) + [-1] * n)
        ticks = iter(([0] + [i / 30 for i in range(32)] if setup else [])
                     + [10 + i / 30 for i in range(n)])
        cap = SimpleNamespace(isOpened=lambda: True, read=lambda: (True, raw.copy()),
                              get=lambda _: 30, release=lambda: None)
        monkeypatch.setattr(live.cv2, "VideoCapture", lambda _: cap)
        monkeypatch.setattr(live.cv2, "waitKey", lambda _: next(keys))
        monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
        events, times = [], []
        state, fps = live.run_live(
            0, FakeDetector(sim.detections), check_framing=setup, max_frames=n,
            on_state=lambda s, f: times.append(s.t), catch_events=events,
        )
        assert state.catches_total > 0 and events and times[0] == 0
        return times, events, state.catches_total, fps

    assert run(True) == run(False)


@pytest.mark.parametrize("args", [["0", "--no-display"], ["clip.mp4"]])
def test_setup_requires_interactive_webcam(args):
    result = CliRunner().invoke(app, ["live", *args, "--check-framing"])
    assert result.exit_code == 2
    assert "requires a webcam and display" in result.output


def test_reset_clears_advice_and_quit_leaves_frames_untouched(monkeypatch):
    raw = np.zeros((320, 240, 3), dtype=np.uint8)
    keys = iter([-1] * 9 + [ord("r"), ord("q")])
    ticks = iter([0] + [i / 10 for i in range(11)])
    points = [Detection(frame_idx=i, t=i/10, x=.5, y=.35-.1*(i%5))
              for i in range(10) if i % 5 != 4]
    messages = []
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(live.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(live.cv2, "waitKey", lambda _: next(keys))
    put = live.cv2.putText

    def capture(frame, text, *args):
        if text.startswith(("Tilt", "Inconclusive")):
            messages.append(text)
        return put(frame, text, *args)

    monkeypatch.setattr(live.cv2, "putText", capture)
    with pytest.raises(live.SetupCancelled):
        live._camera_setup(SimpleNamespace(read=lambda: (True, raw)), FakeDetector(points))
    assert messages[-3].startswith("Tilt up")
    assert messages[-1].startswith("Inconclusive")
    assert not raw.any()


@pytest.mark.parametrize("dx,dy", [(16, 0), (0, -16), (-12, 9)])
def test_reframing_discards_both_the_hint_and_prior_exits(dx, dy):
    check = FramingCheck()
    room = np.random.default_rng(7).integers(0, 256, (200, 200, 3), dtype=np.uint8)

    def toss(frame, start):
        for i in range(4):
            t = start + i/30
            point = Detection(frame_idx=i, t=t, x=.5, y=(3.5-i)/30)
            check.preview(frame, t, [point])
        return check.preview(frame, start + 4/30, [])

    assert toss(room, 0).startswith("Inconclusive")
    assert toss(room, 1).startswith("Tilt up")
    # Moving just one side of the image should not be treated as a pan.
    moved = np.roll(room, (dy, dx), axis=(0, 1))
    person = room.copy()
    person[:, :100] = moved[:, :100]
    assert check.preview(person, 1.2, []).startswith("Tilt up")
    assert check.preview(moved, 1.3, []).startswith("Inconclusive")
    assert toss(moved, 2).startswith("Inconclusive")
    assert toss(moved, 3).startswith("Tilt up")


def test_setup_does_not_combine_exits_across_a_gradual_camera_move(monkeypatch):
    room = np.random.default_rng(4).integers(0, 256, (200, 200, 3), dtype=np.uint8)
    frames = iter((True, np.roll(room, min(20, max(0, i-5)), axis=0)) for i in range(36))
    points = [Detection(frame_idx=i, t=i/30, x=.5, y=(3.5-i%30)/30)
              for i in range(36) if i%30 < 4]
    ticks = iter([0] + [i/30 for i in range(36)])
    keys = iter([-1]*35 + [ord(" ")])
    messages = []
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(live.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(live.cv2, "waitKey", lambda _: next(keys))
    monkeypatch.setattr(live.cv2, "putText", lambda frame, text, *args: messages.append(text))
    live._camera_setup(SimpleNamespace(read=frames.__next__), FakeDetector(points))
    assert any(text.startswith("Inconclusive") for text in messages)
    assert not any(text.startswith("Tilt up") for text in messages)
