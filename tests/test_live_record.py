"""`live --record` saves the pictures while it counts, and never disturbs the count."""
import csv
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack import cli
from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline import live
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.video.recording import HEADER, LiveRecording
from tests.helpers import write_test_video
from tests.test_live_stop import at_picture, saved, streaks
from tests.test_realtime import _two_run_stream

pytestmark = pytest.mark.usefixtures("unhandled_signals_fail_the_test")
PICTURES = 100
HINT = "the video is not being saved"


def wait_until(done):
    end = time.monotonic() + 30
    while not done():
        assert time.monotonic() < end, "nothing happened for 30 seconds"
        time.sleep(.01)


def picture(number, size=(80, 64)):
    """Its brightness tells the pictures apart. The square is red."""
    width, height = size
    image = np.full((height, width, 3), 2 * number % 256, np.uint8)
    image[20:40, 20:40] = (0, 0, 255)
    return image


def played(video):
    """The pictures of a video and their times in seconds."""
    capture, pictures, times = cv2.VideoCapture(str(video)), [], []
    while (got := capture.read())[0]:
        pictures.append(got[1])
        times.append(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000)
    return pictures, times


def clock(folder):
    with (folder / "frames.csv").open() as rows:
        return [(int(r["frame_index"]), float(r["time_seconds"])) for r in csv.DictReader(rows)]


@pytest.mark.parametrize("size", [(80, 64), (81, 65)])
def test_the_video_has_the_pictures_and_the_clock_of_the_counter(tmp_path, size):
    times = [0, .033, .066, .2, .2334]
    with LiveRecording(tmp_path / "new") as recording:
        reused = np.empty_like(picture(0, size))
        for i, t in enumerate(times):
            reused[:] = picture(10 * i, size)
            recording.add(reused, i, t)
            reused[:] = 255
    assert (recording.error, recording.lost) == (None, 0)
    pictures, shown = played(recording.video)
    assert shown == pytest.approx(times, abs=1e-4)
    assert clock(tmp_path / "new") == list(enumerate(times))
    for i, image in enumerate(pictures):
        assert np.abs(image.astype(int) - picture(10 * i, size)).mean() < 4


def test_a_stuck_encoder_costs_pictures_but_no_time(tmp_path):
    with LiveRecording(tmp_path) as recording:
        recording.add(picture(0, (1280, 720)), 0, 0)
        recording._encoder.send_signal(signal.SIGSTOP)
        slowest = 0.
        for i in range(1, PICTURES):
            started = time.perf_counter()
            recording.add(picture(i, (1280, 720)), i, i / 30)
            slowest = max(slowest, time.perf_counter() - started)
        recording._encoder.send_signal(signal.SIGCONT)
    assert slowest < .5
    assert recording.error is None
    assert recording.lost >= PICTURES - 35
    kept = clock(tmp_path)
    assert len(kept) == len(played(recording.video)[0]) == PICTURES - recording.lost
    assert all(t == pytest.approx(i / 30, abs=1e-5) for i, t in kept)


@pytest.mark.parametrize("wait", [False, True], ids=["webcam", "file"])
def test_an_encoder_that_stops_answering_is_given_up(tmp_path, monkeypatch, wait):
    recording = LiveRecording(tmp_path)
    for i in range(PICTURES):
        recording.add(picture(i, (1280, 720)), i, i / 30, wait=True)
    wait_until(lambda: not recording.lost)
    recording._encoder.send_signal(signal.SIGSTOP)
    monkeypatch.setattr("juggletrack.video.recording._FINISH_S", .2)
    for i in range(PICTURES, PICTURES + 500):
        recording.add(picture(i, (1280, 720)), i, i / 30, wait=wait)
        if recording.error:
            break
        time.sleep(.01)
    # Known while the counter still runs, so that the window can say it.
    assert recording.error == "the program that writes it does not answer"
    recording.close()
    assert recording.error == "the program that writes it does not answer"
    assert recording._encoder.wait(5) == -signal.SIGKILL
    # The end is missing, and what was written before still plays.
    assert recording.saved
    pictures = len(played(recording.video)[0])
    assert PICTURES - 60 <= pictures <= len(clock(tmp_path)) <= i


def test_without_a_picture_the_folder_stays_as_it_is(tmp_path):
    with LiveRecording(tmp_path / "new", before_first=lambda: pytest.fail("no picture came")) as recording:
        pass
    assert (recording.error, recording.lost) == (None, 0)
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("name", ["raw.mp4", "frames.csv"])
def test_a_file_that_is_already_there_is_never_replaced(tmp_path, name):
    (tmp_path / name).write_text("precious")
    with LiveRecording(tmp_path) as recording:
        recording.add(picture(0), 0, 0)
    assert (recording.error, recording.saved) == (f"{tmp_path / name} is already there", False)
    assert [(p.name, p.read_text()) for p in tmp_path.iterdir()] == [(name, "precious")]


def test_the_video_plays_after_kill_9(tmp_path):
    script = textwrap.dedent("""
        import os, signal, sys
        from pathlib import Path
        import numpy as np
        from juggletrack.video.recording import LiveRecording
        recording = LiveRecording(Path(sys.argv[1]))
        for i in range(100):
            recording.add(np.full((64, 80, 3), i, np.uint8), i, i / 30, wait=True)
        while recording.lost:
            pass
        print(recording._encoder.pid, flush=True)
        # A terminal sends its signals to the whole group.
        os.killpg(0, signal.SIGKILL)
    """)
    killed = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True,
                            start_new_session=True, timeout=60)
    assert killed.returncode == -signal.SIGKILL, killed.stderr
    until = time.monotonic() + 20
    while time.monotonic() < until and subprocess.run(["ps", "-p", killed.stdout.strip()],
                                                      stdout=subprocess.DEVNULL).returncode == 0:
        time.sleep(.05)
    assert len(played(tmp_path / "raw.mp4")[0]) == len(clock(tmp_path)) == PICTURES


def test_a_request_to_stop_leaves_the_video_to_the_counter(tmp_path):
    with LiveRecording(tmp_path) as recording:
        for i in range(PICTURES):
            recording.add(picture(i), i, i / 30, wait=True)
            if i == 50:
                wait_until(lambda: not recording.lost and recording.video.exists())
                recording._encoder.terminate()
    assert (recording.error, recording.lost) == (None, 0)
    assert len(played(recording.video)[0]) == PICTURES


def test_a_new_picture_size_ends_the_video_whole(tmp_path):
    with LiveRecording(tmp_path) as recording:
        for i in range(PICTURES):
            recording.add(picture(i, (80, 64) if i < 40 else (96, 64)), i, i / 30, wait=True)
    assert recording.error == "the size of the pictures changed"
    assert len(played(recording.video)[0]) == len(clock(tmp_path)) == 40


@pytest.mark.parametrize("module,absent", [
    ("juggletrack.pipeline.live, juggletrack.cli, juggletrack.video.recording", "av"),
    ("juggletrack.video.encode_recording", "cv2")])
def test_no_process_loads_both_video_libraries(module, absent):
    subprocess.run([sys.executable, "-c", f"import sys, {module}; assert {absent!r} not in sys.modules"], check=True)


def test_the_encoder_imports_nothing_from_the_current_folder(tmp_path, monkeypatch):
    (tmp_path / "av.py").write_text("raise SystemExit('wrong file')")
    # An empty entry in PYTHONPATH is the current folder, for the counter as well.
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.chdir(tmp_path)
    with LiveRecording(tmp_path / "out") as recording:
        recording.add(picture(0), 0, 0)
    assert (recording.error, len(clock(tmp_path / "out"))) == (None, 1)


def test_the_recording_stops_before_the_disk_is_full(tmp_path):
    script = textwrap.dedent("""
        import shutil
        from types import SimpleNamespace
        from juggletrack.video import encode_recording
        free = iter([10**10, 10**6])
        shutil.disk_usage = lambda _: SimpleNamespace(free=next(free))
        encode_recording.main()
    """)
    sent = b"".join(HEADER.pack(80, 64, i, 3000 * i, i / 30) + picture(i).tobytes() for i in range(PICTURES))
    ended = subprocess.run([sys.executable, "-c", script, str(tmp_path)], input=sent, capture_output=True)
    assert (ended.returncode, ended.stderr.decode().strip()) == (1, "the disk is almost full")
    assert len(played(tmp_path / "raw.mp4")[0]) == len(clock(tmp_path)) == 60


def test_a_refused_priority_does_not_cost_the_recording(tmp_path):
    # macOS refuses it when `live` already runs at the lowest priority.
    script = textwrap.dedent("""
        import os
        def refuse(_):
            raise PermissionError(1, "Operation not permitted")
        os.nice = refuse
        from juggletrack.video import encode_recording
        encode_recording.main()
    """)
    sent = b"".join(HEADER.pack(80, 64, i, 3000 * i, i / 30) + picture(i).tobytes() for i in range(PICTURES))
    ended = subprocess.run([sys.executable, "-c", script, str(tmp_path)], input=sent, capture_output=True)
    assert (ended.returncode, ended.stderr) == (0, b"")
    assert len(played(tmp_path / "raw.mp4")[0]) == len(clock(tmp_path)) == PICTURES


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    folder = tmp_path_factory.mktemp("source")
    detections = _two_run_stream(gap_s=3.0)
    video, boxes = folder / "practice.mp4", folder / "boxes.jsonl"
    write_test_video(video, n_frames=max(d.frame_idx for d in detections) + 1, size=(64, 48))
    save_detections_jsonl(detections, boxes)
    return video, boxes


@pytest.fixture
def practice(source, monkeypatch):
    monkeypatch.setattr(live, "_keep_screen_on", lambda: None)
    video, boxes = source

    def run(out, *options, video=video):
        return CliRunner().invoke(cli.app, ["live", str(video), "--detections", str(boxes), "--no-display",
                                            *(["--out", str(out)] if out else []), *options])
    return run


def test_recording_leaves_the_session_as_it_is(tmp_path, practice, source, monkeypatch):
    shown = []
    monkeypatch.setattr(live, "draw_live_text", lambda frame, large, lines: shown.extend(lines))
    plain = practice(tmp_path / "plain")
    assert not any("REC" in line for line in shown)
    recorded = practice(tmp_path / "recorded", "--record")
    assert recorded.exit_code == 0, recorded.output
    assert any(line.startswith("REC  run 1  catches") for line in shown)
    assert saved(tmp_path / "recorded") == saved(tmp_path / "plain")
    assert streaks(recorded) == streaks(plain) != []
    video = tmp_path / "recorded" / "raw.mp4"
    assert f"video in {video}" in recorded.output.splitlines()
    assert not {"raw.mp4", "frames.csv"} & {p.name for p in (tmp_path / "plain").iterdir()}
    pictures, times = played(video)
    originals, expected = played(source[0])
    assert times == pytest.approx(expected, abs=1e-4)
    # Without the counter, the boxes and the lines that live draws.
    assert max(np.abs(a.astype(int) - b).mean() for a, b in zip(pictures, originals, strict=True)) < 4


def test_only_a_file_waits_for_the_recording(monkeypatch, source):
    waits = []
    recording = SimpleNamespace(error=None, add=lambda *_, wait: waits.append(wait))
    monkeypatch.setattr(live, "_keep_screen_on", lambda: None)
    capture = cv2.VideoCapture
    monkeypatch.setattr(live.cv2, "VideoCapture", lambda _: capture(str(source[0])))
    for camera_or_file in (0, "practice.mp4"):
        live.run_live(camera_or_file, FakeDetector([]), display=False, max_frames=3, recording=recording)
    assert waits == [False] * 3 + [True] * 3


def test_the_end_says_how_many_pictures_are_missing(tmp_path, practice, monkeypatch):
    add = LiveRecording.add

    def busy(self, frame, idx, t, *, wait):
        if idx % 10 == 5:
            self.added += 1
        else:
            add(self, frame, idx, t, wait=wait)

    monkeypatch.setattr(LiveRecording, "add", busy)
    result = practice(tmp_path, "--record", "--max-frames", "60")
    assert "the video lacks 6 of 60 pictures, because the computer was too busy" in result.output.splitlines()
    assert [i for i, _ in clock(tmp_path)] == [i for i in range(60) if i % 10 != 5]
    assert len(played(tmp_path / "raw.mp4")[0]) == 54


def test_an_encoder_that_fails_after_the_last_picture_is_reported(tmp_path, practice, monkeypatch):
    add = LiveRecording.add

    def last(self, frame, idx, t, *, wait):
        add(self, frame, idx, t, wait=wait)
        if idx == 59:
            wait_until(lambda: not self.lost and self.video.exists())
            self._encoder.kill()

    monkeypatch.setattr(LiveRecording, "add", last)
    result = practice(tmp_path, "--record", "--max-frames", "60")
    assert result.exit_code == 0, result.output
    assert "the video ends early: the program that writes it has ended (-9)" in result.output.splitlines()
    assert saved(tmp_path)["throws_total"] > 0


def ctrl_c():
    os.kill(os.getpid(), signal.SIGINT)


def detector_fails():
    raise RuntimeError("the detector failed")


@pytest.mark.parametrize("end,code", [(ctrl_c, 0), (detector_fails, 1)])
def test_a_session_that_ends_early_keeps_its_video(tmp_path, practice, monkeypatch, end, code):
    at_picture(monkeypatch, 80, end)
    result = practice(tmp_path, "--record")
    assert result.exit_code == code
    assert len(played(tmp_path / "raw.mp4")[0]) == len(clock(tmp_path)) == 81
    assert saved(tmp_path)["throws_total"] > 0


def test_the_count_goes_on_when_the_recording_fails(tmp_path, practice, monkeypatch):
    shown, recordings, hints = [], [], set()
    monkeypatch.setattr(live, "draw_live_text", lambda frame, large, lines: shown.extend(lines))
    monkeypatch.setattr(live, "dim_live_text", lambda frame, large, lines: hints.add(large and large.hint))
    monkeypatch.setattr(LiveRecording, "__enter__", lambda self: recordings.append(self) or self)

    def kill_the_encoder():
        recordings[0]._encoder.kill()
        recordings[0]._encoder.wait()

    plain = practice(tmp_path / "plain")
    at_picture(monkeypatch, 60, kill_the_encoder)
    result = practice(tmp_path / "recorded", "--record")
    assert result.exit_code == 0, result.output
    assert saved(tmp_path / "recorded") == saved(tmp_path / "plain")
    assert streaks(result) == streaks(plain)
    assert result.output.count(HINT) == 1
    assert "the video ends early: the program that writes it has ended (-9)" in result.output
    assert "Not recording, still counting" in shown
    assert "not recording" in hints


def contents(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def numbered(session, n):
    return {name.replace(".", f"-{n}."): content for name, content in session.items()}


def newest(folder):
    return {name: content for name, content in contents(folder).items() if "-" not in name}


def test_every_recording_keeps_the_number_of_its_session(tmp_path, practice):
    assert practice(tmp_path, "--record", "--max-frames", "60").exit_code == 0
    first = contents(tmp_path)
    assert set(first) == {"live_session.json", "raw.mp4", "frames.csv"}
    second = practice(tmp_path, "--record", "--max-frames", "90")
    assert "earlier session kept as " + ", ".join(
        str(tmp_path / name) for name in ("live_session-1.json", "raw-1.mp4", "frames-1.csv")) in second.output
    second = newest(tmp_path)
    # A session without --record takes the names as well.
    assert practice(tmp_path, "--max-frames", "120").exit_code == 0
    third = {"live_session.json": (tmp_path / "live_session.json").read_bytes()}
    assert contents(tmp_path) == {**numbered(first, 1), **numbered(second, 2), **third}
    # No video belongs to number 3.
    assert practice(tmp_path, "--record", "--max-frames", "60").exit_code == 0
    assert contents(tmp_path) == {**numbered(first, 1), **numbered(second, 2), **numbered(third, 3), **first,
                                  "live_session.json": (tmp_path / "live_session.json").read_bytes()}


def test_a_session_without_room_for_a_video_leaves_the_earlier_one_together(tmp_path, practice, monkeypatch):
    assert practice(tmp_path, "--record", "--max-frames", "60").exit_code == 0
    first = newest(tmp_path)
    assert set(first) == {"live_session.json", "raw.mp4", "frames.csv"}
    with monkeypatch.context() as full:
        full.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=10**9 - 1))
        result = practice(tmp_path, "--record", "--max-frames", "90")
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines.count("hint: the video is not being saved: the disk is almost full. The count goes on") == 1
    assert lines.count("no video was saved: the disk is almost full") == 1
    assert not any(line.startswith("video in") for line in lines)
    second = newest(tmp_path)
    assert set(second) == {"live_session.json"}
    assert practice(tmp_path, "--record", "--max-frames", "120").exit_code == 0
    third = newest(tmp_path)
    assert set(third) == set(first)
    assert contents(tmp_path) == {**numbered(first, 1), **numbered(second, 2), **third}


def test_a_camera_without_a_picture_leaves_the_earlier_recording_together(tmp_path, practice, monkeypatch):
    assert practice(tmp_path, "--record", "--max-frames", "60").exit_code == 0
    first = newest(tmp_path)
    assert set(first) == {"live_session.json", "raw.mp4", "frames.csv"}
    monkeypatch.setattr("juggletrack.detect.yolo.YOLODetector", lambda **_: FakeDetector([]))
    monkeypatch.setattr(live.cv2, "VideoCapture", lambda _: SimpleNamespace(
        isOpened=lambda: True, read=lambda: (False, None), get=lambda _: 0., release=lambda: None))
    result = CliRunner().invoke(cli.app, ["live", "0", "--model", "x.pt", "--no-display",
                                          "--out", str(tmp_path), "--record"])
    assert result.exit_code == 0, result.output
    second = newest(tmp_path)
    assert set(second) == {"live_session.json"}
    assert contents(tmp_path) == {**numbered(first, 1), **second}


def test_a_killed_session_keeps_its_video_too(tmp_path, practice):
    # Neither of the two recordings has a live_session.json.
    names = "raw-1.mp4", "frames-1.csv", "raw.mp4", "frames.csv"
    for name in names:
        (tmp_path / name).write_text(name)
    assert practice(tmp_path, "--record", "--max-frames", "3").exit_code == 0
    kept = {p.name: p.read_text() for p in tmp_path.iterdir() if "-" in p.name}
    assert kept == {"raw-1.mp4": "raw-1.mp4", "frames-1.csv": "frames-1.csv",
                    "raw-2.mp4": "raw.mp4", "frames-2.csv": "frames.csv"}


@pytest.mark.parametrize("name", ["raw.mp4", "frames.csv"])
@pytest.mark.parametrize("options", [[], ["--record"]])
def test_a_recording_that_cannot_be_renamed_costs_no_session(tmp_path, practice, monkeypatch, options, name):
    for earlier in ("live_session.json", "raw.mp4", "frames.csv"):
        (tmp_path / earlier).write_text(earlier)
    rename = Path.rename

    def locked(self, target):
        if self.name == name:
            raise PermissionError(1, "Operation not permitted")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", locked)
    result = practice(tmp_path, *options, "--max-frames", "60")
    assert result.exit_code == 0, result.output
    assert saved(tmp_path)["throws_total"] > 0
    assert (tmp_path / "live_session-1.json").read_text() == "live_session.json"
    assert [(tmp_path / kept).read_text() for kept in ("raw.mp4", "frames.csv")] == ["raw.mp4", "frames.csv"]
    assert not list(tmp_path.glob("raw-*")) and not list(tmp_path.glob("frames-*"))
    assert "video in" not in result.output
    assert ("no video was saved" in result.output) == bool(options)


@pytest.mark.parametrize("name", ["raw.mp4", "frames.csv", "RAW.mp4",
                                  # Free now. The earlier files would get these names.
                                  "live_session-1.json", "raw-1.mp4", "frames-1.csv"])
def test_a_drop_timeline_never_takes_the_name_of_a_recording(tmp_path, practice, name):
    earlier = {"live_session.json", "raw.mp4", "frames.csv"}
    for file in earlier:
        (tmp_path / file).write_text(file)
    for out in (tmp_path, tmp_path / "new"):
        result = practice(out, "--record", "--drop-timeline", str(out / name))
        assert result.exit_code == 2, result.output
    assert {p.name: p.read_text() for p in tmp_path.iterdir()} == {file: file for file in earlier}


def test_a_replay_into_the_same_folder_leaves_its_source(tmp_path, practice):
    assert practice(tmp_path, "--record").exit_code == 0
    video, rows = (tmp_path / "raw.mp4").read_bytes(), (tmp_path / "frames.csv").read_bytes()
    assert practice(tmp_path, video=tmp_path / "raw.mp4").exit_code == 0
    assert {p.name for p in tmp_path.iterdir()} == {
        "live_session.json", "live_session-1.json", "raw.mp4", "frames.csv"}
    assert ((tmp_path / "raw.mp4").read_bytes(), (tmp_path / "frames.csv").read_bytes()) == (video, rows)
    assert practice(tmp_path, "--record", video=tmp_path / "raw.mp4").exit_code == 0
    assert ((tmp_path / "raw.mp4").read_bytes(), (tmp_path / "frames.csv").read_bytes()) == (video, rows)


def test_record_needs_a_folder(practice):
    assert practice(None, "--record").exit_code == 2


@pytest.mark.parametrize("make", [
    lambda path: path.write_text("from another program"), lambda path: path.mkdir()], ids=["file", "folder"])
def test_the_count_runs_when_the_recording_cannot_start(tmp_path, practice, make):
    expected = practice(tmp_path / "plain")
    out = tmp_path / "recorded"
    out.mkdir()
    make(out / "raw.mp4")
    result = practice(out, "--record")
    assert result.exit_code == 0, result.output
    assert saved(out) == saved(tmp_path / "plain")
    assert streaks(result) == streaks(expected)
    lines = result.output.splitlines()
    assert f"no video was saved: {out / 'raw.mp4'} is already there" in lines
    assert not any(line.startswith("video in") for line in lines)
    assert result.output.count(HINT) == 1
    assert {p.name for p in out.iterdir()} == {"raw.mp4", "live_session.json"}


def test_a_full_disk_costs_the_file_and_not_the_result(tmp_path, practice, monkeypatch):
    def disk_full(_out):
        raise OSError(28, "No space left on device")

    expected = practice(tmp_path / "plain")
    monkeypatch.setattr(cli, "_atomic_report", disk_full)
    result = practice(tmp_path / "recorded", "--record")
    assert (result.exit_code, type(result.exception)) == (1, SystemExit)
    lines = result.output.splitlines()
    assert "this session could not be saved: No space left on device" in lines
    assert f"video in {tmp_path / 'recorded' / 'raw.mp4'}" in lines
    assert not any(line.startswith("results in") for line in lines)
    assert streaks(result) == streaks(expected)
    assert expected.output.splitlines()[-1] == lines[-1] != ""


def test_one_picture_is_a_session_too(tmp_path, practice):
    for _ in range(2):
        assert practice(tmp_path, "--record", "--max-frames", "1").exit_code == 0
    assert len(clock(tmp_path)) == len(played(tmp_path / "raw.mp4")[0]) == 1
    assert {p.name for p in tmp_path.iterdir()} == {
        f"{name}{n}{kind}" for name, kind in (("live_session", ".json"), ("raw", ".mp4"), ("frames", ".csv"))
        for n in ("", "-1")}


@pytest.mark.parametrize("name,expected", [
    ("raw.mp4", "evening"), ("raw-2.mp4", "evening-2"), ("raw-cut.mp4", "raw-cut"), ("other.mp4", "other")])
def test_analyze_names_the_results_after_the_folder(tmp_path, name, expected):
    assert cli._result_name(tmp_path / "evening" / name) == expected


def test_each_video_of_a_continuation_has_its_own_result_name():
    names = [cli._result_name(Path("take-01/continuation") / name) for name in ("raw.mp4", "raw-1.mp4", "raw-2.mp4")]
    assert names == ["take-01-continuation", "take-01-continuation-1", "take-01-continuation-2"]
