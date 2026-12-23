"""Exercise capture orchestration without opening a camera or loading a detector."""

import datetime as dt
import errno
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import termios
import time

import cv2
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "record_webcam.py"
_spec = importlib.util.spec_from_file_location("record_webcam", SCRIPT)
_record_webcam = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_record_webcam)


def _run(*args, env):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        env=env, capture_output=True, text=True, timeout=30,
    )


@pytest.fixture
def fake_capture(tmp_path):
    """Reject real input; encode a local source with one missing frame timestamp."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("local ffmpeg and ffprobe required for synthetic capture integration")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    wrapper = bin_dir / "ffmpeg"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        "import json, os, signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "mode = os.environ.get('CAPTURE_MODE', '')\n"
        "if args[args.index('-f') + 1] == 'nut':\n"
        "    assert args[args.index('-i') + 1] == 'pipe:0'\n"
        "    assert args[args.index('-c:v') + 1] == 'libx264'\n"
        "    if 'CAPTURE_ENCODER_PID' in os.environ:\n"
        "        pid_file = Path(os.environ['CAPTURE_ENCODER_PID'])\n"
        "        pending = pid_file.with_suffix('.partial')\n"
        "        pending.write_text(str(os.getpid()))\n"
        "        pending.rename(pid_file)\n"
        "    if mode not in ('interrupt-empty', 'interrupt-corrupt', 'encoder-fail', 'slow-drain'):\n"
        f"        os.execv({ffmpeg!r}, [{ffmpeg!r}, *args])\n"
        f"    subprocess.run([{ffmpeg!r}, *args], check=True)\n"
        "    if mode == 'encoder-fail': sys.exit(23)\n"
        "    if mode == 'slow-drain':\n"
        "        Path(os.environ['CAPTURE_READY']).write_text('ready')\n"
        "        deadline = time.monotonic() + 15\n"
        "        while not Path(os.environ['CAPTURE_RELEASE']).exists() and time.monotonic() < deadline:\n"
        "            time.sleep(0.01)\n"
        "        sys.exit(0)\n"
        "    output = Path(args[-1])\n"
        "    if mode == 'interrupt-empty':\n"
        "        output.write_bytes(b'')\n"
        "    else:\n"
        "        data = output.read_bytes()\n"
        "        tag = data.index(b'mdat')\n"
        "        size = int.from_bytes(data[tag - 4:tag], 'big')\n"
        "        assert 8 < size <= len(data) - tag + 4\n"
        "        with output.open('r+b') as video:\n"
        "            video.seek(tag + 4)\n"
        "            video.write(bytes(size - 8))\n"
        "    sys.exit(0)\n"
        "call = Path(os.environ['CAPTURE_CALL'])\n"
        "if os.environ.get('CAPTURE_CALL_LOG'):\n"
        "    with call.open('a') as log: log.write(json.dumps(args) + '\\n')\n"
        "else:\n"
        "    call.write_text(json.dumps(args))\n"
        "assert args[args.index('-f') + 1] == 'avfoundation'\n"
        "assert args[args.index('-framerate') + 1] == '30'\n"
        "assert args[args.index('-video_size') + 1] == '1280x720'\n"
        "assert args[args.index('-i') + 1] == '2:none'\n"
        "if not os.environ.get('CAPTURE_CALL_LOG'):\n"
        "    assert float(args[args.index('-t') + 1]) == 0.5\n"
        "assert '-n' in args\n"
        "assert args[args.index('-c:v') + 1] == 'copy'\n"
        "assert args[-3:] == ['-f', 'nut', 'pipe:1']\n"
        "if mode == 'stall' and len(call.read_text().splitlines()) == 1:\n"
        "    Path(os.environ['CAPTURE_READER_PID']).write_text(str(os.getpid()))\n"
        "    start, end = args.index('-f'), args.index('-i') + 2\n"
        "    args[start:end] = ['-f', 'rawvideo', '-pixel_format', 'yuv420p', '-video_size',\n"
        "                       '160x120', '-framerate', '30', '-i', os.environ['CAPTURE_FIFO']]\n"
        f"    os.execv({ffmpeg!r}, [{ffmpeg!r}, *args])\n"
        "if mode == 'slow-open':\n"
        "    time.sleep(3.4)\n"
        "for flag in ('-framerate', '-video_size'):\n"
        "    i = args.index(flag); del args[i:i + 2]\n"
        "args[args.index('-f') + 1] = 'lavfi'\n"
        "duration = os.environ.get('CAPTURE_SOURCE_DURATION', '0.4')\n"
        "omitted = [int(value) for value in os.environ.get('CAPTURE_OMIT_FRAMES', '2').split(',') if value]\n"
        "selection = '+'.join(rf'eq(n\\,{frame})' for frame in omitted) or '0'\n"
        "args[args.index('-i') + 1] = f'testsrc2=size=1280x720:rate=30:duration={duration},select=not({selection})'\n"
        "args[args.index('-c:v') + 1:args.index('-c:v') + 2] = ['rawvideo', '-threads:v', '1']\n"
        "if mode.startswith('interrupt') or mode == 'reconnect-second-fail' or os.environ.get('CAPTURE_FAIL') or os.environ.get('CAPTURE_FAIL_FIRST'):\n"
        f"    subprocess.run([{ffmpeg!r}, *args], check=True)\n"
        "    if os.environ.get('CAPTURE_FAIL_FIRST') and len(call.read_text().splitlines()) == 1:\n"
        "        sys.exit(1)\n"
        "    if os.environ.get('CAPTURE_FAIL'):\n"
        "        sys.exit(int(os.environ['CAPTURE_FAIL']))\n"
        "    if mode == 'reconnect-second-fail' and len(call.read_text().splitlines()) == 2:\n"
        "        sys.exit(23)\n"
        "    if mode.startswith('interrupt'):\n"
        "        signal.signal(signal.SIGINT, lambda *_: sys.exit(int(os.environ.get('CAPTURE_STOP_EXIT', 255))))\n"
        "        signal.alarm(15)\n"
        "        Path(os.environ['CAPTURE_READY']).write_text('ready')\n"
        "        signal.pause()\n"
        "    sys.exit(0)\n"
        f"os.execv({ffmpeg!r}, [{ffmpeg!r}, *args])\n"
    )
    wrapper.chmod(0o755)
    # Not a copy of os.environ: a failing test prints this dict, secrets and all.
    env = dict(PATH=str(bin_dir) + os.pathsep + os.environ.get("PATH", ""),
               CAPTURE_CALL=str(tmp_path / "capture-call.json"),
               PYTHONPATH=str(ROOT / "src"))
    return env, ffprobe


def test_fake_capture_does_not_pass_on_the_shell_environment(monkeypatch, request):
    monkeypatch.setenv("UNRELATED_SHELL_VARIABLE", "marker")
    # Keep the dict out of the assert and the locals, so a failure cannot print it.
    passed_on = "UNRELATED_SHELL_VARIABLE" in request.getfixturevalue("fake_capture")[0]
    assert not passed_on


def test_synthetic_capture_preserves_video_clock_and_packages_for_review(tmp_path, fake_capture):
    env, ffprobe = fake_capture
    out = tmp_path / "capture with spaces"
    note = 'cascade "blue balls"\nsecond line \\ end'
    result = _run("--out", out, "--seconds", "0.5", "--camera", "2", "--note", note, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((out / "capture.json").read_text())
    assert receipt["video"] == "raw.mp4"
    assert receipt["stopped_early"] is False
    assert receipt["stop_reason"] == "short_capture"
    assert receipt["partial"] is True
    assert receipt["note"] == note
    assert receipt["requested_seconds"] == 0.5
    assert receipt["camera_index"] == 2
    assert dt.datetime.fromisoformat(receipt["started_at"]).utcoffset() == dt.timedelta(0)
    video = out / "raw.mp4"
    reader = cv2.VideoCapture(str(video))
    decoded = 0
    try:
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            assert frame.shape[:2] == (720, 1280)
            decoded += 1
    finally:
        reader.release()
    assert decoded == 11
    assert receipt["frame_count"] == decoded
    assert (receipt["width"], receipt["height"]) == (1280, 720)
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_frames",
         "-show_entries", "frame=best_effort_timestamp_time:stream=duration",
         "-of", "json", str(video)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    measured = json.loads(probe.stdout)
    pts = [float(f["best_effort_timestamp_time"]) for f in measured["frames"]]
    assert pts == pytest.approx([i / 30 for i in range(12) if i != 2], abs=1e-6)
    assert receipt["duration_seconds"] == float(measured["streams"][0]["duration"])
    assert receipt["duration_seconds"] < receipt["requested_seconds"]

    package = tmp_path / "intake"
    intake = subprocess.run(
        [sys.executable, "-m", "juggletrack.cli", "practice-intake", str(video),
         "--out", str(package), "--creator-group", "synthetic-person",
         "--session-group", "synthetic-session", "--source-kind", "unknown",
         "--continuity", "unknown", "--allowed-use", "private-review"],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert intake.returncode == 0, intake.stdout + intake.stderr
    manifest = json.loads((package / "manifest.json").read_text())
    assert (package / "original.mp4").read_bytes() == video.read_bytes()
    assert manifest["video"]["sha256"] == hashlib.sha256(video.read_bytes()).hexdigest()
    assert manifest["video"]["decoded_frame_count"] == decoded
    assert manifest["creator_group"] == "synthetic-person"
    assert manifest["session_group"] == "synthetic-session"
    assert manifest["allowed_uses"] == ["private-review"]
    clock = manifest["video"]["native_pts_clock"]
    assert clock["available"] is True
    assert clock["span_seconds"] == pytest.approx(pts[-1] - pts[0], abs=1e-5)


def test_complete_take_records_multiple_internal_timestamp_gaps(tmp_path, fake_capture):
    env, _ = fake_capture
    env.update(CAPTURE_CALL_LOG="1", CAPTURE_SOURCE_DURATION="0.8",
               CAPTURE_OMIT_FRAMES="2,3,7,8,9")
    out = tmp_path / "timestamp-gaps"
    result = _run("--out", out, "--seconds", "0.8", "--camera", "2",
                  "--reconnect-after", "0", env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((out / "capture.json").read_text())
    gaps = receipt["timestamp_gaps"]
    assert gaps == [
        {"first_frame": 1, "last_frame": 2, "start_seconds": pytest.approx(1 / 30, abs=1e-6),
         "end_seconds": pytest.approx(4 / 30, abs=1e-6), "interval_seconds": pytest.approx(0.1, abs=1e-6)},
        {"first_frame": 4, "last_frame": 5, "start_seconds": pytest.approx(6 / 30, abs=1e-6),
         "end_seconds": pytest.approx(10 / 30, abs=1e-6), "interval_seconds": pytest.approx(4 / 30, abs=1e-6)},
    ]
    assert receipt["stop_reason"] == "duration_reached"
    assert receipt["partial"] is False
    assert "Timestamp gap" in result.stdout + result.stderr
    assert "0.133" in result.stdout + result.stderr
    assert len(Path(env["CAPTURE_CALL"]).read_text().splitlines()) == 1
    assert not (out / "continuation").exists()


def test_single_missing_frame_has_no_timestamp_gap_notice(tmp_path, fake_capture):
    env, _ = fake_capture
    env.update(CAPTURE_CALL_LOG="1", CAPTURE_SOURCE_DURATION="0.8", CAPTURE_OMIT_FRAMES="2")
    out = tmp_path / "single-small-gap"
    result = _run("--out", out, "--seconds", "0.8", "--camera", "2",
                  "--reconnect-after", "0", env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((out / "capture.json").read_text())
    assert receipt["timestamp_gaps"] == []
    assert "Timestamp gap" not in result.stdout + result.stderr


def test_timestamp_gap_probe_validation_and_presentation_order():
    stream = {"nb_frames": "4", "time_base": "1/1000"}
    # Packet order can differ from presentation order with B frames. Timestamps
    # are relative to the first displayed frame even when the stream starts later.
    probe = {"packets": [{"pts": 7200}, {"pts": 7000}, {"pts": 7400}, {"pts": 7100}]}
    gaps = _record_webcam._timestamp_gaps(probe, stream)
    assert gaps == [
        {"first_frame": 0, "last_frame": 1, "start_seconds": pytest.approx(0.0),
         "end_seconds": pytest.approx(0.1), "interval_seconds": pytest.approx(0.1)},
        {"first_frame": 1, "last_frame": 2, "start_seconds": pytest.approx(0.1),
         "end_seconds": pytest.approx(0.2), "interval_seconds": pytest.approx(0.1)},
        {"first_frame": 2, "last_frame": 3, "start_seconds": pytest.approx(0.2),
         "end_seconds": pytest.approx(0.4), "interval_seconds": pytest.approx(0.2)},
    ]
    assert _record_webcam._timestamp_gaps({}, stream) is None
    assert _record_webcam._timestamp_gaps({"packets": [{"pts": 1}]}, stream) is None
    assert _record_webcam._timestamp_gaps(
        {"packets": [{"pts": 1}, {"pts": 1}, {"pts": 3}, {"pts": 4}]}, stream
    ) is None


def test_existing_destination_and_invalid_arguments_never_open_camera(tmp_path, fake_capture):
    env, _ = fake_capture
    existing = tmp_path / "existing"
    existing.mkdir()
    sentinel = existing / "keep.txt"
    sentinel.write_text("keep original")
    rejected = [
        ["--out", existing],
        ["--out", tmp_path / "zero", "--seconds", "0"],
        ["--out", tmp_path / "negative", "--seconds", "-1"],
        ["--out", tmp_path / "nan", "--seconds", "nan"],
        ["--out", tmp_path / "inf", "--seconds", "inf"],
        ["--out", tmp_path / "bad-camera", "--camera", "-1"],
    ]
    for args in rejected:
        result = _run(*args, env=env)
        assert result.returncode != 0, result.stdout + result.stderr
        assert not Path(env["CAPTURE_CALL"]).exists()
    assert sentinel.read_text() == "keep original"
    assert list(existing.iterdir()) == [sentinel]


@pytest.mark.parametrize("returncode", [23, 255])
def test_reader_failure_by_default_has_no_success_receipt(tmp_path, fake_capture, returncode):
    env, _ = fake_capture
    env["CAPTURE_CALL_LOG"] = "1"
    env["CAPTURE_FAIL"] = str(returncode)
    out = tmp_path / "failed"
    result = _run("--out", out, "--seconds", "0.5", "--camera", "2",
                  "--reconnect-after", "0", env=env)
    assert result.returncode != 0
    assert Path(env["CAPTURE_CALL"]).exists()
    partial = out / "capture.partial.mp4"
    assert partial.is_file() and partial.stat().st_size > 0
    assert not (out / "capture.json").exists()
    assert not (out / "raw.mp4").exists()
    assert len(Path(env["CAPTURE_CALL"]).read_text().splitlines()) == 1
    assert not (out / "continuation").exists()


def _interrupt_capture(tmp_path, fake_capture, mode, *, reconnect=False, recover=False,
                       stop_signal=signal.SIGINT):
    env, _ = fake_capture
    env["CAPTURE_MODE"] = mode
    if reconnect:
        env["CAPTURE_CALL_LOG"] = "1"
    ready = tmp_path / "encoder-ready"
    env["CAPTURE_READY"] = str(ready)
    out = tmp_path / mode
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPT), "--out", str(out), "--seconds", "0.5", "--camera", "2",
         *( ["--reconnect-after", "0"] if reconnect else []),
         *( ["--recover-reader-error"] if recover else [])],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    deadline = time.monotonic() + 20
    while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.02)
    if not ready.exists():
        proc.kill()
        stdout, stderr = proc.communicate(timeout=5)
        pytest.fail(f"synthetic encoder did not become ready: {stdout}{stderr}")
    proc.send_signal(stop_signal)
    if "CAPTURE_RELEASE" in env:
        Path(env["CAPTURE_RELEASE"]).write_text("release")
    stdout, stderr = proc.communicate(timeout=20)
    return out, proc.returncode, stdout, stderr


def test_interrupted_usable_video_is_finalized_with_accurate_receipt(tmp_path, fake_capture):
    out, returncode, stdout, stderr = _interrupt_capture(tmp_path, fake_capture, "interrupt")
    assert returncode == 0, stdout + stderr
    receipt = json.loads((out / "capture.json").read_text())
    video = out / "raw.mp4"
    assert video.is_file() and video.stat().st_size > 0
    assert receipt["video"] == "raw.mp4"
    assert receipt["stopped_early"] is True
    assert receipt["stop_reason"] == "user_interrupt"
    assert receipt["partial"] is True
    assert receipt["frame_count"] > 0
    assert receipt["width"] == 1280
    assert receipt["height"] == 720
    probe = subprocess.run(
        [shutil.which("ffprobe"), "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_frames,nb_read_frames,width,height", "-of", "json", str(video)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert int(stream["nb_frames"]) == int(stream["nb_read_frames"]) == receipt["frame_count"]
    assert (int(stream["width"]), int(stream["height"])) == (receipt["width"], receipt["height"])


@pytest.mark.parametrize("mode", ["interrupt-empty", "interrupt-corrupt"])
def test_interrupted_unusable_video_is_not_finalized(tmp_path, fake_capture, mode):
    out, returncode, stdout, stderr = _interrupt_capture(tmp_path, fake_capture, mode)
    assert returncode != 0, stdout + stderr
    assert not (out / "capture.json").exists()
    assert not (out / "raw.mp4").exists()


def test_user_stop_does_not_reopen_camera(tmp_path, fake_capture):
    out, returncode, stdout, stderr = _interrupt_capture(
        tmp_path, fake_capture, "interrupt", reconnect=True)
    assert returncode == 0, stdout + stderr
    assert len(Path(fake_capture[0]["CAPTURE_CALL"]).read_text().splitlines()) == 1
    assert not (out / "continuation").exists()


def _stop_as_the_camera_fails(tmp_path, fake_capture, when, stop_signal, *, recover):
    """Stop a take whose reader exits 1, either on our stop signal or before it while encoding."""
    env, _ = fake_capture
    env.update(CAPTURE_CALL_LOG="1", CAPTURE_OMIT_FRAMES="")
    if when == "on-stop-signal":
        env["CAPTURE_STOP_EXIT"] = "1"
        mode = "interrupt"
    else:
        env.update(CAPTURE_FAIL="1", CAPTURE_RELEASE=str(tmp_path / "release"))
        mode = "slow-drain"
    previous = signal.signal(signal.SIGHUP, signal.SIG_DFL)
    try:
        return _interrupt_capture(tmp_path, fake_capture, mode, reconnect=True,
                                  recover=recover, stop_signal=stop_signal)
    finally:
        signal.signal(signal.SIGHUP, previous)


@pytest.mark.parametrize("stop_signal", [signal.SIGINT, signal.SIGHUP])
@pytest.mark.parametrize("when", ["on-stop-signal", "while-encoding"])
def test_camera_failure_around_a_user_stop_keeps_the_take_and_stays_stopped(
    tmp_path, fake_capture, when, stop_signal
):
    out, returncode, stdout, stderr = _stop_as_the_camera_fails(
        tmp_path, fake_capture, when, stop_signal, recover=True)
    assert returncode == 0, stdout + stderr
    assert "Recovered 12 frames" in stdout
    receipt = json.loads((out / "capture.json").read_text())
    assert receipt["stop_reason"] == "camera_error"
    assert receipt["camera_exit_code"] == 1
    assert receipt["stopped_early"] is True
    assert receipt["frame_count"] == 12
    assert (out / "raw.mp4").stat().st_size > 0
    assert len(Path(fake_capture[0]["CAPTURE_CALL"]).read_text().splitlines()) == 1
    assert not (out / "continuation").exists()


@pytest.mark.parametrize("when", ["on-stop-signal", "while-encoding"])
def test_camera_failure_around_a_user_stop_fails_without_recovery(tmp_path, fake_capture, when):
    out, returncode, stdout, stderr = _stop_as_the_camera_fails(
        tmp_path, fake_capture, when, signal.SIGINT, recover=False)
    assert returncode == 1, stdout + stderr
    assert "returned non-zero exit status 1" in stderr
    assert (out / "capture.partial.mp4").stat().st_size > 0
    assert not (out / "capture.json").exists()
    assert not (out / "raw.mp4").exists()
    assert len(Path(fake_capture[0]["CAPTURE_CALL"]).read_text().splitlines()) == 1


def test_camera_failure_on_the_timeout_stop_is_recovered_and_reopens(tmp_path, fake_capture):
    env, _ = fake_capture
    env.update(CAPTURE_CALL_LOG="1", CAPTURE_OMIT_FRAMES="", CAPTURE_MODE="interrupt",
               CAPTURE_STOP_EXIT="1", CAPTURE_READY=str(tmp_path / "ready"))
    out = tmp_path / "timed-out"
    result = _run("--out", out, "--seconds", "0.5", "--camera", "2",
                  "--recover-reader-error", "--reconnect-after", "0", env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((out / "capture.json").read_text())
    assert receipt["stop_reason"] == "camera_error"
    assert receipt["stopped_early"] is False
    assert receipt["partial"] is True
    assert len(Path(env["CAPTURE_CALL"]).read_text().splitlines()) == 2
    assert (out / "continuation" / "raw.mp4").stat().st_size > 0


def test_camera_failure_after_the_full_duration_does_not_reopen(tmp_path, fake_capture):
    env, _ = fake_capture
    env.update(CAPTURE_CALL_LOG="1", CAPTURE_OMIT_FRAMES="", CAPTURE_FAIL="1",
               CAPTURE_SOURCE_DURATION="0.5")
    out = tmp_path / "full-length"
    result = _run("--out", out, "--seconds", "0.5", "--camera", "2",
                  "--recover-reader-error", "--reconnect-after", "0", env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((out / "capture.json").read_text())
    assert receipt["stop_reason"] == "camera_error"
    assert receipt["stopped_early"] is False
    assert receipt["partial"] is False
    assert len(Path(env["CAPTURE_CALL"]).read_text().splitlines()) == 1


def test_slow_camera_open_still_gets_the_full_requested_take(tmp_path, fake_capture):
    env, _ = fake_capture
    env.update(CAPTURE_CALL_LOG="1", CAPTURE_MODE="slow-open", CAPTURE_SOURCE_DURATION="0.8")
    out = tmp_path / "slow-open"
    result = _run("--out", out, "--seconds", "0.8", "--camera", "2", env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((out / "capture.json").read_text())
    assert receipt["stop_reason"] == "duration_reached"
    assert receipt["partial"] is False
    assert receipt["frame_count"] == 23
    assert receipt["duration_seconds"] == pytest.approx(0.8, abs=1e-6)


@pytest.mark.parametrize("stop_signal,frames", [
    (None, 12), (signal.SIGINT, 12), (None, 0), (signal.SIGINT, 0),
    (signal.SIGTERM, 12), (signal.SIGTERM, 0),
])
def test_connected_stall_handles_timeout_and_cancellation(
    tmp_path, fake_capture, stop_signal, frames
):
    env, ffprobe = fake_capture
    fifo = tmp_path / "camera.fifo"
    pid_file = tmp_path / "reader.pid"
    encoder_pid_file = tmp_path / "encoder.pid"
    os.mkfifo(fifo)
    env.update(CAPTURE_CALL_LOG="1", CAPTURE_MODE="stall", CAPTURE_FIFO=str(fifo),
               CAPTURE_READER_PID=str(pid_file), CAPTURE_ENCODER_PID=str(encoder_pid_file))
    out = tmp_path / "stalled"
    started = time.monotonic()
    interrupted_at = None
    with subprocess.Popen(
        [sys.executable, str(SCRIPT), "--out", str(out), "--seconds", "1",
         "--camera", "2", "--reconnect-after", "0"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as proc:
        try:
            while True:
                try:
                    writer = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
                    break
                except OSError as exc:
                    if exc.errno != errno.ENXIO or proc.poll() is not None:
                        raise
                    if time.monotonic() - started > 2:
                        pytest.fail("the stalled camera reader never opened the FIFO")
                    time.sleep(0.01)
            with os.fdopen(writer, "wb") as camera:
                os.set_blocking(camera.fileno(), True)
                camera.write(bytes(160 * 120 * 3 // 2) * frames)
                camera.flush()
                if stop_signal == signal.SIGTERM and frames:
                    deadline = time.monotonic() + 2
                    while not encoder_pid_file.exists() and proc.poll() is None:
                        if time.monotonic() >= deadline:
                            pytest.fail("the stalled encoder never started")
                        time.sleep(0.01)
                    os.kill(int(encoder_pid_file.read_text()), 0)
                if stop_signal == signal.SIGTERM:
                    os.kill(int(pid_file.read_text()), 0)
                if stop_signal is not None:
                    interrupted_at = time.monotonic()
                    proc.send_signal(stop_signal)
                # Keep the writer connected and withhold both frames and EOF.
                stdout, stderr = proc.communicate(timeout=12)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
    assert time.monotonic() - started < 12
    if interrupted_at is not None:
        assert time.monotonic() - interrupted_at < 5
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)
    calls = Path(env["CAPTURE_CALL"]).read_text().splitlines()
    if stop_signal == signal.SIGTERM:
        assert proc.returncode == 128 + signal.SIGTERM, stdout + stderr
        if frames:
            with pytest.raises(ProcessLookupError):
                os.kill(int(encoder_pid_file.read_text()), 0)
        else:
            assert not encoder_pid_file.exists()
        assert len(calls) == 1
        assert not (out / "continuation").exists()
        assert not (out / "raw.mp4").exists()
        assert not (out / "capture.json").exists()
        return
    if not frames:
        assert proc.returncode != 0, stdout + stderr
        assert len(calls) == 1
        assert not (out / "raw.mp4").exists()
        assert not (out / "capture.json").exists()
        return
    assert proc.returncode == 0, stdout + stderr
    receipt = json.loads((out / "capture.json").read_text())
    user_stop = stop_signal == signal.SIGINT
    assert receipt["stop_reason"] == ("user_interrupt" if user_stop else "capture_timeout")
    assert receipt["stopped_early"] is user_stop
    assert receipt["partial"] is True
    assert receipt["duration_seconds"] == pytest.approx(0.4, abs=1e-6)
    video = out / "raw.mp4"
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "json", str(video)],
        capture_output=True, text=True, check=True, timeout=10,
    )
    assert not probe.stderr
    assert int(json.loads(probe.stdout)["streams"][0]["nb_read_frames"]) == receipt["frame_count"] == frames
    if user_stop:
        assert len(calls) == 1
        assert not (out / "continuation").exists()
    else:
        assert len(calls) == 2
        continuation = json.loads((out / "continuation" / "capture.json").read_text())
        assert continuation["continued_from"] == "../raw.mp4"
        assert continuation["requested_seconds"] == pytest.approx(0.6, abs=1e-6)


def test_reconnect_creates_a_continuation_with_remaining_duration(tmp_path, fake_capture):
    env, _ = fake_capture
    env["CAPTURE_CALL_LOG"] = "1"
    env["CAPTURE_MODE"] = "reconnect"
    env["CAPTURE_SOURCE_DURATION"] = "0.4"
    out = tmp_path / "reconnect"
    result = _run("--out", out, "--seconds", "1", "--camera", "2",
                  "--reconnect-after", "0", env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    first = json.loads((out / "capture.json").read_text())
    second_path = out / "continuation"
    second = json.loads((second_path / "capture.json").read_text())
    assert first["video"] == second["video"] == "raw.mp4"
    assert first["requested_seconds"] == 1
    assert second["requested_seconds"] == pytest.approx(0.6, abs=0.04)
    assert first["stopped_early"] is second["stopped_early"] is False
    assert "continued_from" not in first
    assert second["continued_from"] == "../raw.mp4"
    for receipt in (first, second):
        assert dt.datetime.fromisoformat(receipt["finished_at"]).utcoffset() == dt.timedelta(0)
    calls = [json.loads(line) for line in Path(env["CAPTURE_CALL"]).read_text().splitlines()]
    assert len(calls) == 2
    assert float(calls[1][calls[1].index("-t") + 1]) == pytest.approx(0.6, abs=0.04)
    assert (out / "raw.mp4").stat().st_size > 0
    assert (second_path / "raw.mp4").stat().st_size > 0


def test_near_complete_take_does_not_reopen_camera(tmp_path, fake_capture):
    env, _ = fake_capture
    env["CAPTURE_CALL_LOG"] = "1"
    env["CAPTURE_MODE"] = "reconnect"
    env["CAPTURE_SOURCE_DURATION"] = "1.0"
    out = tmp_path / "nearly-complete"
    result = _run("--out", out, "--seconds", "1.0333333333333334", "--camera", "2",
                  "--reconnect-after", "0", env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((out / "capture.json").read_text())
    assert receipt["requested_seconds"] == 1.0333333333333334
    assert receipt["requested_seconds"] - receipt["duration_seconds"] == pytest.approx(1 / 30, abs=1e-6)
    assert receipt["stop_reason"] == "duration_reached"
    assert receipt["partial"] is False
    assert len(Path(env["CAPTURE_CALL"]).read_text().splitlines()) == 1
    assert not (out / "continuation").exists()


def test_failed_continuation_keeps_first_take_and_does_not_retry(tmp_path, fake_capture):
    env, _ = fake_capture
    env["CAPTURE_CALL_LOG"] = "1"
    env["CAPTURE_MODE"] = "reconnect-second-fail"
    env["CAPTURE_SOURCE_DURATION"] = "0.4"
    out = tmp_path / "second-fails"
    result = _run("--out", out, "--seconds", "1", "--camera", "2",
                  "--reconnect-after", "0", env=env)
    assert result.returncode != 0
    first = json.loads((out / "capture.json").read_text())
    assert first["duration_seconds"] == pytest.approx(0.4, abs=0.04)
    assert (out / "raw.mp4").stat().st_size > 0
    assert (out / "continuation" / "capture.partial.mp4").stat().st_size > 0
    assert not (out / "continuation" / "capture.json").exists()
    assert len(Path(env["CAPTURE_CALL"]).read_text().splitlines()) == 2


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "-inf"])
def test_invalid_reconnect_wait_is_rejected_before_camera_open(tmp_path, fake_capture, value):
    env, _ = fake_capture
    result = _run("--out", tmp_path / "invalid-reconnect", "--reconnect-after", value, env=env)
    assert result.returncode != 0
    assert not Path(env["CAPTURE_CALL"]).exists()


def test_reader_error_recovery_saves_verified_take_then_reconnects(tmp_path, fake_capture):
    env, _ = fake_capture
    env.update(CAPTURE_CALL_LOG="1", CAPTURE_FAIL_FIRST="1", CAPTURE_OMIT_FRAMES="")
    out = tmp_path / "recovered"
    result = _run("--out", out, "--seconds", "0.7", "--camera", "2",
                  "--recover-reader-error", "--reconnect-after", "0", env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "reader exit 1" in result.stdout and "Recovered 12 frames" in result.stdout
    first = json.loads((out / "capture.json").read_text())
    assert first["stop_reason"] == "camera_error"
    assert first["camera_exit_code"] == 1
    assert first["partial"] and not first["stopped_early"]
    assert first["frame_count"] == 12
    assert (out / "raw.mp4").is_file()
    second = json.loads((out / "continuation/capture.json").read_text())
    assert second["continued_from"] == "../raw.mp4"
    assert second["requested_seconds"] == pytest.approx(.7 - first["duration_seconds"])
    assert second["stop_reason"] == "duration_reached"
    assert "camera_exit_code" not in second
    assert len(Path(env["CAPTURE_CALL"]).read_text().splitlines()) == 2


@pytest.mark.parametrize("mode", ["encoder-fail", "interrupt-empty", "interrupt-corrupt"])
def test_recovery_rejects_failed_encoder_or_unreadable_take(tmp_path, fake_capture, mode):
    env, _ = fake_capture
    env.update(CAPTURE_CALL_LOG="1", CAPTURE_FAIL="255", CAPTURE_MODE=mode)
    out = tmp_path / "failed"
    result = _run("--out", out, "--seconds", "0.5", "--camera", "2",
                  "--recover-reader-error", "--reconnect-after", "0", env=env)
    assert result.returncode != 0
    assert (out / "capture.partial.mp4").exists()
    assert not (out / "capture.json").exists()
    assert not (out / "raw.mp4").exists()
    assert len(Path(env["CAPTURE_CALL"]).read_text().splitlines()) == 1


def _start_in_terminal(env, *args):
    """Run the recorder as the foreground job of its own terminal."""
    master, slave = os.openpty()
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPT), *map(str, args)], env=env,
        stdin=slave, stdout=slave, stderr=slave, start_new_session=True,
        preexec_fn=lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0),
    )
    os.close(slave)
    return proc, master


def _wait_for(condition, proc, what):
    deadline = time.monotonic() + 10
    while not condition():
        if proc.poll() is not None or time.monotonic() >= deadline:
            pytest.fail(f"recorder never reached: {what}")
        time.sleep(0.01)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("frames", [12, 0])
def test_closing_the_terminal_stops_a_stalled_camera(tmp_path, fake_capture, frames):
    env, _ = fake_capture
    fifo = tmp_path / "camera.fifo"
    pid_file = tmp_path / "reader.pid"
    encoder_pid_file = tmp_path / "encoder.pid"
    os.mkfifo(fifo)
    env.update(CAPTURE_CALL_LOG="1", CAPTURE_MODE="stall", CAPTURE_FIFO=str(fifo),
               CAPTURE_READER_PID=str(pid_file), CAPTURE_ENCODER_PID=str(encoder_pid_file))
    out = tmp_path / "hung-up"
    # Long enough that only the hang-up can end the take within the test's limits.
    proc, terminal = _start_in_terminal(
        env, "--out", out, "--seconds", "60", "--camera", "2", "--reconnect-after", "0")
    writer = None
    pids = []
    try:
        def camera_opened():
            nonlocal writer
            try:
                writer = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
            except OSError as exc:
                if exc.errno != errno.ENXIO:
                    raise
            return writer is not None

        _wait_for(camera_opened, proc, "camera open")
        pids.append(int(pid_file.read_text()))
        if frames:
            os.set_blocking(writer, True)
            data = memoryview(bytes(160 * 120 * 3 // 2) * frames)
            while data:
                data = data[os.write(writer, data):]
            _wait_for(encoder_pid_file.exists, proc, "encoder start")
            pids.append(int(encoder_pid_file.read_text()))
            time.sleep(0.5)
        os.close(terminal)
        terminal = None
        proc.wait(timeout=10)
        if encoder_pid_file.exists():
            pids.append(int(encoder_pid_file.read_text()))
        assert not [pid for pid in pids if _alive(pid)]
    finally:
        if terminal is not None:
            os.close(terminal)
        if writer is not None:
            os.close(writer)
        for pid in [proc.pid, *pids]:
            if _alive(pid):
                os.kill(pid, signal.SIGKILL)
        proc.wait(timeout=10)
    assert len(Path(env["CAPTURE_CALL"]).read_text().splitlines()) == 1
    assert not (out / "continuation").exists()
    if not frames:
        assert not (out / "raw.mp4").exists()
        assert not (out / "capture.json").exists()
        return
    receipt = json.loads((out / "capture.json").read_text())
    assert receipt["stop_reason"] == "user_interrupt"
    assert receipt["stopped_early"] is True
    assert receipt["frame_count"] == frames
    assert (out / "raw.mp4").stat().st_size > 0


@pytest.mark.parametrize("ignored", [False, True])
def test_hangup_during_the_video_check_does_not_reopen_camera(tmp_path, fake_capture, ignored):
    env, ffprobe = fake_capture
    env["CAPTURE_CALL_LOG"] = "1"
    # A short take would normally reopen the camera. Hang up while it is being checked.
    probe = tmp_path / "bin" / "ffprobe"
    probe.write_text(
        f"#!{sys.executable}\n"
        "import os, signal, sys, time\n"
        "os.kill(os.getppid(), signal.SIGHUP)\n"
        "time.sleep(0.2)\n"
        f"os.execv({ffprobe!r}, [{ffprobe!r}, *sys.argv[1:]])\n")
    probe.chmod(0o755)
    out = tmp_path / "late-hangup"
    previous = signal.signal(signal.SIGHUP, signal.SIG_IGN if ignored else signal.SIG_DFL)
    try:
        result = _run("--out", out, "--seconds", "1", "--camera", "2",
                      "--reconnect-after", "0", env=env)
    finally:
        signal.signal(signal.SIGHUP, previous)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (out / "capture.json").exists() and (out / "raw.mp4").exists()
    assert len(Path(env["CAPTURE_CALL"]).read_text().splitlines()) == (2 if ignored else 1)


@pytest.mark.parametrize("presses", [(0.0,), (0.0, 0.2), (0.0, 1.3)])
def test_ctrl_c_repeats_during_the_video_check(tmp_path, fake_capture, presses):
    env, ffprobe = fake_capture
    env["CAPTURE_MODE"] = "interrupt"
    ready = tmp_path / "reader-ready"
    checking = tmp_path / "checking"
    env["CAPTURE_READY"] = str(ready)
    probe = tmp_path / "bin" / "ffprobe"
    probe.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, time\n"
        "from pathlib import Path\n"
        f"Path({str(checking)!r}).write_text('checking')\n"
        "time.sleep(2.5)\n"
        f"os.execv({ffprobe!r}, [{ffprobe!r}, *sys.argv[1:]])\n")
    probe.chmod(0o755)
    out = tmp_path / "pressed"
    proc, terminal = _start_in_terminal(env, "--out", out, "--seconds", "0.5", "--camera", "2")
    try:
        _wait_for(ready.exists, proc, "recording")
        os.write(terminal, b"\x03")
        pressed = time.monotonic()
        _wait_for(checking.exists, proc, "video check")
        for after in presses[1:]:
            time.sleep(max(0, pressed + after - time.monotonic()))
            os.write(terminal, b"\x03")
        returncode = proc.wait(timeout=20)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        os.close(terminal)
    abandoned = presses[-1] > 1
    assert returncode == (130 if abandoned else 0)
    assert (out / "raw.mp4").exists() is not abandoned
    assert (out / "capture.json").exists() is not abandoned


def test_double_ctrl_c_while_the_encoder_drains_saves_the_take(tmp_path, fake_capture):
    env, _ = fake_capture
    fifo = tmp_path / "camera.fifo"
    pid_file = tmp_path / "reader.pid"
    encoder_pid_file = tmp_path / "encoder.pid"
    os.mkfifo(fifo)
    env.update(CAPTURE_CALL_LOG="1", CAPTURE_MODE="stall", CAPTURE_FIFO=str(fifo),
               CAPTURE_READER_PID=str(pid_file), CAPTURE_ENCODER_PID=str(encoder_pid_file))
    out = tmp_path / "double-press"
    proc, terminal = _start_in_terminal(env, "--out", out, "--seconds", "60", "--camera", "2")
    writer = None
    try:
        def camera_opened():
            nonlocal writer
            try:
                writer = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
            except OSError as exc:
                if exc.errno != errno.ENXIO:
                    raise
            return writer is not None

        _wait_for(camera_opened, proc, "camera open")
        os.set_blocking(writer, True)
        data = memoryview(bytes(160 * 120 * 3 // 2) * 12)
        while data:
            data = data[os.write(writer, data):]
        _wait_for(encoder_pid_file.exists, proc, "encoder start")
        time.sleep(0.5)
        # The stalled reader ignores the stop, so both presses land before the drain.
        os.write(terminal, b"\x03")
        time.sleep(0.2)
        os.write(terminal, b"\x03")
        returncode = proc.wait(timeout=20)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        os.close(terminal)
        if writer is not None:
            os.close(writer)
    assert returncode == 0
    receipt = json.loads((out / "capture.json").read_text())
    assert receipt["stop_reason"] == "user_interrupt"
    assert receipt["frame_count"] == 12
    assert not _alive(int(pid_file.read_text()))
    assert not _alive(int(encoder_pid_file.read_text()))


def _child_that_exits_on_eof(delay=0):
    return subprocess.Popen(
        [sys.executable, "-c", f"import sys, time; sys.stdin.read(); time.sleep({delay})"],
        stdin=subprocess.PIPE, start_new_session=True,
    )


def test_signal_child_tolerates_an_exit_between_the_poll_and_the_signal(monkeypatch):
    killpg = os.killpg
    with _child_that_exits_on_eof() as child:
        def exit_then_signal(pgid, signum):
            child.stdin.close()
            deadline = time.monotonic() + 10
            # Watch with ps, which unlike poll() leaves the exited child unreaped.
            while not subprocess.run(
                ["ps", "-o", "stat=", "-p", str(pgid)], capture_output=True, text=True,
            ).stdout.startswith("Z"):
                assert time.monotonic() < deadline, "the child never exited"
                time.sleep(0.01)
            killpg(pgid, signum)

        monkeypatch.setattr(os, "killpg", exit_then_signal)
        _record_webcam._signal_child(child, signal.SIGTERM)
        assert child.wait(timeout=10) == 0


@pytest.mark.parametrize("exits", [True, False])
def test_signal_child_refused_permission(monkeypatch, exits):
    """macOS can refuse the signal before poll() sees an exit; a running child must still raise."""
    monkeypatch.setattr(_record_webcam, "CAMERA_STOP_GRACE", 2 if exits else 0.1)
    with _child_that_exits_on_eof(delay=0.2) as child:
        def refuse(_pgid, _signum):
            if exits:
                child.stdin.close()
            raise PermissionError(errno.EPERM, "Operation not permitted")

        monkeypatch.setattr(os, "killpg", refuse)
        if exits:
            _record_webcam._signal_child(child, signal.SIGTERM)
            assert child.returncode == 0
        else:
            with pytest.raises(PermissionError):
                _record_webcam._signal_child(child, signal.SIGTERM)
            assert child.returncode is None


def _hold_the_video_check(tmp_path, ffprobe):
    """Make the check wait until the test releases it."""
    checking, release = tmp_path / "checking", tmp_path / "release-check"
    probe = tmp_path / "bin" / "ffprobe"
    probe.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, time\n"
        "from pathlib import Path\n"
        f"Path({str(checking)!r}).write_text('checking')\n"
        "deadline = time.monotonic() + 20\n"
        f"while not Path({str(release)!r}).exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.01)\n"
        f"os.execv({ffprobe!r}, [{ffprobe!r}, *sys.argv[1:]])\n")
    probe.chmod(0o755)
    return checking, release


def _start_recorder(tmp_path, env, prelude="", *, seconds="0.5"):
    """Run main() on a take that may reopen once, after ``prelude`` has adjusted the module."""
    launcher = tmp_path / "launch.py"
    launcher.write_text(
        "import builtins, importlib.util, os, signal, sys, time\n"
        f"spec = importlib.util.spec_from_file_location('record_webcam', {str(SCRIPT)!r})\n"
        "recorder = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(recorder)\n"
        "def press(): os.kill(os.getpid(), signal.SIGINT)\n"
        # As from a terminal. A background job would hand the recorder an ignored SIGINT.
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        f"{prelude}\n"
        "recorder.main()\n")
    out, log = tmp_path / "take", tmp_path / "terminal.log"
    with log.open("w") as stream:
        proc = subprocess.Popen(
            [sys.executable, str(launcher), "--out", str(out), "--seconds", seconds,
             "--camera", "2", "--recover-reader-error", "--reconnect-after", "0"],
            env=env, stdout=stream, stderr=subprocess.STDOUT)
    return proc, out, log


def _finish(proc):
    try:
        return proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)


def _camera_opens(env):
    return len(Path(env["CAPTURE_CALL"]).read_text().splitlines())


# The ways a take ends without a key press, and the receipt each one gets.
_ENDINGS = {
    "full-length": ({"CAPTURE_SOURCE_DURATION": "0.5"}, "duration_reached", False),
    "camera-ended-early": ({}, "short_capture", True),
    "camera-failed": ({"CAPTURE_FAIL_FIRST": "1"}, "camera_error", True),
}


def _ending(env, name):
    settings, stop_reason, partial = _ENDINGS[name]
    env.update(CAPTURE_CALL_LOG="1", CAPTURE_OMIT_FRAMES="", **settings)
    return stop_reason, partial


@pytest.mark.parametrize("ending", _ENDINGS)
def test_one_ctrl_c_during_the_video_check_saves_the_take_and_ends(tmp_path, fake_capture, ending):
    env, ffprobe = fake_capture
    stop_reason, partial = _ending(env, ending)
    checking, release = _hold_the_video_check(tmp_path, ffprobe)
    proc, out, log = _start_recorder(tmp_path, env)
    try:
        _wait_for(checking.exists, proc, "video check")
        # Printed and flushed while the check is still held.
        _wait_for(lambda: "Recording ended. Checking and saving the take." in log.read_text(),
                  proc, "the notice that the check started")
        proc.send_signal(signal.SIGINT)
        _wait_for(lambda: "Press Ctrl-C again to abandon it." in log.read_text(),
                  proc, "the answer to the press")
        release.write_text("release")
    finally:
        returncode = _finish(proc)
    text = log.read_text()
    assert returncode == 0, text
    receipt = json.loads((out / "capture.json").read_text())
    assert (receipt["stop_reason"], receipt["partial"]) == (stop_reason, partial)
    assert receipt["stopped_early"] is False
    assert f"Saved {out / 'raw.mp4'}" in text
    assert text.count("Recording ended.") == 1
    assert "Reopening" not in text
    assert "abandons the save." not in text  # that hint is for a take Ctrl-C stopped
    assert _camera_opens(env) == 1
    assert not (out / "continuation").exists()


@pytest.mark.parametrize("window,abandoned", [(60, False), (0, True)])
def test_a_second_ctrl_c_abandons_the_save_only_when_separate(
    tmp_path, fake_capture, window, abandoned
):
    env, ffprobe = fake_capture
    _ending(env, "camera-ended-early")
    checking, release = _hold_the_video_check(tmp_path, ffprobe)
    proc, out, log = _start_recorder(tmp_path, env, f"recorder.REPEAT_PRESS_WINDOW = {window}")
    try:
        _wait_for(checking.exists, proc, "video check")
        proc.send_signal(signal.SIGINT)
        _wait_for(lambda: "Still saving" in log.read_text(), proc, "the answer to the press")
        proc.send_signal(signal.SIGINT)
        if not abandoned:
            release.write_text("release")
    finally:
        returncode = _finish(proc)
    assert returncode == (130 if abandoned else 0), log.read_text()
    assert (out / "capture.partial.mp4").exists() is abandoned
    assert (out / "raw.mp4").exists() is not abandoned
    assert (out / "capture.json").exists() is not abandoned
    assert log.read_text().count("Still saving") == 1


@pytest.mark.parametrize("ending", _ENDINGS)
def test_terminal_closed_during_the_video_check_keeps_the_receipt(tmp_path, fake_capture, ending):
    env, ffprobe = fake_capture
    stop_reason, partial = _ending(env, ending)
    checking, release = _hold_the_video_check(tmp_path, ffprobe)
    out = tmp_path / "closed"
    previous = signal.signal(signal.SIGHUP, signal.SIG_DFL)
    try:
        proc, terminal = _start_in_terminal(
            env, "--out", out, "--seconds", "0.5", "--camera", "2",
            "--recover-reader-error", "--reconnect-after", "0")
    finally:
        signal.signal(signal.SIGHUP, previous)
    try:
        _wait_for(checking.exists, proc, "video check")
        os.close(terminal)
        terminal = None
        release.write_text("release")
    finally:
        if terminal is not None:
            os.close(terminal)
        _finish(proc)
    receipt = json.loads((out / "capture.json").read_text())
    assert (receipt["stop_reason"], receipt["partial"]) == (stop_reason, partial)
    assert receipt["stopped_early"] is False
    assert (out / "raw.mp4").stat().st_size > 0
    assert _camera_opens(env) == 1


@pytest.mark.parametrize("stop_signal", [signal.SIGINT, signal.SIGHUP])
@pytest.mark.parametrize("failed,stop_reason", [(False, "duration_reached"), (True, "camera_error")])
def test_stop_after_the_full_length_is_not_an_early_stop(
    tmp_path, fake_capture, stop_signal, failed, stop_reason
):
    env, _ = fake_capture
    env.update(CAPTURE_CALL_LOG="1", CAPTURE_OMIT_FRAMES="", CAPTURE_SOURCE_DURATION="0.5",
               CAPTURE_RELEASE=str(tmp_path / "release"))
    if failed:
        env["CAPTURE_FAIL"] = "1"
    previous = signal.signal(signal.SIGHUP, signal.SIG_DFL)
    try:
        # The stop arrives while the encoder is still writing a take the camera finished.
        out, returncode, stdout, stderr = _interrupt_capture(
            tmp_path, fake_capture, "slow-drain", recover=True, stop_signal=stop_signal)
    finally:
        signal.signal(signal.SIGHUP, previous)
    assert returncode == 0, stdout + stderr
    receipt = json.loads((out / "capture.json").read_text())
    assert receipt["partial"] is False
    assert receipt["stopped_early"] is False
    assert receipt["stop_reason"] == stop_reason
    assert stdout.count("Recording ended.") == 1
    if stop_signal == signal.SIGINT:
        assert "A later Ctrl-C abandons the save." in stdout


# Each prelude presses Ctrl-C at one point where nothing else can reach in time.
_PRESS_AT = {
    "after the recording": (
        "run = recorder._run_capture\n"
        "def run_then_press(*args):\n"
        "    result = run(*args)\n"
        "    press()\n"
        "    return result\n"
        "recorder._run_capture = run_then_press\n"),
    "after the save": (
        "def say(*args, **kwargs):\n"
        "    builtins.print(*args, **kwargs)\n"
        "    if str(args[0]).startswith('Saved'): press()\n"
        "recorder.print = say\n"),
    "before the wait": (
        "def say(*args, **kwargs):\n"
        "    builtins.print(*args, **kwargs)\n"
        "    if str(args[0]).startswith('Reopening'): press()\n"
        "recorder.print = say\n"),
    "between the renames": (
        "rename = recorder.Path.rename\n"
        "def rename_then_press(self, target):\n"
        "    result = rename(self, target)\n"
        "    if self.name == 'capture.partial.mp4': press()\n"
        "    return result\n"
        "recorder.Path.rename = rename_then_press\n"),
}


@pytest.mark.parametrize("point", _PRESS_AT)
def test_one_ctrl_c_after_the_recording_is_covered_until_the_reopen_decision(
    tmp_path, fake_capture, point
):
    env, _ = fake_capture
    _ending(env, "camera-ended-early")
    proc, out, log = _start_recorder(tmp_path, env, _PRESS_AT[point])
    returncode = _finish(proc)
    assert returncode == 0, log.read_text()
    assert (out / "raw.mp4").exists() and (out / "capture.json").exists()
    assert _camera_opens(env) == 1
    assert not (out / "continuation").exists()
    assert ("Reopening" in log.read_text()) is (point == "before the wait")


def test_second_ctrl_c_between_the_renames_leaves_the_receipt(tmp_path, fake_capture):
    env, ffprobe = fake_capture
    _ending(env, "camera-ended-early")
    checking, release = _hold_the_video_check(tmp_path, ffprobe)
    proc, out, log = _start_recorder(
        tmp_path, env, "recorder.REPEAT_PRESS_WINDOW = 0\n" + _PRESS_AT["between the renames"])
    try:
        _wait_for(checking.exists, proc, "video check")
        proc.send_signal(signal.SIGINT)
        _wait_for(lambda: "Still saving" in log.read_text(), proc, "the answer to the press")
        release.write_text("release")
    finally:
        returncode = _finish(proc)
    assert returncode == 130, log.read_text()
    assert (out / "raw.mp4").exists() and (out / "capture.json").exists()


def test_ctrl_c_during_the_reconnect_wait_still_cancels_it(tmp_path, fake_capture):
    env, _ = fake_capture
    _ending(env, "camera-ended-early")
    # The wait is the only sleep of zero seconds.
    proc, out, log = _start_recorder(tmp_path, env, (
        "sleep = time.sleep\n"
        "time.sleep = lambda seconds: press() if seconds == 0 else sleep(seconds)\n"))
    returncode = _finish(proc)
    assert returncode == 130, log.read_text()
    assert (out / "capture.json").exists()
    assert _camera_opens(env) == 1
