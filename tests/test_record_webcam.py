"""Exercise capture orchestration without opening a camera or loading a detector."""

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import cv2
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "record_webcam.py"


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
        "import json, os, signal, subprocess, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "Path(os.environ['CAPTURE_CALL']).write_text(json.dumps(args))\n"
        "assert args[args.index('-f') + 1] == 'avfoundation'\n"
        "assert args[args.index('-framerate') + 1] == '30'\n"
        "assert args[args.index('-video_size') + 1] == '1280x720'\n"
        "assert args[args.index('-i') + 1] == '2:none'\n"
        "assert float(args[args.index('-t') + 1]) == 0.5\n"
        "assert '-n' in args\n"
        "for flag in ('-framerate', '-video_size'):\n"
        "    i = args.index(flag); del args[i:i + 2]\n"
        "args[args.index('-f') + 1] = 'lavfi'\n"
        "args[args.index('-i') + 1] = 'testsrc2=size=1280x720:rate=30:duration=0.4,select=not(eq(n\\,2))'\n"
        "mode = os.environ.get('CAPTURE_MODE')\n"
        "if mode or os.environ.get('CAPTURE_FAIL'):\n"
        f"    subprocess.run([{ffmpeg!r}, *args], check=True)\n"
        "    if os.environ.get('CAPTURE_FAIL'):\n"
        "        sys.exit(int(os.environ['CAPTURE_FAIL']))\n"
        "    output = Path(args[-1])\n"
        "    if mode == 'interrupt-empty':\n"
        "        output.write_bytes(b'')\n"
        "    if mode == 'interrupt-corrupt':\n"
        "        data = output.read_bytes()\n"
        "        tag = data.index(b'mdat')\n"
        "        size = int.from_bytes(data[tag - 4:tag], 'big')\n"
        "        assert 8 < size <= len(data) - tag + 4\n"
        "        with output.open('r+b') as video:\n"
        "            video.seek(tag + 4)\n"
        "            video.write(bytes(size - 8))\n"
        "    signal.signal(signal.SIGINT, lambda *_: sys.exit(255))\n"
        "    signal.alarm(15)\n"
        "    Path(os.environ['CAPTURE_READY']).write_text('ready')\n"
        "    signal.pause()\n"
        f"os.execv({ffmpeg!r}, [{ffmpeg!r}, *args])\n"
    )
    wrapper.chmod(0o755)
    env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ.get("PATH", ""),
               CAPTURE_CALL=str(tmp_path / "capture-call.json"),
               PYTHONPATH=str(ROOT / "src"))
    return env, ffprobe


def test_synthetic_capture_preserves_video_clock_and_packages_for_review(tmp_path, fake_capture):
    env, ffprobe = fake_capture
    out = tmp_path / "capture with spaces"
    note = 'cascade "blue balls"\nsecond line \\ end'
    result = _run("--out", out, "--seconds", "0.5", "--camera", "2", "--note", note, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((out / "capture.json").read_text())
    assert receipt["video"] == "raw.mp4"
    assert receipt["stopped_early"] is False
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
    assert len(pts) == decoded
    assert max(b - a for a, b in zip(pts, pts[1:])) > 0.06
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
def test_encoder_failure_has_no_success_receipt(tmp_path, fake_capture, returncode):
    env, _ = fake_capture
    env["CAPTURE_FAIL"] = str(returncode)
    out = tmp_path / "failed"
    result = _run("--out", out, "--seconds", "0.5", "--camera", "2", env=env)
    assert result.returncode != 0
    assert Path(env["CAPTURE_CALL"]).exists()
    partial = out / "capture.partial.mp4"
    assert partial.is_file() and partial.stat().st_size > 0
    assert not (out / "capture.json").exists()
    assert not (out / "raw.mp4").exists()


def _interrupt_capture(tmp_path, fake_capture, mode):
    env, _ = fake_capture
    env["CAPTURE_MODE"] = mode
    ready = tmp_path / "encoder-ready"
    env["CAPTURE_READY"] = str(ready)
    out = tmp_path / mode
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPT), "--out", str(out), "--seconds", "0.5", "--camera", "2"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    deadline = time.monotonic() + 20
    while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.02)
    if not ready.exists():
        proc.kill()
        stdout, stderr = proc.communicate(timeout=5)
        pytest.fail(f"synthetic encoder did not become ready: {stdout}{stderr}")
    proc.send_signal(signal.SIGINT)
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
