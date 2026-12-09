"""Exercise capture orchestration without opening a camera or loading a detector."""

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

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
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "Path(os.environ['CAPTURE_CALL']).write_text(json.dumps(args))\n"
        "assert args[args.index('-f') + 1] == 'avfoundation'\n"
        "assert args[args.index('-framerate') + 1] == '30'\n"
        "assert args[args.index('-video_size') + 1] == '1280x720'\n"
        "assert args[args.index('-i') + 1] == '2:none'\n"
        "assert float(args[args.index('-t') + 1]) == 0.5\n"
        "assert '-n' in args\n"
        "if os.environ.get('CAPTURE_FAIL'):\n"
        "    sys.exit(23)\n"
        "for flag in ('-framerate', '-video_size'):\n"
        "    i = args.index(flag); del args[i:i + 2]\n"
        "args[args.index('-f') + 1] = 'lavfi'\n"
        "args[args.index('-i') + 1] = 'testsrc2=size=1280x720:rate=30:duration=0.4,select=not(eq(n\\,2))'\n"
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


def test_encoder_failure_has_no_success_receipt(tmp_path, fake_capture):
    env, _ = fake_capture
    env["CAPTURE_FAIL"] = "1"
    out = tmp_path / "failed"
    result = _run("--out", out, "--seconds", "0.5", "--camera", "2", env=env)
    assert result.returncode != 0
    assert Path(env["CAPTURE_CALL"]).exists()
    assert not (out / "capture.json").exists()
