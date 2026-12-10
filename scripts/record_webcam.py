"""Record an unannotated, video-only practice take from a macOS webcam."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


CAMERA_FPS = 30
ENCODER_TICKS_PER_SECOND = 1_000_000


def _run_capture(args: list[str]) -> bool:
    """Return whether the user asked FFmpeg to finish the take early."""
    stopped_early = False
    # Keep terminal signals in the parent. Forward the first one immediately so
    # FFmpeg can flush buffered frames and write the MP4 trailer.
    with subprocess.Popen(args, start_new_session=True) as encoder:
        def stop(signum, _frame):
            nonlocal stopped_early
            if stopped_early:
                raise KeyboardInterrupt
            stopped_early = True
            encoder.send_signal(signum)

        try:
            previous = signal.signal(signal.SIGINT, stop)
            try:
                returncode = encoder.wait()
            finally:
                signal.signal(signal.SIGINT, previous)
        except KeyboardInterrupt:
            encoder.kill()
            raise
    if returncode != 0 and not (stopped_early and returncode == 255):
        raise subprocess.CalledProcessError(returncode, args)
    return stopped_early


def record(out: Path, camera: int, seconds: float, note: str, *,
           continued_from: str | None = None) -> Path:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise ValueError(f"{tool} is required on PATH")
    # Claim this take before opening the camera. Concurrent recordings must use separate folders.
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    partial = out / "capture.partial.mp4"
    started = datetime.now(timezone.utc)
    stopped_early = _run_capture([
        "ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostdin", "-n",
        "-f", "avfoundation", "-framerate", str(CAMERA_FPS), "-video_size", "1280x720",
        "-i", f"{camera}:none", "-t", str(seconds), "-an", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-enc_time_base", f"1:{ENCODER_TICKS_PER_SECOND}",
        "-abort_on", "empty_output", str(partial.resolve()),
    ])

    finished = datetime.now(timezone.utc)
    probe_args = ["ffprobe", "-v", "error", "-select_streams", "v:0"]
    if stopped_early:
        probe_args.append("-count_frames")
    result = subprocess.run([
        *probe_args, "-show_entries", "stream=width,height,nb_frames,nb_read_frames,duration",
        "-of", "json", str(partial.resolve()),
    ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.stderr.strip():
        raise ValueError(f"could not read captured video: {result.stderr.strip()}")
    streams = json.loads(result.stdout)["streams"]
    if not streams or int(streams[0].get("nb_frames", 0)) < 1:
        raise ValueError("the captured MP4 has no video frames")
    stream = streams[0]
    if stopped_early and int(stream.get("nb_read_frames", 0)) != int(stream["nb_frames"]):
        raise ValueError("the stopped take could not be decoded in full")
    video = out / "raw.mp4"
    metadata = {
        "video": video.name,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "camera_index": camera,
        "requested_seconds": seconds,
        "stopped_early": stopped_early,
        "duration_seconds": float(stream["duration"]),
        "frame_count": int(stream["nb_frames"]),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "note": note,
    }
    if continued_from is not None:
        metadata["continued_from"] = continued_from
    pending = out / "capture.partial.json"
    pending.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.rename(video)
    pending.rename(out / "capture.json")
    return video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new directory for this take")
    parser.add_argument("--seconds", type=float, default=30, help="recording duration (default 30)")
    parser.add_argument("--camera", type=int, default=0, help="AVFoundation video device index")
    parser.add_argument("--note", default="", help="optional practice note")
    parser.add_argument("--reconnect-after", type=float, metavar="SECONDS",
                        help="if the camera ends a take early, wait this long and reopen it once")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    if args.camera < 0:
        parser.error("--camera must be a nonnegative device index")
    if args.reconnect_after is not None and not (math.isfinite(args.reconnect_after)
                                                 and args.reconnect_after >= 0):
        parser.error("--reconnect-after must be finite and nonnegative")
    destination = args.out
    seconds = args.seconds
    for attempt in range(2):
        try:
            video = record(destination, args.camera, seconds, args.note,
                           continued_from="../raw.mp4" if attempt else None)
            print(f"Saved {video}", flush=True)
            receipt = json.loads((destination / "capture.json").read_text(encoding="utf-8"))
            remaining = seconds - receipt["duration_seconds"]
            # FFprobe reports duration to microseconds. Allow for rounding at one frame.
            if receipt["stopped_early"] or remaining <= 1 / CAMERA_FPS + 1 / ENCODER_TICKS_PER_SECOND:
                return
            print(f"Camera supplied {receipt['duration_seconds']:.3f} of {seconds:g} requested seconds.",
                  flush=True)
            if attempt or args.reconnect_after is None:
                return
            print(f"Reopening camera {args.camera} once after {args.reconnect_after:g}s. "
                  "The next take has its own clock.", flush=True)
            time.sleep(args.reconnect_after)
            destination = args.out / "continuation"
            seconds = remaining
        except KeyboardInterrupt:
            parser.exit(130, f"Capture interrupted. Check {destination} for saved or partial output.\n")
        except FileExistsError:
            parser.exit(1, f"Choose a new directory for this take: {destination}\n")
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            parser.exit(1, f"Capture failed for {destination}: {exc}\n")


if __name__ == "__main__":
    main()
