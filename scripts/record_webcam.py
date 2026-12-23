"""Record an unannotated, video-only practice take from a macOS webcam."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from select import select


CAMERA_FPS = 30
GAP_INTERVAL = Fraction(3, CAMERA_FPS)
ENCODER_TICKS_PER_SECOND = 1_000_000
FRAME_DURATION_TOLERANCE = 1 / CAMERA_FPS + 1 / ENCODER_TICKS_PER_SECOND
CAMERA_OPEN_TIMEOUT = 8
CAPTURE_CLOCK_GRACE = 2
CAMERA_STOP_GRACE = 1
ENCODER_DRAIN_GRACE = 5
# A second Ctrl-C this soon after the first is part of the same request to stop.
REPEAT_PRESS_WINDOW = 1


def _signal_child(process: subprocess.Popen, signum: int) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass
    except PermissionError as refused:
        # macOS answers EPERM once every process in the group is exiting or unreaped,
        # which can be before poll() sees the exit. A child that stays up is a real refusal.
        try:
            process.wait(timeout=CAMERA_STOP_GRACE)
        except subprocess.TimeoutExpired:
            raise refused from None


class _ReaderError(subprocess.CalledProcessError):
    """Camera reader exited unsuccessfully after the encoder finished cleanly."""

    def __init__(self, returncode: int, cmd: list[str], stopped_by_user: bool):
        super().__init__(returncode, cmd)
        self.stopped_by_user = stopped_by_user


@contextmanager
def _restoring_interrupt_handler():
    previous = signal.getsignal(signal.SIGINT)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _say(line: str) -> None:
    """Print at once. Safe inside a signal handler, and harmless after the terminal closes."""
    try:
        os.write(1, f"{line}\n".encode())
    except OSError:
        pass


def _save_through_press(first_press: float | None, presses: list[float]):
    """Keep saving through one Ctrl-C. A separate second one interrupts.

    ``first_press`` is the press that stopped the take, if one did. Without it, the
    first press received here is added to ``presses``.
    """
    def handle(_signum, _frame):
        nonlocal first_press
        if first_press is None:
            first_press = time.monotonic()
            presses.append(first_press)
            _say("\nStill saving the take. Press Ctrl-C again to abandon it.")
        elif time.monotonic() - first_press >= REPEAT_PRESS_WINDOW:
            raise KeyboardInterrupt
    return handle


def _run_capture(reader_args: list[str], encoder_args: list[str], seconds: float,
                 hangups: list[int], presses: list[float]) -> str | None:
    """Return the reason when the recorder stops the camera reader.

    ``hangups`` fills when the terminal closes, which ends the take like Ctrl-C.
    The handler that saves through one Ctrl-C stays installed, so the caller restores
    SIGINT once the take is saved.
    """
    first_press = None
    aborting = False
    terminating = False

    def stop(signum, _frame):
        nonlocal first_press, aborting, terminating
        if signum == signal.SIGTERM:
            terminating = True
        elif first_press is None:
            first_press = time.monotonic()
        elif time.monotonic() - first_press >= REPEAT_PRESS_WINDOW:
            aborting = True

    # A supervisor's SIGTERM cancels the take. Record the request in the handler
    # so it cannot interrupt child creation before cleanup has been registered.
    signal.signal(signal.SIGINT, stop)
    previous_terminate = signal.signal(signal.SIGTERM, stop)
    try:
        with ExitStack() as children:
            reader = children.enter_context(subprocess.Popen(
                reader_args, stdout=subprocess.PIPE, start_new_session=True))
            children.callback(_signal_child, reader, signal.SIGKILL)
            with reader.stdout as camera_pipe:
                open_deadline = time.monotonic() + CAMERA_OPEN_TIMEOUT
                camera_deadline = open_deadline
                # Give the camera time to open before starting the recording clock.
                while not (first_press or hangups or terminating) and time.monotonic() < open_deadline:
                    readable, _, _ = select([camera_pipe], [], [], 0.05)
                    if readable:
                        camera_deadline = time.monotonic() + seconds + CAPTURE_CLOCK_GRACE
                        break
                if terminating:
                    raise SystemExit(128 + signal.SIGTERM)
                # Closing the parent's copy lets the encoder see EOF when a
                # camera reader is killed while blocked in a device read.
                encoder = children.enter_context(subprocess.Popen(
                    encoder_args, stdin=camera_pipe, start_new_session=True))
            children.callback(_signal_child, encoder, signal.SIGKILL)

            stop_reason = None
            stop_deadline = drain_deadline = None
            forced = False
            while not terminating:
                if aborting:
                    raise KeyboardInterrupt
                if first_press or hangups:
                    stop_reason = "user_interrupt"
                now = time.monotonic()
                camera_code, encoder_code = reader.poll(), encoder.poll()
                if encoder_code not in (None, 0):
                    raise subprocess.CalledProcessError(encoder_code, encoder_args)
                if camera_code is not None and encoder_code is not None:
                    break
                if camera_code is not None:
                    if drain_deadline is None:
                        drain_deadline = now + ENCODER_DRAIN_GRACE
                    elif now >= drain_deadline:
                        raise ValueError("FFmpeg did not finish writing the take after the camera closed")
                elif stop_deadline is None and (first_press or hangups or now >= camera_deadline):
                    stop_reason = stop_reason or "capture_timeout"
                    _signal_child(reader, signal.SIGINT)
                    stop_deadline = now + CAMERA_STOP_GRACE
                elif stop_deadline is not None and now >= stop_deadline and not forced:
                    _signal_child(reader, signal.SIGKILL)
                    forced = True
                time.sleep(0.05)
    finally:
        signal.signal(signal.SIGTERM, previous_terminate)
        signal.signal(signal.SIGINT, _save_through_press(first_press, presses))
    if terminating:
        raise SystemExit(128 + signal.SIGTERM)
    if aborting:
        raise KeyboardInterrupt
    accepted_camera_codes = {0}
    if stop_deadline is not None:
        accepted_camera_codes.update({255, -signal.SIGINT})
    if forced:
        accepted_camera_codes.add(-signal.SIGKILL)
    if camera_code not in accepted_camera_codes:
        if camera_code > 0:
            raise _ReaderError(camera_code, reader_args, bool(first_press or hangups))
        raise subprocess.CalledProcessError(camera_code, reader_args)
    return "user_interrupt" if first_press or hangups else stop_reason


def _timestamp_gaps(probe: dict, stream: dict) -> list[dict] | None:
    """Locate long intervals in the saved MP4, relative to the first displayed frame."""
    # The recorder writes one H.264 sample per frame. B frames can make packet
    # order differ from playback order, so use sorted presentation timestamps.
    packets = probe.get("packets", [])
    if len(packets) != int(stream["nb_frames"]):
        return None
    try:
        tick = Fraction(stream["time_base"])
        pts = sorted(packet["pts"] for packet in packets)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if tick <= 0 or any(type(t) is not int for t in pts):
        return None
    gaps = []
    for i, (start, end) in enumerate(zip(pts, pts[1:])):
        if start == end:
            return None
        interval = (end - start) * tick
        if interval >= GAP_INTERVAL:
            gaps.append({
                "first_frame": i,
                "last_frame": i + 1,
                "start_seconds": float((start - pts[0]) * tick),
                "end_seconds": float((end - pts[0]) * tick),
                "interval_seconds": float(interval),
            })
    return gaps


def record(out: Path, camera: int, seconds: float, note: str, *,
           continued_from: str | None = None, recover_reader_error: bool = False,
           hangups: list[int] | None = None, presses: list[float] | None = None) -> Path:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise ValueError(f"{tool} is required on PATH")
    # Claim this take before opening the camera. Concurrent recordings must use separate folders.
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    partial = out / "capture.partial.mp4"
    started = datetime.now(timezone.utc)
    ffmpeg = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostdin", "-n"]
    reader_args = [
        *ffmpeg,
        "-f", "avfoundation", "-framerate", str(CAMERA_FPS), "-video_size", "1280x720",
        "-i", f"{camera}:none", "-t", str(seconds), "-an", "-c:v", "copy",
        "-flush_packets", "1", "-f", "nut", "pipe:1",
    ]
    encoder_args = [
        *ffmpeg,
        "-probesize", "32", "-analyzeduration", "1", "-fflags", "+discardcorrupt",
        "-f", "nut", "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-enc_time_base", f"1:{ENCODER_TICKS_PER_SECOND}",
        "-abort_on", "empty_output", str(partial.resolve()),
    ]
    camera_exit_code = None
    try:
        stop_reason = _run_capture(reader_args, encoder_args, seconds,
                                   [] if hangups is None else hangups,
                                   [] if presses is None else presses)
        stopped_by_user = stop_reason == "user_interrupt"
    except _ReaderError as exc:
        if not recover_reader_error:
            raise
        camera_exit_code = exc.returncode
        stop_reason = "camera_error"
        stopped_by_user = exc.stopped_by_user

    finished = datetime.now(timezone.utc)
    _say("Recording ended. Checking and saving the take."
         + (" A later Ctrl-C abandons the save." if stopped_by_user else ""))
    probe_args = ["ffprobe", "-v", "error", "-select_streams", "v:0"]
    if stop_reason is not None:
        probe_args.append("-count_frames")
    # Its own session keeps a closing terminal from killing the check of a finished take.
    result = subprocess.run([
        *probe_args, "-show_entries",
        "stream=width,height,nb_frames,nb_read_frames,duration,time_base:packet=pts",
        "-of", "json", str(partial.resolve()),
    ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True)
    if result.stderr.strip():
        raise ValueError(f"could not read captured video: {result.stderr.strip()}")
    probe = json.loads(result.stdout)
    streams = probe["streams"]
    if not streams or int(streams[0].get("nb_frames", 0)) < 1:
        raise ValueError("the captured MP4 has no video frames")
    stream = streams[0]
    if stop_reason is not None and int(stream.get("nb_read_frames", 0)) != int(stream["nb_frames"]):
        raise ValueError("the stopped take could not be decoded in full")
    duration = float(stream["duration"])
    if camera_exit_code is not None and (not math.isfinite(duration) or duration <= 0):
        raise ValueError("the recovered take has no usable duration")
    partial_take = seconds - duration > FRAME_DURATION_TOLERANCE
    # A stop that arrived once the take had its full length did not cut it short.
    if not partial_take:
        stopped_by_user = False
        if stop_reason == "user_interrupt":
            stop_reason = None
    video = out / "raw.mp4"
    metadata = {
        "video": video.name,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "camera_index": camera,
        "requested_seconds": seconds,
        "stopped_early": stopped_by_user,
        "stop_reason": stop_reason or ("short_capture" if partial_take else "duration_reached"),
        "partial": partial_take,
        "duration_seconds": duration,
        "timestamp_gap_threshold_seconds": float(GAP_INTERVAL),
        "timestamp_gaps": _timestamp_gaps(probe, stream),
        "frame_count": int(stream["nb_frames"]),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "note": note,
    }
    if camera_exit_code is not None:
        metadata["camera_exit_code"] = camera_exit_code
    if continued_from is not None:
        metadata["continued_from"] = continued_from
    pending = out / "capture.partial.json"
    pending.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Hold Ctrl-C so that it cannot leave the video without its receipt.
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    partial.rename(video)
    pending.rename(out / "capture.json")
    signal.pthread_sigmask(signal.SIG_SETMASK, mask)
    return video


@_restoring_interrupt_handler()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new directory for this take")
    parser.add_argument("--seconds", type=float, default=30, help="recording duration (default 30)")
    parser.add_argument("--camera", type=int, default=0, help="AVFoundation video device index")
    parser.add_argument("--note", default="", help="optional practice note")
    parser.add_argument("--recover-reader-error", action="store_true",
                        help="save a fully decodable take if the camera reader exits with an error")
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
    # The camera processes run in their own sessions, so a closing terminal signals only
    # this process. Under nohup the signal stays ignored and the take runs on.
    hangups: list[int] = []
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
        signal.signal(signal.SIGHUP, lambda signum, _frame: hangups.append(signum))
    interrupt = signal.getsignal(signal.SIGINT)
    presses: list[float] = []  # A Ctrl-C that arrived after a recording had ended.
    for attempt in range(2):
        try:
            video = record(destination, args.camera, seconds, args.note,
                           continued_from="../raw.mp4" if attempt else None,
                           recover_reader_error=args.recover_reader_error, hangups=hangups,
                           presses=presses)
            print(f"Saved {video}", flush=True)
            receipt = json.loads((destination / "capture.json").read_text(encoding="utf-8"))
            if receipt["stop_reason"] == "camera_error":
                print(f"Camera error (reader exit {receipt['camera_exit_code']}). "
                      f"Recovered {receipt['frame_count']} frames. Check the end of the take.",
                      flush=True)
            gaps = receipt["timestamp_gaps"]
            if gaps is None:
                print("Could not check frame timestamps for gaps.", flush=True)
            elif gaps:
                longest = max(gaps, key=lambda gap: gap["interval_seconds"])
                print(f"Timestamp gaps: {len(gaps)}. Longest interval "
                      f"{longest['interval_seconds']:.3f}s from {longest['start_seconds']:.3f}s "
                      f"to {longest['end_seconds']:.3f}s. Review this part of the take.",
                      flush=True)
            remaining = seconds - receipt["duration_seconds"]
            if hangups or receipt["stopped_early"] or not receipt["partial"]:
                return
            print(f"Camera supplied {receipt['duration_seconds']:.3f} of {seconds:g} requested seconds.",
                  flush=True)
            if attempt or args.reconnect_after is None or presses:
                return
            print(f"Reopening camera {args.camera} once after {args.reconnect_after:g}s. "
                  "The next take has its own clock.", flush=True)
            # From here a Ctrl-C ends the session at once. Look for one that came just before.
            signal.signal(signal.SIGINT, interrupt)
            if presses:
                return
            time.sleep(args.reconnect_after)
            if hangups:
                return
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
