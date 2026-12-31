"""Encode the pictures of a live session from stdin. A process of its own, because PyAV
and OpenCV each bring their own FFmpeg, which macOS warns about when one process loads both.
"""
from __future__ import annotations

import csv
import os
import shutil
import signal
import sys
from contextlib import ExitStack, suppress
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from juggletrack.video.recording import HEADER

_TICK = Fraction(1, 90_000)
_PER_PIECE = 30
# The session file still has to fit on the disk.
_KEEP_FREE = 10**9


def encode(source, folder: Path) -> None:
    """Write raw.mp4 and one row of frames.csv for each of its pictures, until the input ends.

    It also ends in the middle of a picture, when `live` was killed. If this process is
    killed as well, the video still plays, except for the last second or two.
    """
    problem = None
    with ExitStack() as files:
        container = stream = rows = None
        count = 0
        while len(head := source.read(HEADER.size)) == HEADER.size:
            width, height, idx, ticks, t = HEADER.unpack(head)
            size = width * height * 3
            if len(data := source.read(size)) < size:
                break
            if stream is None:
                folder.mkdir(parents=True, exist_ok=True)
                # In this order, so that a raw.mp4 without frames.csv is never from here.
                log = files.enter_context((folder / "frames.csv").open("x", newline="", encoding="utf-8"))
                video = folder / "raw.mp4"
                video.open("xb").close()
                rows = csv.writer(log)
                rows.writerow(("frame_index", "time_seconds", "pts"))
                container = files.enter_context(av.open(str(video), "w", format="mp4", options={
                    # Pieces of a second while it runs, an ordinary MP4 once it is closed.
                    "movflags": "empty_moov+default_base_moof+hybrid_fragmented",
                    "frag_duration": "1000000", "flush_packets": "1"}))
                stream = container.add_stream("libx264", rate=30)
                stream.width, stream.height = width, height
                stream.pix_fmt = "yuv420p" if width % 2 == height % 2 == 0 else "yuv444p"
                stream.time_base = stream.codec_context.time_base = _TICK
                stream.codec_context.gop_size = _PER_PIECE
                stream.codec_context.max_b_frames = 0
                stream.codec_context.thread_count = 2
                stream.options = {"preset": "veryfast", "crf": "18"}
            if (width, height) != (stream.width, stream.height):
                problem = "the size of the pictures changed"
                break
            picture = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
            frame = av.VideoFrame.from_ndarray(picture, format="bgr24")
            frame.time_base, frame.pts = _TICK, ticks
            container.mux(stream.encode(frame))
            rows.writerow((idx, f"{t:.6f}", ticks))
            log.flush()
            count += 1
            if count % _PER_PIECE == 0 and shutil.disk_usage(folder).free < _KEEP_FREE:
                problem = "the disk is almost full"
                break
        if stream is not None:
            container.mux(stream.encode(None))
    if problem:
        raise OSError(problem)


def main() -> None:
    # It ends when the pictures end. A shutdown stops `live` as well, which closes the pipe.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if hasattr(os, "nice"):  # Not on Windows.
        # The counter comes first when the computer is busy. macOS refuses the call
        # when `live` already runs at the lowest priority.
        with suppress(OSError):
            os.nice(10)
    try:
        encode(sys.stdin.buffer, Path(sys.argv[1]))
    except (OSError, ValueError) as exc:
        print(getattr(exc, "strerror", None) or exc, file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
