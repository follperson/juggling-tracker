"""Private streaming MP4 encoder, deliberately isolated from OpenCV imports."""
from __future__ import annotations

from fractions import Fraction
import math
import struct
import sys

import av
import numpy as np


_HEADER = struct.Struct("!IId")


def _read_exact(source, size):
    data = source.read(size)
    if len(data) != size:
        raise ValueError("truncated overlay frame stream")
    return data


def _native_final_duration(path, final_pts, time_base):
    """Inspect only the last source GOP; accept durations on an agreeing clock."""
    if not path:
        return None
    try:
        with av.open(path) as container:
            video = container.streams.video[0]
            if (video.duration is None or video.duration <= 0
                    or video.start_time is None or video.time_base is None):
                return None
            first = next((p for p in container.demux(video) if p.size), None)
            if first is None or first.pts is None or first.pts != video.start_time:
                return None
            epoch = first.pts
            end = video.start_time + video.duration
            container.seek(max(epoch, end - 1), stream=video, backward=True)
            last = None
            for packet in container.demux(video):
                if not packet.size:
                    continue
                if packet.pts is None:
                    return None
                if last is None or packet.pts > last.pts:
                    last = packet
            if last is None or round((last.pts - epoch) * video.time_base / time_base) != final_pts:
                return None
            duration = last.duration or (end - last.pts)
            if duration <= 0:
                return None
            ticks = round(duration * video.time_base / time_base)
            return ticks if ticks > 0 else None
    except (av.FFmpegError, OSError, ValueError, IndexError, OverflowError):
        return None


def encode(source, out_path, fps, source_path=""):
    """Keep reader frame starts, with verified native final hold or nominal FPS."""
    rate = Fraction(fps).limit_denominator(1_000_000)
    time_base = Fraction(1, 1_000_000)
    duration = max(1, round(1 / rate / time_base))
    with av.open(out_path, mode="w", format="mp4") as container:
        stream = None
        previous_pts = -1
        pending = None

        def mux(packets):
            nonlocal pending
            for packet in packets:
                # Keep just the last encoded packet until its native hold is known.
                if pending is not None:
                    container.mux(pending)
                packet.duration = round(duration * time_base / packet.time_base)
                pending = packet

        while True:
            first = source.read(1)
            if not first:
                break
            width, height, t = _HEADER.unpack(first + _read_exact(source, _HEADER.size - 1))
            if width == 0 or height == 0 or not math.isfinite(t) or t < 0:
                raise ValueError("invalid overlay dimensions or timestamp")
            if stream is None:
                stream = container.add_stream("libx264", rate=rate)
                stream.width, stream.height = width, height
                stream.pix_fmt = "yuv420p" if width % 2 == height % 2 == 0 else "yuv444p"
                stream.time_base = time_base
                stream.codec_context.time_base = time_base
                stream.codec_context.max_b_frames = 0
                stream.options = {"preset": "veryfast", "crf": "18"}
            if (width, height) != (stream.width, stream.height):
                raise ValueError("overlay frame dimensions changed during decode")
            pts = round(t / time_base)
            if pts <= previous_pts:
                raise ValueError("overlay frame times must increase at microsecond precision")
            image = np.frombuffer(_read_exact(source, width * height * 3), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image.reshape(height, width, 3), format="bgr24")
            frame.time_base, frame.pts, frame.duration = time_base, pts, duration
            mux(stream.encode(frame))
            previous_pts = pts
        if stream is None:
            raise ValueError("overlay source contained no decoded frames")
        mux(stream.encode())
        if pending is None:
            raise ValueError("overlay encoder produced no video packets")
        final_duration = _native_final_duration(source_path, previous_pts, time_base)
        if (final_duration is not None and pending.pts is not None
                and round(pending.pts * pending.time_base / time_base) == previous_pts):
            pending.duration = round(final_duration * time_base / pending.time_base)
        container.mux(pending)


def main():
    try:
        encode(sys.stdin.buffer, sys.argv[1], float(sys.argv[2]),
               sys.argv[3] if len(sys.argv) > 3 else "")
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
