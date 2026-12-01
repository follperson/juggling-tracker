"""Build a lower-rate replay from exact source frames and their native timestamps."""
from __future__ import annotations

import argparse
import json
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from juggletrack.data.review import _source_frame_pts
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.video.reader import VideoReader


def sample_video(source: Path, out: Path, *, stride: int, phase: int = 0) -> dict:
    """Write video.mp4 and a source-frame map; reject any pixel or clock drift."""
    if type(stride) is not int or stride < 2 or type(phase) is not int or not 0 <= phase < stride:
        raise ValueError("require stride >= 2 and 0 <= phase < stride")
    before = sha256_file(source)
    source_pts = _source_frame_pts(source)
    indices = range(phase, len(source_pts), stride)
    if len(indices) < 2:
        raise ValueError("sample must retain at least two source frames")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    video, manifest = out / "video.mp4", out / "frames.json"
    with ExitStack() as cleanup:
        cleanup.callback(out.rmdir)
        cleanup.callback(video.unlink, missing_ok=True)
        cleanup.callback(manifest.unlink, missing_ok=True)
        # Keep the display matrix and encoded orientation of a phone recording.
        # Let the encoder use the source time base, including variable PTS gaps.
        select = f"select='eq(mod(n,{stride}),{phase})',setpts=PTS-STARTPTS"
        command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-noautorotate", "-i", str(source.resolve()),
                   "-map", "0:v:0", "-map_metadata", "-1", "-an", "-vf", select,
                   "-fps_mode", "passthrough", "-enc_time_base:v", "demux",
                   "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", "-threads", "2", str(video)]
        subprocess.run(command, check=True)
        sample_pts = _source_frame_pts(video)
        offset = source_pts[phase]
        if (len(sample_pts) != len(indices) or
                any(abs(t - (source_pts[i] - offset)) > 1e-6 for i, t in zip(indices, sample_pts))):
            raise ValueError("sample timestamps differ from the selected native source frames")
        with VideoReader(source) as parent, VideoReader(video) as sample:
            sampled = sample.frames()
            decoded = count = 0
            for i, _, frame in parent.frames():
                decoded += 1
                if i in indices:
                    row = next(sampled, None)
                    if row is None or not np.array_equal(row[2], frame):
                        raise ValueError(f"sampled pixels differ from decoded source frame {i}")
                    count += 1
            if decoded != len(source_pts):
                raise ValueError("decoded source frame count disagrees with native source clock")
            if count != len(indices) or next(sampled, None) is not None:
                raise ValueError("decoded sample frame count disagrees with source mapping")
        if sha256_file(source) != before:
            raise ValueError("source changed during sampling")
        receipt = dict(schema_version=1, source_sha256=before, sample_sha256=sha256_file(video),
                       source=str(source.resolve()), sample=video.name, stride=stride, phase=phase,
                       source_first_pts_s=source_pts[0], source_session_offset_s=offset-source_pts[0],
                       frames=[dict(frame_idx=j, source_frame_idx=i, source_pts_s=source_pts[i], t=t)
                               for j, (i, t) in enumerate(zip(indices, sample_pts))])
        manifest.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        cleanup.pop_all()
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--stride", type=int, required=True, help="Retain every Nth displayed frame")
    parser.add_argument("--phase", type=int, default=0, help="Zero-based first frame to retain")
    parser.add_argument("--out", type=Path, required=True, help="New directory for sample and frame map")
    args = parser.parse_args()
    try:
        result = sample_video(args.source, args.out, stride=args.stride, phase=args.phase)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Sampling failed: {exc}\n")
    print(f"Verified {len(result['frames'])} source frames in {args.out}")


if __name__ == "__main__":
    main()
