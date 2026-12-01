"""One-pass private export of a sparse union of original decoded source frames."""
from __future__ import annotations

import math
import shutil
from pathlib import Path

import cv2

from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.video.reader import VideoReader


def export_native_frames(video: Path, out: Path, indices: set[int], *,
                         source_pts: list[float], expected_sha256: str) -> dict:
    """Decode once, write each selected native PNG once, and bind its checksum.

    ``source_pts`` must be the caller's strict ffprobe frame clock for this
    SHA256-bound source. No FPS-derived seeking or image transforms are used.
    The output directory is exclusive and removed if any export check fails.
    """
    if (not source_pts or any(type(t) not in (int, float) or not math.isfinite(t)
                              for t in source_pts)
            or any(b <= a for a, b in zip(source_pts, source_pts[1:]))
            or any(type(i) is not int or not 0 <= i < len(source_pts) for i in indices)):
        raise ValueError('selected source frames require valid native indices and increasing PTS')
    if sha256_file(video) != expected_sha256:
        raise ValueError('source changed before native frame export')
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    try:
        rows = {}
        with VideoReader(video) as reader:
            width, height = reader.info.width, reader.info.height
            if indices:
                final = max(indices)
                for expected_index, (idx, _, frame) in enumerate(reader.frames()):
                    if idx != expected_index or idx >= len(source_pts):
                        raise ValueError('decoded indices disagree with native source clock')
                    if frame.shape[:2] != (height, width):
                        raise ValueError('decoded geometry disagrees with source metadata')
                    if idx in indices:
                        filename = f'frame_{idx:08d}.png'
                        path = out / filename
                        if not cv2.imwrite(str(path), frame):
                            raise OSError(f'could not write native source frame {idx}')
                        rows[idx] = dict(frame_idx=idx, source_pts_s=source_pts[idx],
                                         t=source_pts[idx]-source_pts[0], image=filename,
                                         image_sha256=sha256_file(path))
                    if idx == final:
                        break
        if set(rows) != indices:
            raise ValueError('decoded source ended before every selected native frame')
        if sha256_file(video) != expected_sha256:
            raise ValueError('source changed during native frame export')
        return dict(source_sha256=expected_sha256, width=width, height=height, frames=rows)
    except BaseException:
        shutil.rmtree(out)
        raise
