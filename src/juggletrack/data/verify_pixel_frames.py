"""Verify reviewed gallery pixels against a sequential decode of their source film."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from juggletrack.data.review import _source_frame_pts
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.video.reader import VideoReader

NATIVE_PTS_TOLERANCE_S = 1e-6


def _file_identity(path: Path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def verify_pixel_frames(
    video: Path, *, source_sha256: str, frames: list[tuple[int, float, np.ndarray]]
) -> None:
    """Check native indices, container PTS, geometry and exact decoded BGR pixels.

    Queries may be sparse, out of order, or repeat an index; every supplied
    image is checked. Decode once from frame zero through the largest queried
    index, without seeking. Reader timestamps are deliberately ignored because
    they can be rebased or fall back to FPS; only ffprobe supplies native PTS.
    No output files are written. A changing source is rejected, not modified.
    """
    video = Path(video)
    if not frames:
        raise ValueError("need at least one expected native frame")
    selected = {}
    for index, pts, image in frames:
        if (
            type(index) is not int
            or index < 0
            or type(pts) not in (int, float)
            or not math.isfinite(pts)
        ):
            raise ValueError(
                "expected frames need nonnegative integer indices and finite native PTS"
            )
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or not all(image.shape[:2])
        ):
            raise ValueError(f"expected native uint8 BGR pixels at frame {index}")
        selected.setdefault(index, []).append((pts, image))
    signature = _file_identity(video)
    if sha256_file(video) != source_sha256:
        raise ValueError("video SHA256 differs from reviewed source")
    if _file_identity(video) != signature:
        raise ValueError("source changed during hashing")
    stamps = _source_frame_pts(video)
    for index, queries in selected.items():
        if index >= len(stamps):
            raise ValueError(f"native source frame index out of range: {index}")
        if any(abs(stamps[index] - pts) > NATIVE_PTS_TOLERANCE_S for pts, _ in queries):
            raise ValueError(f"native source PTS differs at frame {index}")
    final = max(selected)
    with VideoReader(video) as reader:
        shape = (reader.info.height, reader.info.width, 3)
        for expected_index, (index, _, image) in enumerate(reader.frames()):
            if index != expected_index or index >= len(stamps):
                raise ValueError("decoded indices disagree with native source clock")
            if image.shape != shape or image.dtype != np.uint8:
                raise ValueError(f"decoded source geometry differs at frame {index}")
            for _, expected in selected.pop(index, []):
                if expected.shape != shape or not np.array_equal(image, expected):
                    raise ValueError(f"original source pixels/geometry differ at frame {index}")
            if index == final:
                break
    if selected:
        raise ValueError(f"decoded source ended before native frame {min(selected)}")
    if sha256_file(video) != source_sha256 or _file_identity(video) != signature:
        raise ValueError("source changed during pixel verification")
