"""Verify a sampler receipt before reviewing its full-rate parent recording."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from juggletrack.data.review import _source_frame_pts
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.video.reader import VideoReader


@dataclass(frozen=True)
class ParentFrame:
    source_frame_idx: int
    source_pts_s: float
    source_t: float
    sample_frame_idx: int | None
    sample_t: float | None


@dataclass(frozen=True)
class VerifiedParentSource:
    """Native decoded indices and clocks, including frames omitted by sampling.

    ``source_pts_s`` preserves the container epoch; ``source_t`` starts at the
    parent's first frame. Sample time starts at its selected phase, so add
    ``source_session_offset_s`` to compare sample time with ``source_t``.
    """

    frames: tuple[ParentFrame, ...]
    source_first_pts_s: float
    source_session_offset_s: float
    source_sha256: str
    sample_sha256: str
    width: int
    height: int

    @property
    def sampled_frames(self) -> tuple[ParentFrame, ...]:
        return tuple(frame for frame in self.frames if frame.sample_frame_idx is not None)


def _matches_clock(value: object, expected: float) -> bool:
    return (type(value) in (int, float) and math.isfinite(value)
            and abs(value - expected) <= 1e-6)


def verify_parent_source(sampled_video: Path, receipt_path: Path,
                         parent_video: Path) -> VerifiedParentSource:
    """Recheck sampler v1 hashes, indices, native clocks, geometry and pixels.

    Paths in receipts are provenance, not authority: callers explicitly supply
    both video paths, allowing relocation without trusting a stale source path.
    This decodes both videos once and returns only verified scalar metadata.
    Raises ValueError for an invalid or stale receipt. Does not write files.
    """
    sampled_video, receipt_path, parent_video = map(Path, (
        sampled_video, receipt_path, parent_video))
    try:
        receipt = json.loads(receipt_path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError('invalid sampler receipt JSON') from exc
    if not isinstance(receipt, dict) or type(receipt.get('schema_version')) is not int or (
            receipt['schema_version'] != 1):
        raise ValueError('unsupported sampler receipt schema')
    source_hash, sample_hash = sha256_file(parent_video), sha256_file(sampled_video)
    if receipt.get('source_sha256') != source_hash or receipt.get('sample_sha256') != sample_hash:
        raise ValueError('sampler receipt SHA256 does not match parent/sample videos')
    stride, phase = receipt.get('stride'), receipt.get('phase')
    if type(stride) is not int or stride < 2 or type(phase) is not int or not 0 <= phase < stride:
        raise ValueError('invalid sampler stride/phase')
    source_pts, sample_pts = _source_frame_pts(parent_video), _source_frame_pts(sampled_video)
    indices = range(phase, len(source_pts), stride)
    rows = receipt.get('frames')
    if len(indices) < 2 or not isinstance(rows, list) or len(rows) != len(indices) or (
            len(sample_pts) != len(indices)):
        raise ValueError('sampler receipt frame count disagrees with videos')
    offset = source_pts[phase]
    if not _matches_clock(receipt.get('source_first_pts_s'), source_pts[0]) or (
            not _matches_clock(receipt.get('source_session_offset_s'), offset-source_pts[0])):
        raise ValueError('sampler receipt source epoch/offset disagrees with native clock')
    selected = {}
    for j, (i, t, row) in enumerate(zip(indices, sample_pts, rows)):
        if (not isinstance(row, dict) or type(row.get('frame_idx')) is not int
                or row['frame_idx'] != j or type(row.get('source_frame_idx')) is not int
                or row['source_frame_idx'] != i):
            raise ValueError('sampler receipt indices disagree with stride/phase')
        if (not _matches_clock(row.get('source_pts_s'), source_pts[i])
                or not _matches_clock(row.get('t'), t)
                or not _matches_clock(t, source_pts[i]-offset)):
            raise ValueError('sampler receipt timestamps disagree with native clocks')
        selected[i] = (j, t)
    with VideoReader(parent_video) as parent, VideoReader(sampled_video) as sample:
        width, height = parent.info.width, parent.info.height
        if (sample.info.width, sample.info.height) != (width, height):
            raise ValueError('sample geometry differs from parent')
        sampled = sample.frames()
        decoded = 0
        for i, _, frame in parent.frames():
            decoded += 1
            if frame.shape[:2] != (height, width):
                raise ValueError('decoded parent geometry disagrees with metadata')
            if i in selected:
                row = next(sampled, None)
                if row is None or row[0] != selected[i][0] or not np.array_equal(row[2], frame):
                    raise ValueError(f'sampled pixels/geometry differ from parent frame {i}')
        if decoded != len(source_pts) or next(sampled, None) is not None:
            raise ValueError('decoded frame counts disagree with native clocks')
    if sha256_file(parent_video) != source_hash or sha256_file(sampled_video) != sample_hash:
        raise ValueError('parent/sample changed during verification')
    frames = tuple(ParentFrame(i, t, t-source_pts[0], *selected.get(i, (None, None)))
                   for i, t in enumerate(source_pts))
    return VerifiedParentSource(frames, source_pts[0], offset-source_pts[0], source_hash,
                                sample_hash, width, height)
