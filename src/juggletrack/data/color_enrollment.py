"""Source-bound manual color enrollment, separate from event analysis.

A declared cutoff constrains sampling time; it does not establish that juggling
has not started, that a circle encloses a whole ball, or the prop's identity.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

from juggletrack.data.review import _source_frame_pts
from juggletrack.detect.registered import BallProfile, register_ball
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.video.reader import VideoReader


def enroll_color(
    video: Path, *, frame: int, circle: tuple[int, int, int], before_s: float,
    note: str, sample_hue_width: bool = False,
) -> tuple[BallProfile, dict]:
    """Sample a selected frame strictly before a declared native-clock cutoff.

    Source and decoded pixels are hashed. Native ffprobe PTS are mandatory; an
    unavailable or disagreeing decoder clock fails instead of using frame/fps.
    """
    if type(frame) is not int or frame < 0:
        raise ValueError("frame must be a nonnegative integer")
    if (isinstance(before_s, bool) or not isinstance(before_s, (int, float))
            or not math.isfinite(before_s) or before_s <= 0):
        raise ValueError("before_s must be a positive finite session time")
    if not isinstance(note, str) or not note.strip():
        raise ValueError("note must describe the selected prop and pose")
    if (not isinstance(circle, tuple) or len(circle) != 3
            or any(type(v) is not int for v in circle)):
        raise ValueError("circle must contain integer center X Y and full radius")
    video = Path(video).resolve()
    source_hash = sha256_file(video)
    pts = _source_frame_pts(video)
    if frame >= len(pts):
        raise ValueError(f"source has no frame {frame}")
    native_t = pts[frame] - pts[0]
    if not native_t < before_s:
        raise ValueError("selected frame must precede cutoff on the native source clock")
    with VideoReader(video) as reader:
        selected = next(((t, image) for i, t, image in reader.frames() if i == frame), None)
    if selected is None:
        raise ValueError(f"could not decode frame {frame}")
    decoded_t, image = selected
    if abs(decoded_t - native_t) > .002:
        raise ValueError("decoded frame time disagrees with native source PTS")
    profile = register_ball(image, *circle, sample_hue_width=sample_hue_width)
    if sha256_file(video) != source_hash:
        raise ValueError("source changed during enrollment")
    height, width = image.shape[:2]
    receipt = dict(
        schema_version=1, created_at=datetime.now(timezone.utc).isoformat(),
        source=str(video), source_sha256=source_hash, frame_idx=frame,
        width=width, height=height, frame_bgr_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
        clock="session_seconds_zero_at_first_source_pts", timestamp_mode="ffprobe_frame_pts_no_fallback",
        source_pts_offset_s=pts[0], source_pts_s=pts[frame], session_t=native_t,
        declared_before_s=float(before_s), decoder_session_t=decoded_t,
        recorded_last_frame_session_t=pts[-1] - pts[0],
        circle=dict(x=circle[0], y=circle[1], radius=circle[2]),
        note=note.strip(), sample_hue_width=sample_hue_width, profile=profile.model_dump(),
        qualification="Manual selection and declared time cutoff; physical prop identity, full visibility "
                      "and absence of prior juggling require source review. Radius transfer assumes "
                      "similar framing. No future frames or event labels supply color samples.",
    )
    return profile, receipt


def write_enrollment(out: Path, profile: BallProfile, receipt: dict) -> None:
    """Write a new package without overwriting an existing calibration."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir()  # Exclusive creation: never remove an already-existing directory.
    try:
        (out / "profile.json").write_text(profile.model_dump_json(indent=2) + "\n")
        (out / "enrollment.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    except BaseException:
        shutil.rmtree(out)
        raise
