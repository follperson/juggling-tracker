"""Opt-in image wrist/ball attachment diagnostic; never changes catch events.

The caller must bind a source ball identity and a consistent wrist identity.
Coordinates and forearm lengths are native pixels, time is source seconds.
Missing/inconsistent image evidence abstains rather than implying flight.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class WristBallSample:
    t: float
    ball: tuple[float, float]
    wrist: tuple[float, float]
    elbow: tuple[float, float]
    wrist_confidence: float
    elbow_confidence: float


def wrist_attachment(
    samples: list[WristBallSample], short_raster_px: float, *, sensitivity: float = 1.0
) -> dict:
    """Measure co-motion over one source-bound window with conservative abstention.

    ``sensitivity`` scales distance and displacement cutoffs only; it is for
    descriptive threshold sweeps, not per-recording tuning. Flight evidence
    means motion relative to this wrist, not a verified incoming catch.
    """
    unknown = {"state": "unknown", "reason": "insufficient_image_support"}
    if not np.isfinite(short_raster_px) or short_raster_px <= 0:
        raise ValueError("short_raster_px must be finite and positive")
    if not np.isfinite(sensitivity) or sensitivity <= 0:
        raise ValueError("sensitivity must be finite and positive")
    if len(samples) < 3:
        return unknown
    data = np.array(
        [
            [s.t, *s.ball, *s.wrist, *s.elbow, s.wrist_confidence, s.elbow_confidence]
            for s in samples
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(data)):
        return {"state": "unknown", "reason": "nonfinite_image_support"}
    gaps = np.diff(data[:, 0])
    if np.any(gaps <= 0) or np.any(gaps > 0.100001) or data[-1, 0] - data[0, 0] < 0.066:
        return {"state": "unknown", "reason": "source_time_support"}
    if np.any(data[:, 7:] < 0.5):
        return {"state": "unknown", "reason": "low_pose_confidence"}
    forearm = np.linalg.norm(data[:, 3:5] - data[:, 5:7], axis=1)
    if np.any(forearm < 0.025 * short_raster_px) or np.any(forearm > 0.5 * short_raster_px):
        return {"state": "unknown", "reason": "forearm_scale"}
    scale = float(np.median(forearm))
    relative = data[:, 1:3] - data[:, 3:5]
    distances = np.linalg.norm(relative, axis=1) / scale
    relative_rms = float(np.sqrt(np.mean(np.sum((relative - relative.mean(axis=0)) ** 2, axis=1))))
    relative_rms /= scale
    ball_displacement = float(np.linalg.norm(data[-1, 1:3] - data[0, 1:3]) / scale)
    state: Literal["unknown", "attached_evidence", "flight_evidence"] = "unknown"
    if np.all(distances <= 0.6 * sensitivity) and relative_rms <= 0.15 * sensitivity:
        if ball_displacement >= 0.1:
            state = "attached_evidence"
    elif np.any(distances >= sensitivity) or relative_rms >= 0.35 * sensitivity:
        state = "flight_evidence"
    return dict(
        state=state,
        reason="relative_wrist_motion",
        n=len(samples),
        forearm_px=scale,
        max_distance_forearms=float(distances.max()),
        relative_rms_forearms=relative_rms,
        ball_displacement_forearms=ball_displacement,
    )
