"""Ball detection interfaces. Implementations must NOT import cv2/torch at module load."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from juggletrack.types import Detection


@runtime_checkable
class BallDetector(Protocol):
    def detect(self, frame: np.ndarray, frame_idx: int, t: float) -> list[Detection]:
        """Return ball detections for one BGR frame (normalized coordinates)."""
        ...


@runtime_checkable
class BatchBallDetector(BallDetector, Protocol):
    """A detector that is faster when one call covers several frames."""

    batch_size: int

    def detect_batch(self, frames: list[tuple[int, float, np.ndarray]]) -> list[Detection]:
        """Return the detections of (index, time, BGR image) frames, in frame order.

        One ``detect`` call for each frame gives the same boxes. On a GPU their
        values can differ by a rounding error."""
        ...
