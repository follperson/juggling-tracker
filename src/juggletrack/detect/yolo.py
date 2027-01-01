"""YOLO ball detector (stock COCO or fine-tuned). ultralytics is imported
lazily in __init__ so `import juggletrack` (and the whole event core) stays
torch-free.
"""
from __future__ import annotations

import time

import numpy as np

from juggletrack.detect.weights import resolve_model
from juggletrack.types import Detection

SPORTS_BALL_CLASS = 32  # COCO 80-class index
BALL_CLASS_NAMES = frozenset({"ball", "sports ball"})
GPU_BATCH = 16
# Ultralytics stops filtering boxes this long after it began, plus 0.05 s for
# each frame. The frames it did not reach, always the last ones, get no boxes.
_FILTER_LIMIT_S = 2.0


def resolve_ball_classes(names: dict[int, str]) -> tuple[int, ...] | None:
    """Class-id filter for ball-like classes in a loaded model.

    Stock COCO models keep only 'sports ball' (32); fine-tuned single-class
    models match their 'ball' class. None (no filter) when no name matches —
    a custom ball model may name its class anything, and filtering a
    dedicated detector to an id it doesn't have silences it entirely.
    """
    matched = tuple(sorted(
        i for i, n in names.items() if str(n).lower() in BALL_CLASS_NAMES
    ))
    return matched or None


def detections_from_xywhn(
    xywhn: np.ndarray, confs: np.ndarray, frame_idx: int, t: float
) -> list[Detection]:
    """Convert ultralytics normalized-center boxes to Detections."""
    return [
        Detection(
            frame_idx=frame_idx, t=t,
            x=float(cx), y=float(cy), w=float(w), h=float(h),
            confidence=float(c),
        )
        for (cx, cy, w, h), c in zip(xywhn, confs)
    ]


class YOLODetector:
    def __init__(
        self,
        model_path: str | None = None,
        conf: float = 0.05,
        imgsz: int = 640,
        classes: tuple[int, ...] | None = None,
        device: str | None = None,
    ):
        model_path = resolve_model(model_path)
        from ultralytics import YOLO  # lazy: torch loads only when a real detector is built

        self._model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        # None = resolve from the model's own class names, so fine-tuned
        # single-class 'ball' models aren't silently filtered to COCO id 32.
        self.classes = (
            classes if classes is not None
            else resolve_ball_classes(self._model.names or {})
        )
        if device is None:
            import torch

            on_gpu = torch.cuda.is_available()
            # Ultralytics picks CUDA itself when device is None, but never MPS.
            if not on_gpu and torch.backends.mps.is_available():
                device, on_gpu = "mps", True
        else:
            on_gpu = not str(device).lower().startswith("cpu")
        self.device = device
        # Measured on the CPU, a batch is slower than its frames one by one.
        # Exported weights can be fixed to one image for each call.
        self.variable_imgsz = model_path.endswith(".pt")
        self.batch_size = GPU_BATCH if on_gpu and self.variable_imgsz else 1

    def can_skip_batch(self, first_idx: int) -> bool:
        # Keep startup on the original first GPU batch. Otherwise startup
        # time alone could trigger single-frame retries inside the selection.
        return self.batch_size == 1 or first_idx != 0

    def detect(self, frame: np.ndarray, frame_idx: int, t: float) -> list[Detection]:
        return self.detect_batch([(frame_idx, t, frame)])

    def detect_batch(self, frames: list[tuple[int, float, np.ndarray]]) -> list[Detection]:
        images = [image for *_, image in frames]
        started = time.time()
        results = self._predict(images)
        if len(images) > 1 and time.time() - started > _FILTER_LIMIT_S:
            for i in reversed(range(len(images))):
                if results[i].boxes:
                    break
                results[i] = self._predict([images[i]])[0]
        return [
            det
            for (idx, t, _), result in zip(frames, results, strict=True)
            if result.boxes
            for det in detections_from_xywhn(
                result.boxes.xywhn.cpu().numpy(), result.boxes.conf.cpu().numpy(), idx, t
            )
        ]

    def _predict(self, images: list[np.ndarray]) -> list:
        return self._model.predict(
            images,
            conf=self.conf,
            imgsz=self.imgsz,
            classes=list(self.classes) if self.classes is not None else None,
            device=self.device,
            verbose=False,
        )
