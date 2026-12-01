"""Unseeded offline temporal silhouettes for source review, with five-frame lookahead.

This is a candidate bank, never a detector stream or evidence of ball identity.
Only eleven reduced grayscale frames are retained while decoding.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

from juggletrack.video.reader import VideoReader

RECIPE = {
    "name": "signed-short-window-temporal-v1",
    "working_short_side": 540,
    "background_offsets_frames": [-5, -3, 3, 5],
    "gray_max": 110,
    "minimum_signed_darkening": 18,
    "morphology": "3x3 elliptical open once then close once",
    "minimum_area_fraction": .00008,
    "maximum_area_fraction": .003,
    "aspect_min": .4,
    "aspect_max": 2.5,
    "fill_min": .3,
    "lookahead_frames": 5,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _candidates(current: np.ndarray, background: np.ndarray, width: int, height: int) -> list:
    darkening = background - current.astype("float32")
    mask = ((darkening >= RECIPE["minimum_signed_darkening"])
            & (current <= RECIPE["gray_max"])).astype("uint8") * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    sx, sy = width / current.shape[1], height / current.shape[0]
    candidates = []
    for i in range(1, count):
        x, y, bw, bh, area = map(int, stats[i])
        if not RECIPE["minimum_area_fraction"] <= area / current.size <= RECIPE["maximum_area_fraction"]:
            continue
        if not RECIPE["aspect_min"] <= bw / bh <= RECIPE["aspect_max"]:
            continue
        fill = area / (bw * bh)
        if fill < RECIPE["fill_min"]:
            continue
        candidates.append({
            "x_px": float(centroids[i, 0] * sx),
            "y_px": float(centroids[i, 1] * sy),
            "bbox_px": [x * sx, y * sy, bw * sx, bh * sy],
            "area_px": area * sx * sy,
            "fill": fill,
            "mean_signed_darkening": float(darkening[y:y+bh, x:x+bw][labels[y:y+bh, x:x+bw] == i].mean()),
        })
    return candidates


def temporal_frames(frames: Iterable[tuple[int, float, np.ndarray]]) -> Iterator[dict]:
    """Yield every frame, including explicit edge abstentions, in source order.

    Available time is the reader clock of frame i+5, never an estimated live
    wall time. Last-edge outputs have no available time because full context
    never arrives. First-edge abstentions are available immediately.
    """
    buffer = {}
    geometry = None
    previous_t = -math.inf
    decoded = 0
    for idx, t, frame in frames:
        if idx != decoded or not math.isfinite(t) or t <= previous_t:
            raise ValueError("temporal input needs consecutive frames and finite increasing clocks")
        decoded += 1
        previous_t = t
        height, width = frame.shape[:2]
        if geometry is None:
            geometry = (width, height)
        if geometry != (width, height):
            raise ValueError("temporal input changed frame geometry")
        scale = RECIPE["working_short_side"] / min(width, height)
        gray = cv2.cvtColor(cv2.resize(frame, (round(width * scale), round(height * scale))),
                            cv2.COLOR_BGR2GRAY)
        buffer[idx] = (t, gray)
        base = {"width": width, "height": height}
        if idx < 5:
            yield dict(base, frame=idx, observed_t=t, available_t=t, lookahead_delay_s=0.,
                       status="ABSTAIN_MISSING_PAST_CONTEXT", candidates=[])
        center = idx - 5
        if center >= 5:
            observed, current = buffer[center]
            background = np.median(np.stack([
                buffer[center + offset][1] for offset in RECIPE["background_offsets_frames"]
            ]), axis=0)
            yield dict(base, frame=center, observed_t=observed, available_t=t,
                       lookahead_delay_s=t-observed, status="REVIEW_ONLY",
                       candidates=_candidates(current, background, width, height))
        buffer.pop(idx - 11, None)
    # A short clip may already have emitted all of its frames as missing past.
    for idx in range(max(5, decoded - 5), decoded):
        yield dict(base, frame=idx, observed_t=buffer[idx][0], available_t=None,
                   lookahead_delay_s=None, status="ABSTAIN_MISSING_FUTURE_CONTEXT", candidates=[])


def temporal_report(video: Path) -> dict:
    """Bind a complete offline candidate bank to exact source bytes and recipe."""
    before = _sha256(video)
    with VideoReader(video) as reader:
        rows = list(temporal_frames(reader.frames()))
        info = reader.info.model_dump()
        span = reader.decoded_span
    if not rows or span is None:
        raise ValueError("could not decode any source frames")
    if _sha256(video) != before:
        raise ValueError("source bytes changed while decoding")
    recipe = dict(RECIPE)
    return {
        "schema": "temporal-source-candidates-v1",
        "purpose": "Offline source review only; candidates do not establish ball identity or events.",
        "source": {"path": str(video.resolve()), "sha256": before, "video_info": info,
                   **span.metadata()},
        "implementation_sha256": _sha256(Path(__file__)),
        "runtime": {"opencv": cv2.__version__, "numpy": np.__version__},
        "recipe": recipe,
        "recipe_sha256": hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest(),
        "coordinates": "Native display pixels after reader rotation; bbox [left, top, width, height].",
        "clock": "VideoReader epoch-normalized source PTS with its documented fallback. Available "
                 "time is i+5 source clock, not live wall time. No output for unavailable future context.",
        "inference_inputs": "Full source pixels only; no seeds, labels, ROI, pose or detector outputs.",
        "candidate_count": sum(len(row["candidates"]) for row in rows),
        "frames": rows,
    }
