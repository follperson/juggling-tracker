"""Moving prop proposals from source-reviewed examples of its appearance."""
from __future__ import annotations

import math
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from juggletrack.data.review import _source_frame_pts
from juggletrack.eval.focal_track import _checked_review
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.types import Detection
from juggletrack.video.reader import VideoReader


def _small(image):
    h, w = image.shape[:2]
    if min(h, w) < 12:
        raise ValueError("source is too small to resolve a template")
    return cv2.resize(image, (w // 4, h // 4), interpolation=cv2.INTER_AREA)


def _features(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    light = lab[:, :, 0]
    light -= cv2.GaussianBlur(light, (0, 0), 3)
    return lab


def enroll_review_templates(video: Path, galleries: list[Path], reviews: list[Path],
                            radius_px: float) -> tuple[list[np.ndarray], float]:
    if not galleries or len(galleries) != len(reviews):
        raise ValueError("pair each --gallery with one --review, in the same order")
    if not math.isfinite(radius_px) or radius_px <= 0:
        raise ValueError("enrollment radius must be positive and finite")
    source_digest = sha256_file(video)
    times = _source_frame_pts(video)
    examples = defaultdict(list)
    with VideoReader(video) as reader:
        w, h = reader.info.width, reader.info.height
        radius = round(radius_px / 4)
        if radius < 2 or 2 * radius + 1 > min(w, h) // 4:
            raise ValueError("radius must resolve the enrolled ball at quarter scale")
        for gallery, labels in zip(galleries, reviews, strict=True):
            _, review, _ = _checked_review(gallery, labels)
            if (review.source_sha256, review.width, review.height) != (source_digest, w, h):
                raise ValueError("review source or raster differs from enrollment video")
            marks = [f for f in review.frames if f.state == "airborne"]
            if len(marks) < 3:
                raise ValueError("each review needs at least three definite airborne centers")
            for f in (marks[0], marks[len(marks)//2], marks[-1]):
                if (f.frame_idx >= len(times) or abs(f.source_pts_s - times[f.frame_idx]) > 1e-6
                        or abs(f.t - (times[f.frame_idx] - times[0])) > 1e-6):
                    raise ValueError("enrollment mark differs from the source frame clock")
                examples[f.frame_idx].append(f.center)
        bank = []
        last = max(examples)
        for idx, _, image in reader.frames():
            if idx in examples:
                features = _features(_small(image))
                height, width = features.shape[:2]
                for point in examples[idx]:
                    x, y = round(point.x * width), round(point.y * height)
                    if min(x, y) < radius or x + radius >= width or y + radius >= height:
                        raise ValueError(f"ball crop at frame {idx} crosses the image edge")
                    patch = features[y-radius:y+radius+1, x-radius:x+radius+1].copy()
                    if not np.any(np.ptp(patch, axis=(0, 1))):
                        raise ValueError(f"flat color patch at frame {idx} cannot locate a prop")
                    bank.append(patch)
            if idx == last:
                break
    if len(bank) != 3 * len(reviews):
        raise ValueError("source ended before all enrollment frames could be decoded")
    return bank, radius_px / min(w, h)


def template_proposals(frames, bank: list[np.ndarray], radius_fraction: float):
    """Match color and local contrast, retaining moving peaks on the middle frame."""
    history = deque(maxlen=3)
    templates = []
    for idx, t, image in frames:
        small = _small(image)
        h, w = small.shape[:2]
        if not templates:
            radius = radius_fraction * min(w, h)
            for factor in (.8, 1., 1.2):
                a = max(2, round(factor * radius))
                size = 2 * a + 1
                if size > min(w, h):
                    raise ValueError("projected template exceeds target image dimensions")
                templates.extend((a, cv2.resize(patch, (size, size))) for patch in bank)
        history.append((idx, t, small, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)))
        if len(history) < 3:
            continue
        before, (frame, pts, middle, gray), after = history
        features = _features(middle)
        response = np.full((h, w), -1., dtype=np.float32)
        for a, patch in templates:
            score = cv2.matchTemplate(features, patch, cv2.TM_CCOEFF_NORMED)
            inner = response[a:-a, a:-a]
            np.maximum(inner, score, out=inner)
        window = (max(3, 2 * round(radius) + 1),) * 2
        for neighbor in (before, after):
            change = cv2.absdiff(gray, neighbor[3]).astype(np.float32)
            response[cv2.blur(change, window) <= 6] = -1
        for _ in range(6):
            _, score, _, (x, y) = cv2.minMaxLoc(response)
            if score < .60:
                break
            yield Detection(frame_idx=frame, t=pts, x=(x+.5)/w, y=(y+.5)/h,
                            w=2*radius/w, h=2*radius/h, confidence=score)
            cv2.circle(response, (x, y), max(1, round(radius)), -1, cv2.FILLED)
