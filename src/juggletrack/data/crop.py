"""Action-ROI cropping for training-data export.

Portrait 1080x1920 footage has ~15-19px balls; at YOLO's 640 input the long
side shrinks 3x, pushing balls below reliable detection/learning resolution.
This crops each dataset image to a square around the labeled action (the
union of its ball boxes) so balls keep native pixel resolution — the win is
the ball's size RELATIVE to the training image, not its absolute pixel size
(spec §4's ROI-cropping principle, applied to the training-data export
instead of runtime detection).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from juggletrack.data.dataset import (
    autolabel_frame_index,
    new_motion_review,
    pending_review_frames,
    source_recording_id,
)

MIN_EXPANSION_PX = 64.0
JITTER_FRACTION = 0.15


def _union_rect(boxes: list[list[float]]) -> tuple[float, float, float, float]:
    x_min = min(b[0] for b in boxes)
    y_min = min(b[1] for b in boxes)
    x_max = max(b[0] + b[2] for b in boxes)
    y_max = max(b[1] + b[3] for b in boxes)
    return x_min, y_min, x_max, y_max


def _max_coverage_offset(
    box_los: list[float], box_his: list[float], side: int, img_dim: int,
) -> float:
    """Best-effort fallback for when the full union can't fit in `side`:
    pick the offset (within image bounds) that keeps the most per-axis box
    extents fully inside the [offset, offset+side] window. Candidates are
    each box's natural window edges — the optimal window boundary always
    aligns with some box's edge, so this is exhaustive, not heuristic."""
    lo_bound, hi_bound = 0.0, float(img_dim - side)
    candidates = sorted({
        min(max(v, lo_bound), hi_bound)
        for lo, hi in zip(box_los, box_his)
        for v in (lo, hi - side)
    })
    best_off, best_count = lo_bound, -1
    for off in candidates:
        count = sum(
            1 for lo, hi in zip(box_los, box_his)
            if lo >= off - 1e-6 and hi <= off + side + 1e-6
        )
        if count > best_count:
            best_off, best_count = off, count
    return best_off


def _axis_position(
    center: float, side: int, img_dim: int,
    union_lo: float, union_hi: float,
    box_los: list[float], box_his: list[float],
    jitter: float,
) -> float:
    """Position a `side`-length window on this axis.

    Normal case: clamp a jittered, ex-rect-centered window so it stays within
    the image and still fully contains the union rect on this axis. When the
    union (boxes spread across more of the frame than `side` allows — real
    on portrait footage with a wide vertical throw range) can't fit even
    without jitter, fall back to the offset that keeps the most boxes inside;
    downstream clipping keeps any visible portion of the other boxes.
    """
    lo = max(0.0, union_hi - side)
    hi = min(float(img_dim - side), union_lo)
    if lo > hi + 1e-6:
        return _max_coverage_offset(box_los, box_his, side, img_dim)
    base = min(max(center - side / 2.0, lo), hi)
    return min(max(base + jitter, lo), hi)


def _positive_crop_rect(
    boxes: list[list[float]], img_w: int, img_h: int,
    crop: int, margin: float, rng: np.random.Generator,
) -> tuple[int, int, int]:
    x_min, y_min, x_max, y_max = _union_rect(boxes)
    union_w, union_h = x_max - x_min, y_max - y_min
    expansion = max(margin * max(union_w, union_h), MIN_EXPANSION_PX)
    ex_x_min, ex_x_max = x_min - expansion, x_max + expansion
    ex_y_min, ex_y_max = y_min - expansion, y_max + expansion

    side_f = max(crop, ex_x_max - ex_x_min, ex_y_max - ex_y_min)
    side_f = min(side_f, min(img_w, img_h))
    side = int(math.floor(side_f))

    cx = (ex_x_min + ex_x_max) / 2.0
    cy = (ex_y_min + ex_y_max) / 2.0
    jitter_max = JITTER_FRACTION * crop
    dx = rng.uniform(-jitter_max, jitter_max)
    dy = rng.uniform(-jitter_max, jitter_max)

    box_x_los = [b[0] for b in boxes]
    box_x_his = [b[0] + b[2] for b in boxes]
    box_y_los = [b[1] for b in boxes]
    box_y_his = [b[1] + b[3] for b in boxes]

    x = _axis_position(cx, side, img_w, x_min, x_max, box_x_los, box_x_his, dx)
    y = _axis_position(cy, side, img_h, y_min, y_max, box_y_los, box_y_his, dy)

    # final integer-rounding safety clamp (side/positions must stay in bounds)
    x_i = min(max(int(round(x)), 0), img_w - side)
    y_i = min(max(int(round(y)), 0), img_h - side)
    return x_i, y_i, side


def _negative_crop_rect(img_w: int, img_h: int, crop: int) -> tuple[int, int, int]:
    side = int(min(crop, min(img_w, img_h)))
    x = (img_w - side) // 2
    y = (img_h - side) // 2
    return x, y, side


def crop_coco_source(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    crop: int = 640,
    margin: float = 0.35,
    seed: int = 0,
) -> dict:
    """Crop into an empty directory and carry auto-label review flags forward."""
    src = Path(src_dir)
    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"use an empty output directory: {out} already contains data")

    manifest_path = src / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    recording_id = source_recording_id(src, manifest=manifest)
    coco = json.loads((src / "annotations.json").read_text())
    motion_id = coco.get("motion_review_id")
    auto_labeled = motion_id is not None or (src / "review_manifest.json").exists()
    pending = set(pending_review_frames(src, coco["images"], motion_review_id=motion_id))
    (out / "images").mkdir(parents=True, exist_ok=True)
    anns_by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    rng = np.random.default_rng(seed)

    out_images: list[dict] = []
    out_annotations: list[dict] = []
    next_ann_id = 1
    ball_px_before: list[float] = []
    ball_px_after: list[float] = []
    ball_rel_before: list[float] = []
    ball_rel_after: list[float] = []
    crop_sides: list[int] = []
    n_boxes_dropped_oob = 0

    for im in coco["images"]:
        img_w, img_h = im["width"], im["height"]
        img_path = src / "images" / im["file_name"]
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"cannot read image {img_path}")
        anns = anns_by_image.get(im["id"], [])

        if anns:
            boxes = [a["bbox"] for a in anns]
            x, y, side = _positive_crop_rect(boxes, img_w, img_h, crop, margin, rng)
        else:
            x, y, side = _negative_crop_rect(img_w, img_h, crop)

        cropped = img[y:y + side, x:x + side]
        assert cropped.shape[0] == side and cropped.shape[1] == side, (
            "crop fell outside image bounds"
        )
        destination = out / "images" / im["file_name"]
        if not cv2.imwrite(str(destination), cropped):
            raise ValueError(f"cannot write image {destination}")

        out_images.append({
            "id": im["id"], "file_name": im["file_name"],
            "width": side, "height": side,
        })
        crop_sides.append(side)

        for a in anns:
            bx, by, bw, bh = a["bbox"]
            # The square can cut through a ball when the whole action
            # cannot fit, or when a fractional crop origin rounds to pixels.
            left, top = max(bx, x), max(by, y)
            right, bottom = min(bx + bw, x + side), min(by + bh, y + side)
            if right <= left or bottom <= top:
                n_boxes_dropped_oob += 1
                continue
            clipped_x = left > bx or right < bx + bw
            clipped_y = top > by or bottom < by + bh
            if auto_labeled and (clipped_x or clipped_y):
                # Even a previously unflagged prediction can be background.
                pending.add(autolabel_frame_index(im["file_name"]))
            width = right - left if clipped_x else bw
            height = bottom - top if clipped_y else bh
            out_annotations.append({
                "id": next_ann_id,
                "image_id": im["id"],
                "category_id": a["category_id"],
                "bbox": [left - x, top - y, width, height],
                "area": width * height,
                "iscrowd": a.get("iscrowd", 0),
            })
            next_ann_id += 1
            ball_px_before.append(bw)
            ball_px_after.append(width)
            # "before" = relative to the full frame as YOLO actually sees it
            # pre-crop: letterboxing scales the LONGER side down to imgsz, so
            # the long side (not the width) is the right divisor for
            # portrait frames. "after" = relative to the (square) crop side.
            ball_rel_before.append(bw / max(img_w, img_h))
            ball_rel_after.append(width / side)

    # Write the review queue before making the crop available for assembly.
    # Recrops need the frame numbers, not the private source video path.
    review = new_motion_review() if motion_id is not None else {}
    if auto_labeled:
        (out / "review_manifest.json").write_text(json.dumps({
            "review_frames": sorted(pending),
            **review,
        }, indent=2))

    (out / "manifest.json").write_text(json.dumps({
        **{key: manifest[key]
           for key in ("citation", "source_video", "source_csv", "training_source", "test")
           if key in manifest},
        "recording_id": recording_id,
    }, indent=2))

    (out / "annotations.json").write_text(json.dumps({
        "images": out_images,
        "annotations": out_annotations,
        "categories": coco["categories"],
        **review,
    }))

    def median(xs: list[float]) -> float:
        return float(np.median(xs)) if xs else 0.0

    return {
        "n_images": len(out_images),
        "n_boxes": len(out_annotations),
        "median_ball_px_before": median(ball_px_before),
        "median_ball_px_after": median(ball_px_after),
        "median_crop_px": median(crop_sides),
        "median_ball_rel_before": median(ball_rel_before),
        "median_ball_rel_after": median(ball_rel_after),
        "n_boxes_dropped_oob": n_boxes_dropped_oob,
    }
