"""Opt-in native video pose diagnostic for one frozen source-review ball identity.

Example: PYTHONPATH=src python scripts/diagnose_wrist_attachment.py \
  --video original.mp4 --gallery flight.gallery.json --review flight.review.json --weights yolo11n-pose.pt \
  --out /private/results/wrist.json

Requires a frozen focal-flight review with source_sha256, width, height,
receiving_hand and frames containing frame_idx, t and optional normalized
center. It never creates or edits catch reports. Missing/ambiguous people,
wrists and centers produce unknown windows. Anatomical wrist identity is
fixed from the first supported frame, using the review's screen-side label.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from juggletrack.data.review import _source_frame_pts
from juggletrack.eval.focal_track import _checked_review
from juggletrack.eval.wrist_attachment import WristBallSample, wrist_attachment


def diagnose(video: Path, gallery_path: Path, review_path: Path, weights: Path, imgsz: int) -> dict:
    _, checked_review, provenance = _checked_review(gallery_path, review_path)
    review = checked_review.model_dump()
    with video.open("rb") as source_file:
        digest = hashlib.file_digest(source_file, "sha256").hexdigest()
    if review.get("source_sha256") != digest:
        raise ValueError("Review/source hash mismatch")
    if review.get("receiving_hand") not in ("screen_left", "screen_right"):
        raise ValueError("A frozen source hand identity is required")
    frames = {f["frame_idx"]: f for f in review["frames"]}
    if len(frames) != len(review["frames"]) or not frames:
        raise ValueError("Review needs unique source frame indices")
    if review.get("clock") != "session_seconds_zero_at_first_source_pts":
        raise ValueError("Review needs source presentation timestamps")
    source_pts = _source_frame_pts(video)
    for i, f in frames.items():
        if (
            i >= len(source_pts)
            or abs(f["source_pts_s"] - source_pts[i]) > 1e-6
            or abs(f["t"] - (source_pts[i] - source_pts[0])) > 1e-6
        ):
            raise ValueError(f"Review PTS differs from original source at frame {i}")
    width, height = review["width"], review["height"]
    model = YOLO(str(weights))
    cap = cv2.VideoCapture(str(video))
    wrist_index = None
    rows, windows, samples = [], [], []
    i = 0
    try:
        while i <= max(frames):
            ok, image = cap.read()
            if not ok:
                raise ValueError("Source ended before the last reviewed frame")
            if i not in frames:
                i += 1
                continue
            if image.shape[:2] != (height, width):
                raise ValueError("Review/native raster mismatch")
            f = frames[i]
            prediction = model.predict(image, imgsz=imgsz, device="cpu", verbose=False)[0]
            if prediction.keypoints is None:
                raise ValueError("Weights must provide image pose keypoints")
            boxes = prediction.boxes.xyxy.cpu().numpy()
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            order = np.argsort(areas)[::-1]
            row = dict(frame_idx=i, t=f["t"], state="unknown")
            sample = None
            if len(order) and (len(order) == 1 or areas[order[1]] < 0.5 * areas[order[0]]):
                k = prediction.keypoints.data[order[0]].cpu().numpy()
                if wrist_index is None and min(k[9, 2], k[10, 2]) >= 0.5:
                    left = k[9, 0] < k[10, 0]
                    wrist_index = 9 if left == (review["receiving_hand"] == "screen_left") else 10
                if wrist_index is not None and f.get("center") is not None:
                    center = f["center"]
                    b = (center["x"] * width, center["y"] * height)
                    w, e = k[wrist_index], k[wrist_index - 2]
                    sample = WristBallSample(
                        f["t"], b, tuple(w[:2]), tuple(e[:2]), float(w[2]), float(e[2])
                    )
                    row.update(
                        ball_px=b,
                        wrist_px=w[:2].tolist(),
                        elbow_px=e[:2].tolist(),
                        pose_confidence=[float(w[2]), float(e[2])],
                    )
            rows.append(row)
            samples.append(sample)
            if len(samples) >= 3:
                current = samples[-3:]
                score = (
                    wrist_attachment(current, min(width, height))
                    if all(current)
                    else {"state": "unknown", "reason": "missing_or_ambiguous_image_support"}
                )
                windows.append(dict(frames=[r["frame_idx"] for r in rows[-3:]], **score))
            i += 1
    finally:
        cap.release()
    return dict(
        kind="opt_in_wrist_attachment_diagnostic",
        source_sha256=digest,
        review_sha256=hashlib.sha256(review_path.read_bytes()).hexdigest(),
        provenance_sha256={str(path): digest for path, digest in provenance.items()},
        timestamp_mode="ffprobe_frame_pts_no_fallback",
        model_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        imgsz=imgsz,
        wrist_index=wrist_index,
        rows=rows,
        windows=windows,
        limitation="Requires supplied ball/hand identity; evidence is not catch classification",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["video", "gallery", "review", "weights", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite output: {args.out}")
    result = diagnose(args.video, args.gallery, args.review, args.weights, args.imgsz)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
