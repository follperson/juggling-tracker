"""Import the Meschke Juggling Data Set into juggletrack's shapes.

Source corpus (mirrored under data/raw/meschke/): 159 CSVs, one row per video
FRAME, columns interleaved per-ball integer pixel coordinates (x1,y1,x2,y2,...).
The header row is inconsistent across files (sometimes a repeated
"x_position,y_position,..." label, sometimes a bare numeric index) so line 1 is
skipped unconditionally. Sentinel values -- an exact (0,0) pair or any negative
coordinate -- mean the ball wasn't visible in that frame and are dropped.

Two consumers of this same corpus:

- `load_meschke_trajectories`: the EVENT-EVAL ground-truth loader. Point labels
  (no box) become zero-size Detections, one trajectory per ball column-pair,
  ready to feed `analyze_detections` directly or compare against a detector's
  output.
- `export_meschke_source`: the TRAINING-DATA exporter. Real, human-labeled ball
  centers instead of model-generated boxes. The corpus only labels a point,
  sometimes one from a neighbouring frame, so `meschke_repair` first measures
  for each recording where its marks belong and how large its balls are.

Citation (required in any output manifest per the dataset's site):
"Citation: Stephen Meschke - Juggling Data Set - https://sites.google.com/view/jugglingdataset"
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from juggletrack.analyze import AnalyzeConfig, _events_from_arcs
from juggletrack.arcs.extract import extract_arcs
from juggletrack.data.dataset import meschke_recording_id
from juggletrack.data.meschke_repair import (
    UNUSABLE_RECORDINGS,
    fit_problem,
    frames_to_label,
    measure_marks,
    read_frames,
    repaired_boxes,
)
from juggletrack.types import Detection, SessionResult
from juggletrack.video.reader import VideoReader

CITATION = (
    "Citation: Stephen Meschke - Juggling Data Set - "
    "https://sites.google.com/view/jugglingdataset"
)
BALL_CATEGORY = {"id": 1, "name": "ball"}


def _read_csv_rows(csv_path: str | Path, *, require_frame_rows: bool = False) -> list[list[int]]:
    """Read a Meschke CSV, unconditionally skipping the inconsistent header line."""
    path = Path(csv_path)
    with path.open(newline="") as f:
        all_rows = list(csv.reader(f))
    data_rows = all_rows[1:]
    if require_frame_rows:
        columns = len(data_rows[0]) if data_rows else 0
        if not columns or columns % 2 or any(len(row) != columns for row in data_rows):
            raise ValueError("expected equal-width x,y pairs on every video frame")
    return [[int(round(float(v))) for v in row] for row in data_rows if row]


def _is_sentinel(px: int, py: int) -> bool:
    return (px == 0 and py == 0) or px < 0 or py < 0


def _marks_from_rows(rows: list[list[int]]) -> np.ndarray:
    """The marks as (frames, balls, 2) in pixels, NaN where a ball was not visible."""
    marks = np.array(rows, dtype=float).reshape(len(rows), -1, 2)
    marks[(marks == 0).all(axis=2) | (marks < 0).any(axis=2)] = np.nan
    return marks


def _trajectories_from_rows(
    rows: list[list[int]], *, fps: float, width: int, height: int,
) -> list[list[Detection]]:
    if not rows:
        return []
    n_cols = len(rows[0])
    if n_cols % 2 != 0:
        raise ValueError(f"expected an even number of x,y columns, got {n_cols}")
    n_balls = n_cols // 2

    trajectories: list[list[Detection]] = [[] for _ in range(n_balls)]
    for row_idx, row in enumerate(rows):
        for b in range(n_balls):
            px, py = row[2 * b], row[2 * b + 1]
            if _is_sentinel(px, py):
                continue
            trajectories[b].append(Detection(
                frame_idx=row_idx,
                t=row_idx / fps,
                x=px / width,
                y=py / height,
                w=0.0,
                h=0.0,
                confidence=1.0,
            ))
    return trajectories


def load_meschke_trajectories(
    csv_path: str | Path, *, fps: float, width: int, height: int,
) -> list[list[Detection]]:
    """Load one Detection trajectory per ball column-pair (event-eval ground truth).

    Skips sentinel points (exact (0,0) or negative coordinates = ball not
    visible that frame). frame_idx is the CSV row position (0-based); t is
    frame_idx / fps; x, y are normalized to [0, 1] by width/height. Boxes are
    zero (point labels only).
    """
    rows = _read_csv_rows(csv_path)
    return _trajectories_from_rows(rows, fps=fps, width=width, height=height)


def oracle_events(
    csv_path: str | Path,
    *,
    fps: float,
    width: int,
    height: int,
    config: AnalyzeConfig | None = None,
) -> SessionResult:
    """Per-ball 'oracle' SessionResult from Meschke ground-truth label trajectories.

    ``load_meschke_trajectories`` already returns one Detection list PER BALL
    (one column-pair each). The previous oracle script flattened all of them
    into a single cloud before calling ``analyze_detections`` -- feeding a
    dense, perfectly-labeled multi-ball cloud (balls tracked even while held)
    through the same global linker/EM that ``analyze_detections`` uses for
    noisy, identity-free detector output. That merged cloud poisons the
    linker with in-hand clusters and under-extracts real flights (turn-4
    bake-off: ss3_id_016 oracle counted 23 catches, ss441_id_013 counted 136,
    both far below what frame-audited evidence shows are real, caught
    flights).

    The fix: since each trajectory is already one ball's own points with no
    other ball's detections mixed in, there is no cross-ball linker ambiguity
    to resolve -- run ``extract_arcs`` on each ball's trajectory
    independently (a single-object time series can't be confused by another
    ball crossing through the same frame), then take the union of all balls'
    arcs (re-identified sequentially by ``t_start``) and hand that union to
    the same post-extraction tail ``analyze_detections`` uses
    (``_events_from_arcs``), so hand-line/throw/catch/run/drop logic is
    identical to the real pipeline -- only the arc-extraction stage differs.
    """
    cfg = config or AnalyzeConfig()
    trajectories = load_meschke_trajectories(csv_path, fps=fps, width=width, height=height)
    all_dets = [d for traj in trajectories for d in traj]
    if not all_dets:
        return SessionResult()

    per_ball_arcs = []
    for traj in trajectories:
        if not traj:
            continue
        per_ball_arcs.extend(extract_arcs(
            traj,
            g_range=cfg.g_range, resid_tol=cfg.resid_tol,
            min_points=cfg.min_points, min_duration=cfg.min_duration,
            link_max_dt=cfg.link_max_dt, link_max_dist=cfg.link_max_dist,
            em_iters=cfg.em_iters,
            static_cell=cfg.static_cell, static_max_span_s=cfg.static_max_span_s,
        ))

    union = sorted(per_ball_arcs, key=lambda a: a.t_start)
    union = [a.model_copy(update={"id": i}) for i, a in enumerate(union)]

    t_last = max(d.t for d in all_dets)
    result = _events_from_arcs(union, t_last, cfg)
    result.meta["n_detections"] = len(all_dets)
    return result


def export_meschke_source(
    csv_path: str | Path,
    video_path: str | Path,
    out_dir: str | Path,
    *,
    frame_stride: int = 5,
    max_frames: int = 120,
    seed: int = 0,
) -> dict:
    """Export a training-data COCO source dir from one Meschke CSV+video pair.

    Measures how the marks relate to the balls in the video, then takes every
    `frame_stride`-th frame that `frames_to_label` allows and `repaired_boxes` can
    label completely, at most `max_frames` of them (a seeded uniform subsample
    when there are more).
    Writes each frame's jpg, a canonical single-category ("ball", id 1) COCO
    annotations.json with one box per ball in sight, and a manifest.json that
    names the audited source `meschke` and the measured values.

    Raises ValueError, before it writes anything, if

    - the recording is one of `UNUSABLE_RECORDINGS`;
    - the CSV's row count and the video's frame count differ by more than 2
      (something is misaligned -- wrong pairing, a truncated download, etc). A
      difference of 2 or fewer is tolerated by truncating to the shorter of the
      two;
    - the measured values cannot be trusted, because too few balls were seen in
      flight or the repaired marks are still too far from the balls.
    """
    if Path(csv_path).stem in UNUSABLE_RECORDINGS:
        raise ValueError(f"{csv_path}: this recording shows balls that its marks leave out")
    rows = _read_csv_rows(csv_path, require_frame_rows=True)

    with VideoReader(video_path) as reader:
        info = reader.info
        diff = abs(len(rows) - info.frame_count)
        if diff > 2:
            raise ValueError(
                f"{csv_path}: row count {len(rows)} and video frame count "
                f"{info.frame_count} ({video_path}) differ by {diff} (> 2 tolerance)"
            )
        marks = _marks_from_rows(rows[:info.frame_count])
        fit = measure_marks(marks, reader)
        if problem := fit_problem(fit):
            raise ValueError(f"{csv_path}: cannot repair the marks: {problem}")

        boxes_by_frame = {}
        for idx in np.flatnonzero(frames_to_label(marks, fit.diameter)[::frame_stride]) * frame_stride:
            idx = int(idx)
            boxes = repaired_boxes(marks, fit, idx, width=info.width, height=info.height)
            if boxes:
                boxes_by_frame[idx] = boxes
        chosen = list(boxes_by_frame)
        if len(chosen) > max_frames:
            rng = np.random.default_rng(seed)
            chosen = sorted(rng.choice(chosen, size=max_frames, replace=False).tolist())

        out = Path(out_dir)
        (out / "images").mkdir(parents=True, exist_ok=True)
        images: list[dict] = []
        annotations: list[dict] = []
        for idx, frame in read_frames(reader, chosen):
            file_name = f"frame_{idx:06d}.jpg"
            cv2.imwrite(str(out / "images" / file_name), frame)
            image_id = len(images) + 1
            images.append({
                "id": image_id, "file_name": file_name,
                "width": info.width, "height": info.height,
            })
            for box in boxes_by_frame[idx]:
                annotations.append({
                    "id": len(annotations) + 1, "image_id": image_id,
                    "category_id": BALL_CATEGORY["id"],
                    "bbox": list(box),
                    "area": box[2] * box[3], "iscrowd": 0,
                })

        stats = {
            "n_images": len(images), "n_boxes": len(annotations),
            "fps": info.fps, "width": info.width, "height": info.height,
            "mark_fit": asdict(fit),
        }

    (out / "annotations.json").write_text(json.dumps({
        "images": images, "annotations": annotations,
        "categories": [BALL_CATEGORY],
    }, indent=2))
    (out / "manifest.json").write_text(json.dumps({
        "citation": CITATION,
        "training_source": "meschke",
        "source_csv": str(csv_path),
        "source_video": str(video_path),
        "recording_id": meschke_recording_id(video_path),
        **stats,
    }, indent=2))
    return stats
