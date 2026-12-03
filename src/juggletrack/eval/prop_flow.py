"""Evaluate one step of sparse optical flow using independently reviewed native pixels."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from juggletrack.eval.prop_masks import _LABELS, _read_pixel_review

_MAX_ROUND_TRIP_PX = 1.5
_MIN_PAIRED = 3
_CORNER_OPTIONS = dict(maxCorners=64, qualityLevel=0.01, minDistance=3, blockSize=5)
_FLOW_OPTIONS = dict(
    winSize=(21, 21),
    maxLevel=3,
    minEigThreshold=1e-4,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)


def _dest_label(labels, xy):
    x, y = np.floor(xy + 0.5).astype(int)
    value = labels[y, x]
    return _LABELS[value - 1] if value else "unmarked"


def _in_view(points, shape):
    height, width = shape
    return (
        (points[:, 0] >= 0)
        & (points[:, 0] <= width - 1)
        & (points[:, 1] >= 0)
        & (points[:, 1] <= height - 1)
    )


def _propagate(first, second, points):
    """Validate forward motion by tracking its destination back to the source."""
    endpoints, ok, _ = cv2.calcOpticalFlowPyrLK(first, second, points, None, **_FLOW_OPTIONS)
    starts = points.reshape(-1, 2)
    records = [
        dict(start_px=xy.tolist(), status="forward_failed", end_px=None, round_trip_error_px=None)
        for xy in starts
    ]
    if endpoints is None:
        return records
    ends = endpoints.reshape(-1, 2)
    forward = ok.ravel().astype(bool) & np.isfinite(ends).all(axis=1)
    in_view = _in_view(ends, second.shape)
    for i in np.flatnonzero(forward & ~in_view):
        records[i]["status"] = "outside_frame"
    indices = np.flatnonzero(forward & in_view)
    if not indices.size:
        return records
    restored, backward_ok, _ = cv2.calcOpticalFlowPyrLK(
        second, first, endpoints[indices], None, **_FLOW_OPTIONS
    )
    for j, i in enumerate(indices):
        row = records[i]
        row["status"] = "backward_failed"
        if restored is None or not backward_ok[j, 0] or not np.isfinite(restored[j]).all():
            continue
        back = restored[j, 0]
        error = float(np.linalg.norm(back - starts[i]))
        row["round_trip_error_px"] = error
        if not _in_view(back[None, :], first.shape)[0] or error > _MAX_ROUND_TRIP_PX:
            row["status"] = "round_trip_rejected"
            continue
        row.update(status="accepted", end_px=ends[i].tolist())
    return records


def _score_class(name, source, destination, first, second, dest_visibility):
    mask = (source == _LABELS.index(name) + 1).astype(np.uint8)
    corners = cv2.goodFeaturesToTrack(first, mask=mask, **_CORNER_OPTIONS)
    rows = [] if corners is None else _propagate(first, second, corners)
    flow = Counter()
    stationary = Counter()
    displacements = []
    rejected = Counter()
    for row in rows:
        start = np.asarray(row["start_px"])
        still = _dest_label(destination, start)
        row["stationary_label"] = still
        stationary[still] += 1
        end = row["end_px"]
        row["endpoint_label"] = None
        if end is None:
            rejected[row["status"]] += 1
            continue
        label = _dest_label(destination, np.asarray(end))
        row["endpoint_label"] = label
        flow[label] += 1
        if label == name:
            displacements.append(np.asarray(end) - start)
    median = (
        np.median(displacements, axis=0).tolist() if len(displacements) >= _MIN_PAIRED else None
    )
    absence = name == "target" and dest_visibility == "absent"
    return dict(
        marked_source_px=int(mask.sum()),
        sampled=len(rows),
        accepted=sum(flow.values()),
        rejections=dict(rejected),
        flow_destinations=dict(flow),
        stationary_destinations=dict(stationary),
        false_on_absent_frame=dict(flow=sum(flow.values()), stationary=len(rows))
        if absence
        else None,
        same_label_endpoints=len(displacements),
        same_label_median_delta_px=median,
        features=rows,
    )


def score_prop_flow(
    manifest: Path, first_review: Path, next_review: Path, *, video: Path | None = None
) -> dict:
    """One source-only feature selection, two motion estimates, and the same destination labels."""
    before, before_sha, a, manifest_sha, first, start_labels = _read_pixel_review(
        manifest, first_review
    )
    after, after_sha, b, second_manifest_sha, second, end_labels = _read_pixel_review(
        manifest, next_review
    )
    if (
        manifest_sha != second_manifest_sha
        or a.focal_id != b.focal_id
        or b.frame_idx != a.frame_idx + 1
        or b.source_pts_s <= a.source_pts_s
    ):
        raise ValueError(
            "need consecutive frames of the same focal ball and source in increasing PTS order"
        )
    if video is not None:
        from juggletrack.data.verify_pixel_frames import verify_pixel_frames

        verify_pixel_frames(
            video,
            source_sha256=a.source_sha256,
            frames=[(a.frame_idx, a.source_pts_s, first), (b.frame_idx, b.source_pts_s, second)],
        )
    first = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    second = cv2.cvtColor(second, cv2.COLOR_BGR2GRAY)
    scores = {
        name: _score_class(name, start_labels, end_labels, first, second, after.visibility)
        for name in ("target", "hand")
    }
    target = scores["target"]["same_label_median_delta_px"]
    hand = scores["hand"]["same_label_median_delta_px"]
    relative = None
    if target is not None and hand is not None:
        delta = np.asarray(target) - hand
        relative = dict(
            dx_px=float(delta[0]), dy_px=float(delta[1]), distance_px=float(np.linalg.norm(delta))
        )
    return dict(
        schema_version=1,
        kind="reviewed_prop_feature_flow",
        original_video_verified=video is not None,
        manifest_sha256=manifest_sha,
        source_sha256=a.source_sha256,
        focal_id=a.focal_id,
        width=a.width,
        height=a.height,
        frames=[
            dict(
                frame_idx=frame.frame_idx,
                source_pts_s=frame.source_pts_s,
                frame_png_sha256=frame.frame_png_sha256,
                review_sha256=review_sha,
                review_method=review.review_method,
                visibility=review.visibility,
            )
            for frame, review_sha, review in [(a, before_sha, before), (b, after_sha, after)]
        ],
        elapsed_s=b.source_pts_s - a.source_pts_s,
        opencv_version=cv2.__version__,
        corner_options=_CORNER_OPTIONS,
        flow_options=_FLOW_OPTIONS,
        max_round_trip_px=_MAX_ROUND_TRIP_PX,
        min_same_label_endpoints=_MIN_PAIRED,
        classes=scores,
        target_minus_hand=relative,
    )
