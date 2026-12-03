"""Inspect first-step color candidates on consecutive native source frames."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2

from juggletrack.data.review import export_source_review
from juggletrack.detect.seed_track import _read_source_region, follow_seed
from juggletrack.pipeline.source_binding import sha256_file


def _matching_region(region, frame, gallery):
    if (
        any(region[key] != gallery[key] for key in ("source_sha256", "width", "height"))
        or region["frame_idx"] != frame["frame_idx"]
        or abs(region["source_pts_s"] - frame["source_pts_s"]) > 1e-6
        or abs(region["source_pts_offset_s"] - gallery["source_pts_offset_s"]) > 1e-6
    ):
        raise ValueError("region belongs to a different source, native frame or clock")
    left, top, right, bottom = region["box_px"]
    return [(left + right) / 2, (top + bottom) / 2]


def _three_frames(video, stage, start):
    gallery = export_source_review(video, stage / "source", frames=(start, start + 2), max_frames=3)
    frames = []
    images = []
    for frame in gallery["frames"]:
        image = cv2.imread(str(stage / "source" / frame["image"]), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (gallery["height"], gallery["width"]):
            raise ValueError("exported native frame missing or dimensions differ")
        images.append(image)
        frames.append(
            dict(
                frame_idx=frame["frame_idx"],
                t=frame["t"],
                source_pts_s=frame["source_pts_s"],
                image="source/" + frame["image"],
                frame_rgb_sha256=hashlib.sha256(image[:, :, ::-1].tobytes()).hexdigest(),
            )
        )
    return gallery, frames, images


def _seed_origin(region, frame, gallery):
    x, y = _matching_region(region, frame, gallery)
    left, top, right, bottom = region["box_px"]
    return SimpleNamespace(
        frame_idx=frame["frame_idx"], t=frame["t"],
        x=x / gallery["width"], y=y / gallery["height"],
        w=(right-left) / gallery["width"], h=(bottom-top) / gallery["height"],
    )


def _motion_report(video, regions, payloads, stage):
    first, seed = regions
    gallery, frames, images = _three_frames(video, stage, first["frame_idx"])
    prev_xy = _matching_region(first, frames[0], gallery)
    seed_xy = _matching_region(seed, frames[1], gallery)
    for row, region in zip(frames, regions):
        row["box_px"] = region["box_px"]
    dt_before = frames[1]["t"] - frames[0]["t"]
    dt_after = frames[2]["t"] - frames[1]["t"]
    if not 0 < dt_before <= 0.1 or dt_after <= 0:
        raise ValueError(
            "preceding marks require consecutive source times at most 0.1 seconds apart"
        )
    projected = (
        [b + (b - a) * dt_after / dt_before for a, b in zip(prev_xy, seed_xy)]
        if dt_after <= 0.1
        else None
    )
    origin = _seed_origin(seed, frames[1], gallery)
    # The original search supplies every candidate. History only changes the display order.
    result = follow_seed(
        ((f["frame_idx"], f["t"], image) for f, image in zip(frames[1:], images[1:])),
        origin,
        max_frames=2,
        include_candidate_boxes=True,
    )[1]
    candidates = []
    for rank, candidate in enumerate(result.get("candidates", []), start=1):
        candidates.append(
            dict(
                candidate,
                ordinary_rank=rank,
                ordinary_selected=rank == 1 and result["status"] == "observed",
                distance_to_projection_px=math.dist(candidate["center_px"], projected),
            )
        )
    candidates.sort(key=lambda c: (c["distance_to_projection_px"], c["ordinary_rank"]))
    return dict(
        schema_version=1,
        kind="seed_motion_candidate_review",
        source_sha256=gallery["source_sha256"],
        width=gallery["width"],
        height=gallery["height"],
        clock=gallery["clock"],
        timestamp_mode=gallery["timestamp_mode"],
        source_pts_offset_s=gallery["source_pts_offset_s"],
        previous_region_sha256=hashlib.sha256(payloads[0]).hexdigest(),
        seed_region_sha256=hashlib.sha256(payloads[1]).hexdigest(),
        frames=frames,
        projected_center_px=projected,
        tracker_status=result["status"],
        candidates=candidates,
    )


def export_seed_motion_review(
    video: Path, previous_region: Path, seed_region: Path, out: Path
) -> dict:
    """Publish a new gallery with native pixels, input bindings and restartable candidate boxes."""
    paths = (previous_region, seed_region)
    payloads = [path.read_bytes() for path in paths]
    regions = [_read_source_region(raw) for raw in payloads]
    if regions[0]["frame_idx"] + 1 != regions[1]["frame_idx"]:
        raise ValueError("mark the same ball on the frame immediately before the seed")
    return _publish_review(video, paths, payloads, regions, out, _motion_report, "seed_motion_review.html")


def _branch_report(video, regions, payloads, stage):
    seed, = regions
    gallery, frames, images = _three_frames(video, stage, seed["frame_idx"])
    origin = _seed_origin(seed, frames[0], gallery)
    frames[0]["box_px"] = seed["box_px"]
    source = [(f["frame_idx"], f["t"], image) for f, image in zip(frames, images)]
    # Every branch starts with the same fixed appearance. Only the first
    # component choice varies. The ordinary search supplies both sets of boxes.
    ordinary = follow_seed(source[:2], origin, max_frames=2, include_candidate_boxes=True)[1]
    branches = []
    for rank, first in enumerate(ordinary.get("candidates", []), 1):
        second = follow_seed(source, origin, max_frames=3, include_candidate_boxes=True,
                             _first_branch=rank)[2]
        branches.append(dict(
            ordinary_rank=rank, ordinary_selected=rank == 1 and ordinary["status"] == "observed",
            first=first, next_status=second["status"],
            next_candidates=second.get("candidates", []),
        ))
    return dict(
        schema_version=1, kind="seed_branch_review", source_sha256=gallery["source_sha256"],
        width=gallery["width"], height=gallery["height"], clock=gallery["clock"],
        timestamp_mode=gallery["timestamp_mode"], source_pts_offset_s=gallery["source_pts_offset_s"],
        seed_region_sha256=hashlib.sha256(payloads[0]).hexdigest(), frames=frames,
        lookahead_s=frames[2]["t"] - frames[1]["t"], tracker_status=ordinary["status"],
        branches=branches,
    )


def export_seed_branch_review(video: Path, seed_region: Path, out: Path) -> dict:
    """Compare the next native frame under each possible first component choice."""
    payload = seed_region.read_bytes()
    return _publish_review(video, (seed_region,), (payload,), (_read_source_region(payload),),
                           out, _branch_report, "seed_branch_review.html")


def _publish_review(video, paths, payloads, regions, out, make_report, template):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        with TemporaryDirectory(dir=out.parent, prefix=".seed-motion-") as tmp:
            stage = Path(tmp) / "gallery"
            stage.mkdir(mode=0o700)
            report = make_report(video, regions, payloads, stage)
            raw = json.dumps(report, indent=2, allow_nan=False) + "\n"
            (stage / "review.json").write_bytes(raw.encode("utf-8"))
            page = Path(__file__).with_name(template).read_text(encoding="utf-8")
            page = page.replace("<!--MOTION-REVIEW-->", raw.replace("<", r"\u003c"))
            page = page.replace(
                "<!--REVIEW-SHA-->", hashlib.sha256(raw.encode("utf-8")).hexdigest()
            )
            (stage / "index.html").write_text(page, encoding="utf-8")
            if sha256_file(video) != report["source_sha256"] or any(
                path.read_bytes() != original for path, original in zip(paths, payloads)
            ):
                raise ValueError("source or selected region changed during motion review")
            stage.replace(out)
    except BaseException:
        try:
            out.rmdir()  # Remove only the empty reservation.
        except OSError:
            pass
        raise
    return report
