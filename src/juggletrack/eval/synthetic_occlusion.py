"""Paired rendered-occlusion identity probe (not a real-video accuracy metric).

Run ``python -m juggletrack.eval.synthetic_occlusion --help``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from juggletrack.data.review import _source_frame_pts
from juggletrack.eval.focal_track import _Tracks
from juggletrack.eval.reviewed_centers import same_frame_time
from juggletrack.pipeline.source_binding import sha256_file


def _load_scene(path):
    manifest = json.loads((path / "manifest.json").read_text())
    annotations = json.loads((path / "annotations.json").read_text())
    cfg = manifest["config"]
    if not manifest.get("synthetic") or cfg.get("motion_blur"):
        raise ValueError("require synthetic instantaneous-exposure scenes")
    video = path / "scene.mp4"
    if sha256_file(video) != manifest.get("video_sha256"):
        raise ValueError("scene video digest differs from manifest")
    pts = _source_frame_pts(video)
    images = annotations["images"]
    if len(pts) != cfg["frames"] or len(images) != len(pts):
        raise ValueError("scene frame count differs from source PTS")
    by_frame = defaultdict(dict)
    for a in annotations["annotations"]:
        key = a["image_id"] - 1
        if a["instance_id"] in by_frame[key]:
            raise ValueError("duplicate physical instance on frame")
        by_frame[key][a["instance_id"]] = a
    masks = []
    for i, image in enumerate(images):
        if image["frame_idx"] != i or not same_frame_time(image["t"], pts[i] - pts[0]):
            raise ValueError("annotation timestamp differs from source PTS")
        mask = cv2.imread(str(path / image["mask_file"]), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.shape != (cfg["height"], cfg["width"]):
            raise ValueError("missing or invalid instance mask")
        masks.append(mask)
        ids, counts = np.unique(mask, return_counts=True)
        areas = {int(k): int(v) for k, v in zip(ids, counts) if k}
        if areas != {k: a["area"] for k, a in by_frame[i].items()}:
            raise ValueError("annotation visibility differs from raster instance mask")
    return manifest, by_frame, pts, masks


def score_synthetic_occlusion(clean: Path, occluded: Path, tracks: Path, *, radius_px=3.) -> dict:
    """Freeze the pre-gap ID; never choose a fresh identity after the gap.

    Only complete raster disappearance bounded by full, unambiguous discs is
    eligible. Partial pixels around the hidden run are withheld too. Physical
    centers come from the unoccluded paired scene, never a hidden detector box.
    Every other visible ball remains in the identity competition.
    """
    if not math.isfinite(radius_px) or radius_px <= 0:
        raise ValueError("radius must be finite and positive")
    clean, occluded, tracks = Path(clean), Path(occluded), Path(tracks)
    base, truth, base_pts, clean_masks = _load_scene(clean)
    masked, visible, pts, rendered_masks = _load_scene(occluded)
    cfg = masked["config"]
    def paired(m):
        return {k: v for k, v in m.items()
                if k not in {"config", "n_boxes", "video_sha256"}}
    base_cfg, masked_cfg = dict(base["config"]), dict(cfg)
    if base_cfg.pop("occluder") is not None or masked_cfg.pop("occluder") is None:
        raise ValueError("require unoccluded clean scene and rendered rectangle scene")
    if base_cfg != masked_cfg or paired(base) != paired(masked) or base_pts != pts:
        raise ValueError("scenes must differ only in rendered occluder")
    x0, y0, x1, y1 = cfg["occluder"]
    left, top, right, bottom = (round(x0*cfg["width"]), round(y0*cfg["height"]),
                                round(x1*cfg["width"]), round(y1*cfg["height"]))
    for i in range(len(pts)):
        expected = clean_masks[i].copy()
        expected[top:bottom, left:right] = 0
        if not np.array_equal(expected, rendered_masks[i]):
            raise ValueError("paired raster masks differ beyond rendered rectangle")
        for ball, mark in visible[i].items():
            original = truth[i].get(ball)
            if (original is None or original["projected_center"] != mark["projected_center"]
                    or mark["area"] > original["area"]):
                raise ValueError("rendered labels disagree with paired physical identities")
    raw_tracks = tracks.read_bytes()
    export = _Tracks.model_validate_json(raw_tracks)
    source = export.meta.source_video
    if source is None or (source.source_sha256, source.width, source.height, source.clock) != (
        masked["video_sha256"], cfg["width"], cfg["height"],
        "session_seconds_zero_at_first_source_pts",
    ):
        raise ValueError("tracks must bind to the occluded scene video and clock")
    observed = defaultdict(dict)
    for point in export.points:
        if point.frame_idx >= len(pts) or not same_frame_time(point.t, pts[point.frame_idx] - pts[0]):
            raise ValueError("track timestamp differs from original source PTS")
        if point.track_id in observed[point.frame_idx]:
            raise ValueError("duplicate track ID on frame")
        observed[point.frame_idx][point.track_id] = point
    radius = cfg["radius"]
    yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
    full_area = int(np.count_nonzero(xx**2 + yy**2 <= radius**2))

    def distance(point, mark):
        x, y = mark["projected_center"]
        return math.hypot(point.x * cfg["width"] - x, point.y * cfg["height"] - y)

    def frame_record(i):
        return dict(frame_idx=i, source_pts_s=pts[i], t=pts[i] - pts[0])

    rows = []
    balls = sorted({ball for frame in truth.values() for ball in frame})
    for ball in balls:
        degraded = [i for i in range(len(pts)) if ball in truth[i]
                    and visible[i].get(ball, {}).get("area", 0) < truth[i][ball]["area"]]
        runs = []
        for i in degraded:
            if not runs or i != runs[-1][-1] + 1:
                runs.append([])
            runs[-1].append(i)
        for run in runs:
            hidden = [i for i in run if ball not in visible[i]]
            row = dict(ball_id=ball, first_affected=frame_record(run[0]),
                       last_affected=frame_record(run[-1]), hidden_frames=hidden,
                       withheld_frames=run, status="excluded", exclusion=None)
            rows.append(row)
            pre, post = run[0]-1, run[-1]+1
            # Extend past adjacent prop overlap to definite full-disc anchors.
            # Never skip a new rectangle-degraded run or more than 0.2 seconds.
            while (pre >= 0 and run[0]-pre < cfg["fps"]*.2
                   and visible[pre].get(ball, {}).get("area") != full_area
                   and pre not in degraded):
                pre -= 1
            while (post < len(pts) and post-run[-1] < cfg["fps"]*.2
                   and visible[post].get(ball, {}).get("area") != full_area
                   and post not in degraded):
                post += 1
            if not hidden:
                row["exclusion"] = "partial_only"
                continue
            if pre < 0 or post >= len(pts):
                row["exclusion"] = "unbounded_interval"
                continue
            row["withheld_frames"] = list(range(pre+1, post))
            row.update(pre=frame_record(pre), post=frame_record(post),
                       elapsed_s=pts[post]-pts[pre])
            if any(ball not in truth[i] for i in range(pre, post+1)):
                row["exclusion"] = "clean_target_hidden_in_paired_scene"
                continue
            if any(visible[i].get(ball, {}).get("area") != full_area for i in (pre, post)):
                row["exclusion"] = "boundary_not_full_disc"
                continue
            crowded = False
            for i in (pre, post):
                x, y = truth[i][ball]["projected_center"]
                crowded |= any(math.hypot(x-a["projected_center"][0], y-a["projected_center"][1])
                               <= 2*radius_px for b, a in truth[i].items() if b != ball)
            if crowded:
                row["exclusion"] = "competing_physical_centers_at_boundary"
                continue
            pre_ids = [k for k, p in observed[pre].items() if distance(p, truth[pre][ball]) <= radius_px]
            row.update(exclusion=None, pre_track_ids=pre_ids,
                       post_target_track_ids=[k for k, p in observed[post].items()
                                              if distance(p, truth[post][ball]) <= radius_px])
            if len(pre_ids) != 1:
                row["status"] = "unseeded" if not pre_ids else "ambiguous_seed"
                continue
            fixed_id = pre_ids[0]
            point = observed[post].get(fixed_id)
            row["fixed_track_id"] = fixed_id
            row["post_fixed_ball_ids"] = ([] if point is None else
                [b for b, a in truth[post].items() if distance(point, a) <= radius_px])
            row["status"] = ("same_ball" if row["post_fixed_ball_ids"] == [ball] else
                             "identity_switch" if row["post_fixed_ball_ids"] else
                             "missing_fixed_id" if point is None else "outside_all_centers")
    counts = Counter(r["status"] for r in rows)
    return dict(schema_version=1, metric="paired_rendered_occlusion_identity",
                gap_origin="rendered_rectangle_mask_not_artificial_detection_removal",
                boundary_policy="last_full_disc_before_and_first_full_disc_after_degradation",
                timestamp_mode="ffprobe_frame_pts_no_fallback", radius_px=radius_px,
                source_sha256=masked["video_sha256"],
                clean_source_sha256=base["video_sha256"],
                scorer_sha256=sha256_file(Path(__file__)),
                tracks_sha256=hashlib.sha256(raw_tracks).hexdigest(),
                input_sha256={name: {file: sha256_file(path / file)
                                     for file in ("manifest.json", "annotations.json")}
                              for name, path in (("clean", clean), ("occluded", occluded))},
                counts=dict(counts), intervals=rows,
                limitations="procedural rectangle and discs; oracle visible-box proposals; no real hand claim")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clean", type=Path)
    parser.add_argument("occluded", type=Path)
    parser.add_argument("tracks", type=Path)
    parser.add_argument("--radius-px", type=float, default=3.)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = score_synthetic_occlusion(args.clean, args.occluded, args.tracks,
                                       radius_px=args.radius_px)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
