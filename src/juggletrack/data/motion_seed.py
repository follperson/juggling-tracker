"""Inspect an unseeded temporal proposal on native pixels at its actual availability time."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np

from juggletrack.data.review import _source_frame_pts, export_source_review
from juggletrack.detect import motion_pairs, seed_track, temporal
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.video.reader import VideoReader


def _pair_provenance():
    return dict(recipe=motion_pairs.PAIR_RECIPE,
                implementation_sha256=sha256_file(Path(motion_pairs.__file__)))


def add_motion_seeds(bank):
    """Annotate a newly generated bank without changing the underlying components."""
    previous = {}
    pair_count = single_count = 0
    for row in bank["frames"]:
        ranked = motion_pairs.ranked_motion_seeds(previous, row)
        row.update(ranked)
        pair_count += len(ranked["fragment_pairs"])
        single_count += len(ranked["moving_singles"])
        previous = row
    bank["fragment_pairing"] = dict(
        **_pair_provenance(), pair_count=pair_count, moving_single_count=single_count,
        indices="Zero-based positions in the current and preceding frames' original candidates.",
        purpose="Unconfirmed offline seed proposals. Separate moving objects may form a pair.",
    )


def _integer_box(bbox, width, height):
    left, top, w, h = bbox
    return [max(0, math.floor(left)), max(0, math.floor(top)),
            min(width, math.ceil(left+w)), min(height, math.ceil(top+h))]


def _pieces(row, indices):
    pieces = []
    for index in indices:
        c = row["candidates"][index]
        pieces.append(dict(index=index, center_px=[c["x_px"], c["y_px"]],
                           box_px=_integer_box(c["bbox_px"], row["width"], row["height"])))
    return pieces


def _select(video, index, kind, rank):
    previous = {}
    with VideoReader(video) as reader:
        for row in temporal.temporal_frames(reader.frames(), occupancy_context=kind == "occupancy"):
            if row["frame"] == index:
                break
            previous = row
        else:
            raise ValueError("requested frame is outside the source")
    if kind == "occupancy":
        candidates = row["candidates"]
    else:
        ranked = motion_pairs.ranked_motion_seeds(previous, row)
        candidates = ranked["fragment_pairs" if kind == "pair" else "moving_singles"]
    if rank > len(candidates):
        raise ValueError(f"frame {index} has {len(candidates)} eligible {kind} proposals; requested rank {rank}")
    if kind == "occupancy":
        candidate = next(c for c in candidates if c["evidence_rank"] == rank)
        details = dict(score=candidate["occupancy"]["delta"], occupancy=candidate["occupancy"],
                       polarity=candidate["polarity"], mean_signed_darkening=candidate["mean_signed_darkening"],
                       bbox_working_px=candidate["bbox_working_px"],
                       components=_pieces(row, [candidate["component_index"]]), previous_components=[])
    else:
        candidate = candidates[rank-1]
        details = dict(score=candidate["score"], components=_pieces(row, candidate["component_indices"]),
                       previous_components=_pieces(previous, candidate["previous_component_indices"]))
    box = _integer_box(candidate["bbox_px"], row["width"], row["height"])
    if min(box[2]-box[0], box[3]-box[1]) < 8:
        if kind != "occupancy":
            raise ValueError("the selected proposal is smaller than the tracker's eight-pixel minimum")
        details["tracking_unavailable"] = "Selected box is smaller than eight native pixels on one or both axes."
    selection = dict(kind=kind, rank=rank, box_px=box,
                     center_px=[candidate["x_px"], candidate["y_px"]], **details)
    return previous, row, selection


def _add_tracks(frames, stage, selection, index, available_t, size, max_frames, preview):
    width, height = size
    left, top, right, bottom = selection["box_px"]
    by_frame = {f["frame_idx"]: f for f in frames}
    seed = SimpleNamespace(frame_idx=index, t=by_frame[index]["t"], x=(left+right)/(2*width),
                           y=(top+bottom)/(2*height), w=(right-left)/width, h=(bottom-top)/height)

    def pixels():
        for f in frames:
            image = cv2.imread(str(stage / f["image"]), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (height, width):
                raise ValueError("exported pixels differ from the native video dimensions")
            f["frame_rgb_sha256"] = hashlib.sha256(image[:, :, ::-1].tobytes()).hexdigest()
            if f["frame_idx"] >= index:
                yield f["frame_idx"], f["t"], image

    source = pixels()
    if "tracking_unavailable" in selection:
        for _ in source:
            pass
        return
    ordinary, foreground = seed_track._inspection_pixels(
        source, seed, max_frames=max_frames, preview_merged_seed=preview)
    # Bind the remaining source images even when the inspection stops early.
    for _ in source:
        pass
    for key, rows in (("track", ordinary), ("foreground", foreground["frames"] if foreground else [])):
        for row in rows:
            frame = by_frame[row["frame_idx"]]
            if "frame_rgb_sha256" in row and row["frame_rgb_sha256"] != frame["frame_rgb_sha256"]:
                raise ValueError("conditional tracker pixels differ from exported source evidence")
            frame[key] = {k: row[k] for k in ("status", "center_px", "stop_reason") if k in row}
            frame["estimate_available_t"] = max(available_t, frame["t"])


def _contrast_crops(stage, frames, index, selection):
    """Show the pixels used for all four measurements, including the outer ring."""
    x, y, width, height = selection["bbox_working_px"]
    ring = temporal.OCCUPANCY_RECIPE["occupancy_ring_width_working_px"]
    left, top = max(0, x-ring), max(0, y-ring)
    offsets = temporal.OCCUPANCY_RECIPE["background_offsets_frames"]
    patches = {}
    for frame in frames:
        offset = frame["frame_idx"] - index
        if offset in (*offsets, -1, 0, 1):
            image = cv2.imread(str(stage/frame["image"]), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("cannot read exported frame for contrast comparison")
            gray = temporal.working_gray(image)
            patches[offset] = gray[top:y+height+ring, left:x+width+ring].copy()
    background = np.median([patches[offset] for offset in offsets], axis=0)
    images = {"previous": patches[-1], "current": patches[0], "next": patches[1],
              "background": np.rint(background).astype(np.uint8)}
    (stage/"contrast").mkdir()
    paths = {}
    for name, pixels in images.items():
        paths[name] = f"contrast/{name}.png"
        if not cv2.imwrite(str(stage/paths[name]), pixels):
            raise OSError(f"could not save {name} contrast crop")
    return dict(images=paths, box_in_crop_xywh=[x-left, y-top, width, height],
                background_frames=[index+offset for offset in offsets],
                background_display="Median rounded to nearest 8-bit gray level for PNG display.")


def _report(video, stage, source_digest, index, kind, rank, max_frames, preview):
    previous, row, selection = _select(video, index, kind, rank)
    pts = _source_frame_pts(video)
    availability = index + temporal.RECIPE["lookahead_frames"]
    if availability >= len(pts):
        raise ValueError("native source lacks the full temporal lookahead")
    for item in ((row,) if kind == "occupancy" else (previous, row)):
        i = item["frame"]
        if (abs(item["observed_t"] - (pts[i]-pts[0])) > 1e-6 or
                abs(item["available_t"] - (pts[i+temporal.RECIPE["lookahead_frames"]]-pts[0])) > 1e-6):
            raise ValueError("temporal source clock disagrees with native observation or availability PTS")

    last = min(len(pts)-1, max(availability, index+max_frames-1))
    first = index + min(temporal.RECIPE["background_offsets_frames"]) if kind == "occupancy" else index-1
    gallery = export_source_review(video, stage/"source", frames=(first, last), max_frames=last-first+1)
    size = (gallery["width"], gallery["height"])
    if gallery["source_sha256"] != source_digest or size != (row["width"], row["height"]):
        raise ValueError("source content or geometry changed during motion-seed inspection")
    frames = [dict(frame_idx=f["frame_idx"], image="source/" + f["image"],
                   source_pts_s=f["source_pts_s"], t=f["t"]) for f in gallery["frames"]]
    available_t = pts[availability]-pts[0]
    _add_tracks(frames, stage, selection, index, available_t, size, max_frames, preview)
    if kind == "occupancy":
        recipe = dict(temporal.OCCUPANCY_RECIPE)
        evidence = dict(occupancy_recipe=recipe,
                        occupancy_recipe_sha256=hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest(),
                        contrast_crops=_contrast_crops(stage, frames, index, selection))
    else:
        evidence = dict(fragment_pairing=_pair_provenance())
    return dict(
        schema_version=1, kind="offline_motion_seed_review", source_sha256=source_digest,
        width=size[0], height=size[1], source_pts_offset_s=pts[0], clock=gallery["clock"],
        timestamp_mode=gallery["timestamp_mode"], observed_frame=index, available_frame=availability,
        observed_t=pts[index]-pts[0], available_t=available_t, max_frames=max_frames,
        lookahead_s=pts[availability]-pts[index], selection=selection, frames=frames,
        preview_merged_seed=preview, **evidence,
        temporal_implementation_sha256=sha256_file(Path(temporal.__file__)),
        tracker_implementation_sha256=sha256_file(Path(seed_track.__file__)),
    )


def export_motion_seed(video: Path, *, frame: int, kind: str, rank: int, max_frames: int,
                       preview_merged_seed: bool, out: Path) -> dict:
    if kind not in ("pair", "single", "occupancy") or rank < 1 or frame < 0 or max_frames < 1:
        raise ValueError("choose pair, single, or occupancy, a positive rank and horizon, and a nonnegative frame")
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    try:
        digest = sha256_file(video)
        with TemporaryDirectory(dir=out.parent, prefix=".motion-seed-") as temporary:
            stage = Path(temporary)/"gallery"
            stage.mkdir(mode=0o700)
            report = _report(video, stage, digest, frame, kind, rank, max_frames, preview_merged_seed)
            raw = json.dumps(report, indent=2, allow_nan=False) + "\n"
            (stage/"report.json").write_text(raw, encoding="utf-8")
            template = Path(__file__).with_name("motion_seed_review.html").read_text(encoding="utf-8")
            (stage/"index.html").write_text(template.replace("<!--MOTION-SEED-REPORT-->", raw.replace("<", r"\u003c")), encoding="utf-8")
            if sha256_file(video) != digest:
                raise ValueError("source changed during motion-seed inspection")
            stage.replace(out)
    except BaseException:
        try:
            out.rmdir()
        except OSError:
            pass
        raise
    return report
