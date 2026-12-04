"""Inspect an unseeded temporal proposal on native pixels at its actual availability time."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2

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
        for row in temporal.temporal_frames(reader.frames()):
            if row["frame"] == index:
                break
            previous = row
        else:
            raise ValueError("requested frame is outside the source")
    ranked = motion_pairs.ranked_motion_seeds(previous, row)
    candidates = ranked["fragment_pairs" if kind == "pair" else "moving_singles"]
    if rank > len(candidates):
        raise ValueError(f"frame {index} has {len(candidates)} eligible {kind} proposals; requested rank {rank}")
    candidate = candidates[rank-1]
    box = _integer_box(candidate["bbox_px"], row["width"], row["height"])
    if min(box[2]-box[0], box[3]-box[1]) < 8:
        raise ValueError("the selected proposal is smaller than the tracker's eight-pixel minimum")
    selection = dict(
        kind=kind, rank=rank, box_px=box, center_px=[candidate["x_px"], candidate["y_px"]],
        score=candidate["score"], components=_pieces(row, candidate["component_indices"]),
        previous_components=_pieces(previous, candidate["previous_component_indices"]),
    )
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


def _report(video, stage, source_digest, index, kind, rank, max_frames, preview):
    previous, row, selection = _select(video, index, kind, rank)
    pts = _source_frame_pts(video)
    availability = index + temporal.RECIPE["lookahead_frames"]
    if availability >= len(pts):
        raise ValueError("native source lacks the full temporal lookahead")
    for item in (previous, row):
        i = item["frame"]
        if (abs(item["observed_t"] - (pts[i]-pts[0])) > 1e-6 or
                abs(item["available_t"] - (pts[i+temporal.RECIPE["lookahead_frames"]]-pts[0])) > 1e-6):
            raise ValueError("temporal source clock disagrees with native observation or availability PTS")

    last = min(len(pts)-1, max(availability, index+max_frames-1))
    gallery = export_source_review(video, stage/"source", frames=(index-1, last),
                                   max_frames=last-index+2)
    size = (gallery["width"], gallery["height"])
    if gallery["source_sha256"] != source_digest or size != (row["width"], row["height"]):
        raise ValueError("source content or geometry changed during motion-seed inspection")
    frames = [dict(frame_idx=f["frame_idx"], image="source/" + f["image"],
                   source_pts_s=f["source_pts_s"], t=f["t"]) for f in gallery["frames"]]
    available_t = pts[availability]-pts[0]
    _add_tracks(frames, stage, selection, index, available_t, size, max_frames, preview)
    return dict(
        schema_version=1, kind="offline_motion_seed_review", source_sha256=source_digest,
        width=size[0], height=size[1], source_pts_offset_s=pts[0], clock=gallery["clock"],
        timestamp_mode=gallery["timestamp_mode"], observed_frame=index, available_frame=availability,
        observed_t=pts[index]-pts[0], available_t=available_t, max_frames=max_frames,
        lookahead_s=pts[availability]-pts[index], selection=selection, frames=frames,
        preview_merged_seed=preview, fragment_pairing=_pair_provenance(),
        temporal_implementation_sha256=sha256_file(Path(temporal.__file__)),
        tracker_implementation_sha256=sha256_file(Path(seed_track.__file__)),
    )


def export_motion_seed(video: Path, *, frame: int, kind: str, rank: int, max_frames: int,
                       preview_merged_seed: bool, out: Path) -> dict:
    if kind not in ("pair", "single") or rank < 1 or frame < 0 or max_frames < 1:
        raise ValueError("choose pair or single, a positive rank and horizon, and a nonnegative frame")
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
