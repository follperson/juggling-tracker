"""Repeatable manual warmup enrollment of one or two supported hue modes."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from juggletrack.data.review import _source_frame_pts
from juggletrack.detect.registered import BallProfile, register_ball
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.video.reader import VideoReader


ALGORITHM = {
    "name": "circular_unwrap_minimum_sse_one_or_two_hues_v1",
    "minimum_distinct_frames_per_group": 3,
    "minimum_split_separation_opencv_hue": 4.,
    "minimum_circular_resultant": .1,
    "frame_support": "at least3 distinct frames per group; no frame shared between split groups",
    "sampling": "register_ball(sample_hue_width=True), saturation_min multiplied by .90/.55 capped255",
    "grouping": "unwrap around circular mean; sort relative hue; minimum total within-group SSE split "
                "with >=3 samples each; use split only if centers separated >=4, otherwise one group",
    "aggregation": "hue=unwrapped arithmetic mean modulo180; halfwidth=max(4,90th percentile "
                   "absolute hue deviation); radius/saturation/value=group medians; no broad fallback",
}


def build_palette(
    samples: list[tuple[int, BallProfile]],
) -> tuple[list[BallProfile], list[list[int]]]:
    """Group already sampled distinct-frame appearances, preserving deterministic order.

    Inputs already contain the desired saturation/value floors: no sampling boost
    is applied here. Returned groups index the input rows. Each output needs three
    distinct frame IDs; split groups cannot share a source frame. Near-antipodal
    hue sets have an unstable circular mean and must be enrolled separately.
    A group too broad for BallProfile is rejected rather than clipped.
    """
    if (not isinstance(samples, list) or any(
            not isinstance(row, (list, tuple)) or len(row) != 2
            or type(row[0]) is not int or row[0] < 0 or not isinstance(row[1], BallProfile)
            for row in samples)):
        raise ValueError("samples must pair nonnegative source frame IDs with BallProfiles")
    frames = [frame for frame, _ in samples]
    if len(set(frames)) < 3:
        raise ValueError("palette requires at least three distinct source frames")
    appearances = [p for _, p in samples]
    hues = np.array([p.hue for p in appearances])
    vector = np.exp(1j * hues * np.pi / 90).mean()
    if abs(vector) < .1:
        raise ValueError("near-antipodal or diffuse hues have no stable circular unwrap; enroll separately")
    center = np.angle(vector) * 90 / np.pi
    relative = (hues - center + 90) % 180 - 90
    order = np.argsort(relative)
    groups = [order]
    if len(samples) >= 6:
        def cost(pair):
            return sum(((relative[idx] - relative[idx].mean()) ** 2).sum() for idx in pair)

        pairs = [(order[:i], order[i:]) for i in range(3, len(order) - 2)]
        pairs = [(a, b) for a, b in pairs
                 if len({frames[i] for i in a}) >= 3 and len({frames[i] for i in b}) >= 3
                 and {frames[i] for i in a}.isdisjoint({frames[i] for i in b})]
        if pairs:
            pair = min(pairs, key=cost)
            if abs(relative[pair[0]].mean() - relative[pair[1]].mean()) >= 4:
                groups = list(pair)
    profiles = []
    for indices in groups:
        group = [appearances[i] for i in indices]
        mean = relative[indices].mean()
        hue = float((center + mean) % 180)
        deviations = abs(relative[indices] - mean)
        width = float(max(4., np.percentile(deviations, 90)))
        if width > 20:
            raise ValueError("samples do not support one or two sufficiently narrow hue groups")
        profiles.append(BallProfile(
            hue=hue, hue_halfwidth=width,
            radius_fraction=float(np.median([p.radius_fraction for p in group])),
            saturation_min=float(np.median([p.saturation_min for p in group])),
            value_min=float(np.median([p.value_min for p in group])),
        ))
    return profiles, [[int(i) for i in indices] for indices in groups]


def enroll_palette(video: Path, selections: list, *, before_s: float, note: str) -> tuple[list[BallProfile], dict]:
    """Read chronological (frame,x,y,radius) selections from original source pixels."""
    if (not isinstance(selections, list) or len(selections) < 3
            or any(not isinstance(row, (list, tuple)) or len(row) != 4
                   or any(type(v) is not int for v in row) for row in selections)):
        raise ValueError("selections must contain at least three integer [frame,x,y,radius] rows")
    if any(row[0] < 0 for row in selections) or any(
            a[0] >= b[0] for a, b in zip(selections, selections[1:])):
        raise ValueError("selections require distinct source frames in strict chronological order")
    if (isinstance(before_s, bool) or not isinstance(before_s, (int, float))
            or not math.isfinite(before_s) or before_s <= 0):
        raise ValueError("before_s must be a positive finite session time")
    if not isinstance(note, str) or not note.strip():
        raise ValueError("note must describe the selected props and visibility")
    video = Path(video).resolve()
    source_hash = sha256_file(video)
    pts = _source_frame_pts(video)
    if selections[-1][0] >= len(pts):
        raise ValueError(f"source has no frame {selections[-1][0]}")
    if any(pts[row[0]] - pts[0] >= before_s for row in selections):
        raise ValueError("every selected frame must strictly precede the native-clock cutoff")
    selected = {row[0]: row[1:] for row in selections}
    rows, samples = [], []
    geometry = None
    with VideoReader(video) as reader:
        for index, decoded_t, image in reader.frames():
            if index not in selected:
                continue
            native_t = pts[index] - pts[0]
            if abs(decoded_t - native_t) > .002:
                raise ValueError("decoded frame time disagrees with native source PTS")
            if geometry is not None and geometry != image.shape:
                raise ValueError("selected source frames must have fixed geometry")
            geometry = image.shape
            circle = selected[index]
            profile = register_ball(image, *circle, sample_hue_width=True)
            profile = profile.model_copy(update={
                "saturation_min": min(255., profile.saturation_min * .90 / .55),
            })
            samples.append(profile)
            rows.append(dict(frame_idx=index, circle=list(circle), session_t=native_t,
                             source_pts_s=pts[index], decoder_session_t=decoded_t,
                             frame_bgr_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                             sampled_profile=profile.model_dump()))
            if index == selections[-1][0]:
                break
    if len(rows) != len(selections):
        raise ValueError("source decode ended before all selected frames")
    if sha256_file(video) != source_hash:
        raise ValueError("source changed during palette enrollment")
    profiles, groups = build_palette([(row["frame_idx"], p) for row, p in zip(rows, samples)])
    receipt = dict(
        schema_version=1, created_at=datetime.now(timezone.utc).isoformat(),
        source=str(video), source_sha256=source_hash,
        width=geometry[1], height=geometry[0],
        clock="session_seconds_zero_at_first_source_pts", timestamp_mode="ffprobe_frame_pts_no_fallback",
        source_pts_offset_s=pts[0], declared_before_s=float(before_s),
        recorded_last_frame_session_t=pts[-1] - pts[0], note=note.strip(),
        selections=rows, algorithm=ALGORITHM,
        groups=[dict(profile_file=f"profile-{i}.json", selection_indices=indices,
                     source_frames=[rows[j]["frame_idx"] for j in indices], profile=p.model_dump())
                for i, (p, indices) in enumerate(zip(profiles, groups))],
        qualification="Manual warmup choices may contain earlier juggling. Time cutoff does not verify "
                      "prop identity, complete visibility, or absence of prior runs. Original selected "
                      "pixels alone supply color samples; no later event labels or broad fallback. "
                      "Reuse assumes similar framing and illumination.",
    )
    return profiles, receipt


def write_palette(out: Path, profiles: list[BallProfile], receipt: dict) -> None:
    """Create a new package; never overwrite any prior enrollment."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir()
    try:
        for i, profile in enumerate(profiles):
            (out / f"profile-{i}.json").write_text(profile.model_dump_json(indent=2) + "\n")
        (out / "enrollment.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    except BaseException:
        shutil.rmtree(out)
        raise
