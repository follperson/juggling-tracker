"""Experimental appearance banks from source-bound, witnessed prefix flights."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import median

import numpy as np

from juggletrack.analyze import analyze_detections
from juggletrack.data.review import _source_frame_pts
from juggletrack.detect.discover import _component_radius, _strong_support_arc
from juggletrack.detect.registered import BallProfile, _hue_distance, register_ball
from juggletrack.pipeline.offline import load_detections_jsonl
from juggletrack.pipeline.source_binding import check_detector_source, sha256_file
from juggletrack.video.reader import VideoReader


def sample_flight_appearance(image, detection):
    """Sample one source box, returning a compact appearance and exact selection.

    This does not decide whether the box belongs to a flight. Streaming callers
    can cache these small records, then select witnessed prefix seeds at cutoff.
    The returned saturation floor already includes the conservative .90 boost.
    """
    height, width = image.shape[:2]
    radius = round(.65*min(detection.w*width, detection.h*height))
    x, y = round(detection.x*width), round(detection.y*height)
    try:
        profile = register_ball(image, x, y, radius)
    except ValueError:
        return None
    radius_px = _component_radius(image, x, y, radius, profile)
    profile = profile.model_copy(update={
        "radius_fraction": radius_px/min(height, width),
        "saturation_min": min(255., profile.saturation_min*(.90/.55)),
    })
    return profile, dict(detection=detection.model_dump(), circle=[x, y, radius],
                         component_radius_px=radius_px)


def flight_enrollment_seeds(detections):
    """Choose exactly the same observed prefix paths and source boxes in all routes."""
    session = analyze_detections(detections, recover_merged_flights=False)
    arcs = [a for a in session.arcs if _strong_support_arc(a)]
    seeds = defaultdict(list)
    for arc in arcs:
        by_frame = defaultdict(list)
        for d in detections:
            if (arc.t_start <= d.t <= arc.t_end and d.w > 0 and d.h > 0
                    and math.hypot(d.x-arc.x_at(d.t), d.y-arc.y_at(d.t)) <= .012):
                by_frame[d.frame_idx].append(d)
        reps = [max(rows, key=lambda d: d.confidence) for rows in by_frame.values()]
        for d in sorted(reps, key=lambda d: (-d.confidence, d.frame_idx))[:24]:
            seeds[d.frame_idx].append((arc.id, d))
    return arcs, dict(seeds)


def _profiles(samples, *, broaden):
    profiles = []
    for arc_id, rows in sorted(samples.items()):
        if len(rows) < 3:
            continue
        values = [p for _, p in rows]
        angles = np.array([p.hue for p in values])*2*math.pi/180
        hue = float(np.angle(np.mean(np.exp(1j*angles)))*180/(2*math.pi) % 180)
        spread = float(np.percentile([_hue_distance(p.hue, hue) for p in values], 90))
        if spread > 8:
            continue
        radius = float(median(p.radius_fraction for p in values))
        saturation = float(median(p.saturation_min for p in values))
        if broaden:
            radius, saturation = min(.499, radius*math.sqrt(2)), max(35., saturation*.85)
        profiles.append((arc_id, BallProfile(
            hue=hue, hue_halfwidth=float(np.clip(spread, 4, 8)),
            saturation_min=saturation, value_min=float(median(p.value_min for p in values)),
            radius_fraction=radius,
        )))
    return profiles


def enroll_flights(video: Path, detections: Path, out: Path, *, before: float,
                   broaden: bool = False, split_hues: bool = False) -> dict:
    """Export an experimental bank; a prefix with no support exports an abstention.

    This does not certify ball identity or catch precision. Per-flight modes
    preserve independently witnessed appearances instead of pooling them away.
    Native source PTS and decoder timestamps must agree on all prefix frames.
    """
    video, detections, out = Path(video), Path(detections), Path(out)
    if type(before) not in (float, int) or not math.isfinite(before) or before <= 0:
        raise ValueError("before must be finite and positive")
    if out.exists():
        raise ValueError("output directory must not already exist")
    if out.resolve() in (video.resolve(), detections.resolve()):
        raise ValueError("output must differ from inputs")
    source_hash, detection_hash = sha256_file(video), sha256_file(detections)
    detector_binding = check_detector_source(detections, video, detections_sha256=detection_hash)
    pts = _source_frame_pts(video)
    times = [t-pts[0] for t in pts]
    if not times:
        raise ValueError("source needs native frame timestamps")
    raw = load_detections_jsonl(detections)
    selected = []
    for d in raw:
        if not 0 <= d.frame_idx < len(times):
            raise ValueError("detection frame lies outside native source")
        if abs(d.t-times[d.frame_idx]) > 1e-5:
            raise ValueError("detection time disagrees with native source frame")
        if not (0 <= d.x <= 1 and 0 <= d.y <= 1 and 0 <= d.w <= 1 and 0 <= d.h <= 1
                and 0 <= d.confidence <= 1):
            raise ValueError("detection geometry or confidence is outside normalized bounds")
        if d.t <= before:
            selected.append(d)
    if any(b.frame_idx < a.frame_idx for a, b in zip(raw, raw[1:])):
        raise ValueError("detections must be ordered by source frame")
    arcs, seeds = flight_enrollment_seeds(selected)
    samples = defaultdict(list)
    selections = {}
    decoded_hash = hashlib.sha256()
    decoded_frames = 0
    with VideoReader(video) as reader:
        for index, t, image in reader.frames():
            if index >= len(times) or abs(t-times[index]) > 1e-5:
                raise ValueError("decoder and native source clocks disagree")
            if t > before:
                break
            decoded_frames += 1
            decoded_hash.update(image.tobytes())
            for arc_id, d in seeds.get(index, []):
                sampled = sample_flight_appearance(image, d)
                if sampled is None:
                    continue
                profile, selection = sampled
                samples[arc_id].append((index, profile))
                selections[arc_id, index] = selection
    if len(times) and decoded_frames != sum(t <= before for t in times):
        raise ValueError("source decode ended before the enrollment cutoff")
    sample_rows = [(aid, index, profile) for aid, rows in sorted(samples.items())
                   for index, profile in rows]
    grouping = None
    abstention_reason = None
    if split_hues:
        from juggletrack.data.color_palette import build_palette

        try:
            palette, grouping = build_palette([(index, profile) for _, index, profile in sample_rows])
        except ValueError as exc:
            palette = []
            abstention_reason = str(exc)
        if broaden:
            palette = [p.model_copy(update={
                "radius_fraction": min(.499, p.radius_fraction*math.sqrt(2)),
                "saturation_min": max(35., p.saturation_min*.85),
            }) for p in palette]
        profiles = [(None, p) for p in palette]
    else:
        profiles = _profiles(samples, broaden=broaden)
    if source_hash != sha256_file(video) or detection_hash != sha256_file(detections):
        raise ValueError("input changed during enrollment")
    receipt = dict(
        schema_version=1, kind="experimental_prefix_flight_appearance_bank",
        source=str(video.resolve()), source_sha256=source_hash,
        detections=str(detections.resolve()), detections_sha256=detection_hash,
        detector_source_binding=detector_binding,
        clock="native_source_pts_relative_to_first_frame", source_first_pts=pts[0],
        before=float(before), boundary="inclusive", broaden=broaden, split_hues=split_hues,
        grouping="shared_palette" if split_hues else "per_flight",
        observed_end=times[decoded_frames-1],
        decoded_prefix_frames=decoded_frames, decoded_prefix_bgr_sha256=decoded_hash.hexdigest(),
        prefix_detections=len(selected), strong_arcs=[a.model_dump() for a in arcs],
        samples=[dict(arc_id=aid, frame_idx=i, source_pts=pts[i], t=times[i], profile=p.model_dump(),
                      **selections[aid, i])
                 for aid, rows in sorted(samples.items()) for i, p in rows],
        profiles=[dict(file=f"profile-{n}.json", arc_id=aid, profile=p.model_dump(),
                       **(dict(sample_indices=grouping[n],
                               arc_ids=sorted({sample_rows[i][0] for i in grouping[n]}),
                               source_frames=sorted({sample_rows[i][1] for i in grouping[n]}))
                          if grouping is not None else {}))
                  for n, (aid, p) in enumerate(profiles)],
        abstained=not profiles, abstention_reason=abstention_reason,
    )
    out.mkdir(parents=True)
    try:
        for n, (_, profile) in enumerate(profiles):
            (out/f"profile-{n}.json").write_text(profile.model_dump_json(indent=2)+"\n")
        (out/"enrollment.json").write_text(json.dumps(receipt, indent=2)+"\n")
    except BaseException:
        shutil.rmtree(out)
        raise
    return receipt
