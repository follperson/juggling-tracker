"""Prepare source evidence for reviewing receptions outside an accepted session's runs."""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path

from juggletrack.analyze import analyze_detections
from juggletrack.data.review import _source_frame_pts
from juggletrack.detect.profile_motion import merge_profile_motion, profile_motion_proposals
from juggletrack.detect.registered import BallProfile, registered_proposals
from juggletrack.detect.review_templates import enroll_review_templates, template_proposals
from juggletrack.events.catches import reported_catches
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.types import Arc, Detection, SessionResult
from juggletrack.video.reader import VideoReader


def _phase_witness(arc: Arc, points: list[Detection], width: int, height: int, radius: float):
    nearest = {}
    tolerance = .02 * min(width, height)
    for d in points:
        error = math.hypot((d.x - arc.x_at(d.t))*width, (d.y - arc.y_at(d.t))*height)
        if error <= tolerance and (d.frame_idx not in nearest or error < nearest[d.frame_idx][0]):
            nearest[d.frame_idx] = (error, d)
    phases = {}
    for phase, sign in (("ascending", -1), ("descending", 1)):
        rows = [dict(frame_idx=d.frame_idx, t=d.t, x=d.x, y=d.y, error_px=err)
                for err, d in nearest.values() if sign * arc.vy_at(d.t) > 0]
        ys = [row["y"] for row in rows]
        extent = (max(ys) - min(ys)) * height if ys else 0.
        phases[phase] = dict(points=rows, extent_px=extent, supported=len(rows) >= 3 and extent >= radius)
    return phases


def review_candidates(accepted: SessionResult, combined: SessionResult, templates: list[Detection],
                      enrolled: list[Detection], width: int, height: int, radius: float) -> dict:
    baseline = reported_catches(accepted)
    accepted_arcs = {a.id: a for a in accepted.arcs}
    protected = []
    for run in accepted.runs:
        if any(i not in accepted_arcs for i in run.arc_ids):
            raise ValueError("accepted run references a missing arc")
        times = [run.start_t, run.end_t]
        for i in run.arc_ids:
            times.extend((accepted_arcs[i].t_start, accepted_arcs[i].t_end))
        times.extend(e.t for e in baseline if e.arc_id in run.arc_ids)
        if not all(math.isfinite(t) for t in times):
            raise ValueError("invalid accepted run times")
        protected.append((min(times), max(times)))

    by_id = {a.id: a for a in combined.arcs}
    events = reported_catches(combined)
    streams = [(name, points, [d.t for d in points])
               for name, points in (("template", templates), ("enrolled", enrolled))]
    candidates = []
    rejected = Counter()
    for event in events:
        arc = by_id[event.arc_id]
        lo, hi = min(arc.t_start, event.t), max(arc.t_end, event.t)
        if any(start <= hi and end >= lo for start, end in protected):
            rejected["overlaps_accepted_run"] += 1
            continue
        evidence = {}
        for name, pts, times in streams:
            section = pts[bisect_left(times, arc.t_start):bisect_right(times, arc.t_end)]
            evidence[name] = _phase_witness(arc, section, width, height, radius)
        if all(phase["supported"] for stream in evidence.values() for phase in stream.values()):
            candidates.append(dict(arc=arc.model_dump(), event=event.model_dump(), witnesses=evidence))
        else:
            rejected["insufficient_rise_or_fall"] += 1
    return dict(accepted_count=len(baseline), combined_reports=len(events), candidates=candidates,
                candidate_count=len(candidates), rejected=dict(rejected))


def _analysis_binding(session, digest):
    declared = [session.meta[k] for k in ("source_sha256", "detector_source_sha256") if k in session.meta]
    if declared:
        if any(value != digest for value in declared):
            raise ValueError("accepted analysis declares a different source digest")
        return "declared_source_digest_match"
    recorded = session.meta.get("video_path")
    if not isinstance(recorded, str) or not Path(recorded).is_file() or sha256_file(recorded) != digest:
        raise ValueError("accepted analysis has no matching source digest or available original video")
    return "recorded_path_content_match"


def review_template_receptions(video: Path, enrollment: Path, galleries: list[Path],
                               reviews: list[Path], radius_px: float, profile_paths: list[Path],
                               analysis: Path) -> dict:
    digest = sha256_file(video)
    base = SessionResult.model_validate_json(analysis.read_bytes())
    binding = _analysis_binding(base, digest)
    bank, fraction = enroll_review_templates(enrollment, galleries, reviews, radius_px)
    profiles = [BallProfile.model_validate_json(p.read_bytes()) for p in profile_paths]
    with VideoReader(video) as reader:
        w, h = reader.info.width, reader.info.height
        if any(k in base.meta and base.meta[k] != v for k, v in (("width", w), ("height", h))):
            raise ValueError("accepted analysis raster differs from the target recording")
        templates = list(template_proposals(reader.frames(), bank, fraction))
        span = reader.decoded_span
    if not span.frames or ("frames_decoded" in base.meta and base.meta["frames_decoded"] != span.frames):
        raise ValueError("accepted analysis and target decode do not cover the same frames")
    with VideoReader(video) as reader:
        colors = list(registered_proposals(reader.frames(), profiles, profile_merge_fraction=.75))
        if reader.decoded_span != span:
            raise ValueError("registered proposal pass decoded a different source span")
    with VideoReader(video) as reader:
        motion = list(profile_motion_proposals(reader.frames(), profiles))
        if reader.decoded_span != span:
            raise ValueError("motion proposal pass decoded a different source span")
    timestamps = _source_frame_pts(video)
    if len(timestamps) != span.frames:
        raise ValueError("source PTS and decoded target frames disagree")
    for stream in (templates, colors, motion):
        if any(abs(point.t - (timestamps[point.frame_idx] - timestamps[0])) > .001 for point in stream):
            raise ValueError("proposal times differ from the original frame clock")
    enrolled = merge_profile_motion(colors, motion, profiles, w, h)
    # The color profiles can describe different-sized patches of one prop.
    # The whole-appearance comparison uses the largest enrolled patch radius
    # to avoid feeding a second center for the same prop into the fitter.
    whole_prop = max(profiles, key=lambda p: p.radius_fraction)
    stream = merge_profile_motion(enrolled, templates, [whole_prop], w, h)
    radius = fraction * min(w, h)
    report = review_candidates(base, analyze_detections(stream), templates, enrolled, w, h, radius)
    for candidate in report["candidates"]:
        for stream in candidate["witnesses"].values():
            for phase in stream.values():
                for point in phase["points"]:
                    point["source_pts_s"] = timestamps[point["frame_idx"]]
    return dict(kind="template_reception_review", schema_version=1, source_sha256=digest,
                clock="session_seconds_zero_at_first_source_pts", source_pts_offset_s=timestamps[0],
                analysis_binding=binding, radius_px=radius, tolerance_px=.02*min(w, h),
                width=w, height=h, **span.metadata(),
                input_sha256={str(p): sha256_file(p) for p in (enrollment, *galleries, *reviews, *profile_paths, analysis)},
                **report)
