"""Find separately witnessed catches to review when two analyses of one video disagree."""
from __future__ import annotations

import hashlib
import io
import math
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path

from juggletrack.data.review import _source_frame_pts
from juggletrack.detect.template_receptions import _phase_witness
from juggletrack.events.catches import reported_catches
from juggletrack.pipeline.offline import parse_detections_jsonl
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.types import SessionResult
from juggletrack.video.reader import VideoReader


def _read_run(directory, source_digest, timestamps, width, height):
    analysis = directory / "analysis.json"
    detections = directory / "detections.jsonl"
    analysis_bytes = analysis.read_bytes()
    session = SessionResult.model_validate_json(analysis_bytes)
    payload = detections.read_bytes()
    stream_digest = hashlib.sha256(payload).hexdigest()
    expected = {
        "detector_binding_version": 1,
        "detector_source_sha256": source_digest,
        "detector_detections_filename": detections.name,
        "detector_detections_sha256": stream_digest,
        "frames_decoded": len(timestamps),
        "width": width,
        "height": height,
    }
    if any(session.meta.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{directory} needs a complete detector analysis bound to this video and stream")
    points = parse_detections_jsonl(io.BytesIO(payload), detections)
    origin = timestamps[0]
    if any(not 0 <= point.frame_idx < len(timestamps) or
           abs(point.t - (timestamps[point.frame_idx] - origin)) > .001 for point in points):
        raise ValueError(f"{detections} has a detection off the source frame clock")
    points.sort(key=lambda point: point.t)
    arcs = {arc.id: arc for arc in session.arcs}
    events = [(arcs[event.arc_id], event) for event in reported_catches(session)]
    receipt = dict(analysis_sha256=hashlib.sha256(analysis_bytes).hexdigest(),
                   detections_sha256=stream_digest, reported_catches=len(events))
    return events, points, receipt


def _conflicts(arc, event, accepted):
    # A shifted landing clock can still belong to the very same incoming ball.
    start, end = min(arc.t_start, event.t), max(arc.t_end, event.t)
    return any(
        abs(event.t - other.t) <= .15 or (
            arc.bx * other_arc.bx >= 0 and start <= max(other_arc.t_end, other.t)
            and end >= min(other_arc.t_start, other.t)
        ) for other_arc, other in accepted
    )


def _distinct_observations(primary, alternate, width, height):
    # Ignore confidence and serialization. A different box elsewhere in the
    # recording also cannot corroborate this particular flight.
    def centers(phases):
        return {p["frame_idx"]: (p["x"], p["y"]) for phase in phases.values() for p in phase["points"]}

    first, second = centers(primary), centers(alternate)
    different = len(first.keys() ^ second.keys())
    for frame in first.keys() & second.keys():
        x, y = first[frame]
        u, v = second[frame]
        if math.hypot((x - u) * width, (y - v) * height) > 1:
            different += 1
    return different >= 3


def review_catch_differences(video: Path, primary: Path, alternate: Path) -> dict:
    """Keep alternate counted flights corroborated by the two original detector streams."""
    digest = sha256_file(video)
    timestamps = _source_frame_pts(video)
    with VideoReader(video) as reader:
        width, height = reader.info.width, reader.info.height
    accepted, raw_primary, primary_receipt = _read_run(primary, digest, timestamps, width, height)
    proposed, raw_alternate, alternate_receipt = _read_run(alternate, digest, timestamps, width, height)
    streams = [(name, points, [p.t for p in points]) for name, points in
               (("primary", raw_primary), ("alternate", raw_alternate))]
    tolerance = .02 * min(width, height)
    supported = []
    rejected = Counter()
    for arc, event in proposed:
        if not all(0 <= t <= timestamps[-1] - timestamps[0] + 1e-6 for t in (event.t, event.crossing_t)):
            rejected["outside_source_clock"] += 1
            continue
        if abs(arc.bx) * arc.duration() * width < 2 * tolerance:
            rejected["insufficient_horizontal_travel"] += 1
            continue
        if _conflicts(arc, event, accepted):
            rejected["conflicts_with_primary"] += 1
            continue
        if primary_receipt["detections_sha256"] == alternate_receipt["detections_sha256"]:
            rejected["identical_detector_stream"] += 1
            continue
        evidence = {}
        for name, points, times in streams:
            section = points[bisect_left(times, arc.t_start):bisect_right(times, arc.t_end)]
            evidence[name] = _phase_witness(arc, section, width, height, tolerance)
        if not all(phase["supported"] for stream in evidence.values() for phase in stream.values()):
            rejected["insufficient_rise_or_fall"] += 1
            continue
        if not _distinct_observations(evidence["primary"], evidence["alternate"], width, height):
            rejected["same_local_observations"] += 1
            continue
        for phases in evidence.values():
            for phase in phases.values():
                for point in phase["points"]:
                    point["source_pts_s"] = timestamps[point["frame_idx"]]
        supported.append((arc, event, evidence))
    candidates = []
    for arc, event, evidence in supported:
        peers = ((a, e) for a, e, _ in supported if a.id != arc.id)
        if _conflicts(arc, event, peers):
            rejected["ambiguous_alternate_pair"] += 1
            continue
        candidates.append(dict(event=event.model_dump(), arc=arc.model_dump(), witnesses=evidence))
    return dict(kind="catch_difference_review", schema_version=1, source_sha256=digest,
                width=width, height=height, frames_decoded=len(timestamps),
                clock="session_seconds_zero_at_first_source_pts", source_pts_offset_s=timestamps[0],
                primary=primary_receipt, alternate=alternate_receipt, tolerance_px=tolerance,
                candidates=candidates, candidate_count=len(candidates), rejected=dict(rejected))
