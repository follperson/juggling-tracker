"""Opt-in unresolved profile-flight review. Never verifies contact or changes counts."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from pathlib import Path

from numpy.polynomial import Polynomial

from juggletrack.analyze import analyze_detections
from juggletrack.data.review import _source_frame_pts
from juggletrack.detect.profile_motion import profile_motion_proposals
from juggletrack.detect.registered import BallProfile
from juggletrack.detect.template_receptions import _phase_witness
from juggletrack.eval.catch_differences import _distinct_observations, _read_run
from juggletrack.events.catches import reported_catches
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.video.reader import VideoReader


def _trajectory_overlap(a, b, width, height, tolerance):
    """Compare continuous fitted curves analytically, on their shared source span."""
    lo, hi = max(a.t_start, b.t_start), min(a.t_end, b.t_end)
    if hi - lo < 0.15 or a.bx * b.bx <= 0:
        return None
    dx = Polynomial([(a.x_at(lo) - b.x_at(lo)) * width, (a.bx - b.bx) * width])
    dy = Polynomial(
        [
            (a.y_at(lo) - b.y_at(lo)) * height,
            (a.vy_at(lo) - b.vy_at(lo)) * height,
            (a.ay - b.ay) * height,
        ]
    )
    squared = dx * dx + dy * dy
    integral = squared.integ()
    rms = math.sqrt(max(0.0, float((integral(hi - lo) - integral(0)) / (hi - lo))))
    return dict(
        overlap_s=hi - lo, rms_px=rms, compatible_direction=True, matches=rms <= 2 * tolerance
    )


def _same_flight(a, b, width, height, tolerance):
    overlap = _trajectory_overlap(a, b, width, height, tolerance)
    return bool(overlap and overlap["matches"])


def _witness(arc, points, width, height, radius, timestamps):
    phases = _phase_witness(
        arc, [p for p in points if arc.t_start <= p.t <= arc.t_end], width, height, radius
    )
    for phase in phases.values():
        for point in phase["points"]:
            point["source_pts_s"] = timestamps[point["frame_idx"]]
    return phases


def _raw_supported(phases, height, radius):
    rows = [p for phase in phases.values() for p in phase["points"]]
    return (
        all(phase["points"] for phase in phases.values())
        and len({p["frame_idx"] for p in rows}) >= 4
        and (max(p["y"] for p in rows) - min(p["y"] for p in rows)) * height >= radius
    )


def _near_report(first, second):
    return any(
        abs(a - b) <= 0.15
        for a in (first.t, first.crossing_t)
        for b in (second.t, second.crossing_t)
    )


def _shortlist(sessions, accepted, raw, source, width, height, radius, timestamps):
    """Pure candidate selection, shared by tests and the source-bound entry point."""
    tolerance = 0.02 * min(width, height)
    rejected = Counter()
    proposed = []
    for stream_index, session in enumerate(sessions):
        other = sessions[1 - stream_index]
        by_id = {a.id: a for a in session.arcs}
        for event in reported_catches(session):
            arc = by_id[event.arc_id]
            if not all(
                math.isfinite(t) and 0 <= t <= timestamps[-1] - timestamps[0] + 1e-6
                for t in (arc.t_start, arc.t_end, event.t, event.crossing_t)
            ):
                rejected["outside_source_clock"] += 1
                continue
            if abs(arc.bx) * arc.duration() * width < 2 * tolerance:
                rejected["insufficient_horizontal_travel"] += 1
                continue
            if any(
                _same_flight(arc, a, width, height, tolerance)
                for stream in accepted
                for a, _ in stream
            ):
                rejected["existing_reported_trajectory"] += 1
                continue
            if any(_near_report(event, e) for stream in accepted for _, e in stream):
                rejected["ambiguous_neighboring_report"] += 1
                continue
            matches = [a for a in other.arcs if _same_flight(arc, a, width, height, tolerance)]
            reverse = (
                [a for a in session.arcs if _same_flight(matches[0], a, width, height, tolerance)]
                if len(matches) == 1
                else []
            )
            if len(matches) != 1 or len(reverse) != 1:
                rejected["nonunique_cross_stream_path"] += 1
                continue
            phase = _witness(arc, source, width, height, radius, timestamps)
            if not all(p["supported"] for p in phase.values()):
                rejected["incomplete_source_rise_fall"] += 1
                continue
            evidence = {
                name: _witness(arc, pts, width, height, radius, timestamps)
                for name, pts in zip(("primary", "alternate"), raw)
            }
            if not all(_raw_supported(e, height, radius) for e in evidence.values()):
                rejected["insufficient_two_raw_detector_witnesses"] += 1
                continue
            if not _distinct_observations(
                evidence["primary"], evidence["alternate"], width, height
            ):
                rejected["same_local_observations"] += 1
                continue
            # The same physical candidate may be counted by both union fits.
            key = (arc.id, matches[0].id) if stream_index == 0 else (matches[0].id, arc.id)
            proposed.append(
                (key, arc, event, dict(source=phase, **evidence), matches[0], stream_index)
            )
    unique = {}
    for row in proposed:
        unique.setdefault(row[0], row)
    candidates = []
    for key, arc, event, witnesses, corroborating, stream_index in unique.values():
        if any(
            other_key != key
            and (
                _near_report(event, other_event)
                or _same_flight(arc, other_arc, width, height, tolerance)
            )
            for other_key, other_arc, other_event, *_ in unique.values()
        ):
            rejected["conflicting_candidates"] += 1
            continue
        candidates.append(
            dict(
                event=event.model_dump(),
                arc=arc.model_dump(),
                witnesses=witnesses,
                search_stream=("primary" if stream_index == 0 else "alternate"),
                corroborating_arc=corroborating.model_dump(),
                corroborating_counted=corroborating.id
                in {e.arc_id for e in reported_catches(sessions[1 - stream_index])},
                evidence_support=dict(
                    profile_source_motion=True,
                    primary_raw=True,
                    alternate_raw=True,
                    separately_fitted_paths=True,
                    physical_contact_verified=False,
                ),
            )
        )
    return candidates, dict(rejected)


def review_profile_catches(video: Path, primary: Path, alternate: Path, profile: Path) -> dict:
    """Generate source-bound review candidates using exactly the supplied profile.

    A new fitted flight is a review opportunity, not proof of hand contact.
    The two union fits share the enrolled observations; their original detector
    witnesses must additionally differ. Neither accepted analysis is modified.
    """
    video, primary, alternate, profile = map(Path, (video, primary, alternate, profile))
    payload = profile.read_bytes()
    enrolled = BallProfile.model_validate_json(payload)
    source_stat = video.stat()
    source_signature = (
        source_stat.st_dev,
        source_stat.st_ino,
        source_stat.st_size,
        source_stat.st_mtime_ns,
    )

    def unchanged():
        current = video.stat()
        if (
            current.st_dev,
            current.st_ino,
            current.st_size,
            current.st_mtime_ns,
        ) != source_signature:
            raise ValueError("source changed during profile review")

    digest = sha256_file(video)
    unchanged()
    timestamps = _source_frame_pts(video)
    if not timestamps:
        raise ValueError("video has no decoded source frames")
    with VideoReader(video) as reader:
        width, height = reader.info.width, reader.info.height
    first, raw_first, first_receipt = _read_run(primary, digest, timestamps, width, height)
    second, raw_second, second_receipt = _read_run(alternate, digest, timestamps, width, height)
    if first_receipt["detections_sha256"] == second_receipt["detections_sha256"]:
        raise ValueError("profile review requires two distinct original detector streams")

    def verified_frames(reader):
        for index, t, image in reader.frames():
            unchanged()
            if (
                not 0 <= index < len(timestamps)
                or abs(t - (timestamps[index] - timestamps[0])) > 0.001
                or image.shape[:2] != (height, width)
            ):
                raise ValueError(
                    "decoded source frame geometry or PTS disagrees with original source"
                )
            yield index, t, image

    with VideoReader(video) as reader:
        source = list(profile_motion_proposals(verified_frames(reader), [enrolled]))
        span = reader.decoded_span
    if span.frames != len(timestamps):
        raise ValueError("source motion and original source decode spans disagree")
    if any(
        not 0 <= p.frame_idx < len(timestamps)
        or abs(p.t - (timestamps[p.frame_idx] - timestamps[0])) > 0.001
        for p in source
    ):
        raise ValueError("profile motion proposals are off the source frame clock")
    sessions = [analyze_detections(raw_first + source), analyze_detections(raw_second + source)]
    candidates, rejected = _shortlist(
        sessions,
        [first, second],
        [raw_first, raw_second],
        source,
        width,
        height,
        enrolled.radius_fraction * min(width, height),
        timestamps,
    )
    unchanged()
    if sha256_file(video) != digest:
        raise ValueError("source changed during profile review")
    unchanged()
    proposal_digest = hashlib.sha256(
        "".join(p.model_dump_json() + "\n" for p in source).encode()
    ).hexdigest()
    return dict(
        kind="profile_flight_review",
        schema_version=1,
        search_mode="profile_assisted_missing_flights",
        profile_digest=hashlib.sha256(payload).hexdigest(),
        source_sha256=digest,
        width=width,
        height=height,
        frames_decoded=len(timestamps),
        clock="session_seconds_zero_at_first_source_pts",
        source_pts_offset_s=timestamps[0],
        primary=first_receipt,
        alternate=second_receipt,
        tolerance_px=0.02 * min(width, height),
        candidates=candidates,
        candidate_count=len(candidates),
        rejected=rejected,
        receipt=dict(
            profile=enrolled.model_dump(),
            profile_sha256=hashlib.sha256(payload).hexdigest(),
            proposal_method="symmetric_profile_motion",
            proposal_count=len(source),
            proposal_stream_sha256=proposal_digest,
            source_pts_sha256=hashlib.sha256(
                "".join(float(t).hex() + "\n" for t in timestamps).encode()
            ).hexdigest(),
            raw_streams_independently_fitted=True,
            profile_stream_shared_between_fits=True,
            fitted_report_counts=[len(reported_catches(s)) for s in sessions],
        ),
    )
