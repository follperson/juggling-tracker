"""Evaluate continuity of one source-reviewed ball after a single annotated seed."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from juggletrack.eval.reviewed_centers import same_frame_time


class _Fields(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)


class _Frame(_Fields):
    frame_idx: int = Field(ge=0)
    t: float = Field(ge=0)
    source_pts_s: float
    offset_s: float
    image: str


class _Gallery(_Fields):
    schema_version: Literal[1]
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    clock: Literal["session_seconds_zero_at_first_source_pts"]
    timestamp_mode: Literal["ffprobe_frame_pts_no_fallback"]
    source_pts_offset_s: float
    target_t: float = Field(ge=0)
    frames: list[_Frame] = Field(min_length=1)


class _Center(_Fields):
    x: float = Field(ge=0, lt=1)
    y: float = Field(ge=0, lt=1)


VISIBLE_STATES = ("airborne", "held", "falling")


class _Palm(_Fields):
    state: Literal["visible", "occluded", "uncertain"] | None
    center: _Center | None

    @model_validator(mode="after")
    def visible_center(self):
        if (self.state == "visible") != (self.center is not None):
            raise ValueError("only a visible palm has a center")
        return self


class _Mark(_Frame):
    palm: _Palm | None = None
    state: Literal["airborne", "held", "falling", "uncertain", "occluded"] | None
    center: _Center | None
    center_origin: Literal["confirmed_tracker"] | None = None

    @model_validator(mode="after")
    def consistent_center(self):
        if self.state in VISIBLE_STATES and self.center is None:
            raise ValueError("a visible ball needs a center")
        if self.state in (None, "occluded") and self.center is not None:
            raise ValueError("an unreviewed or occluded frame cannot have a center")
        return self


class _Review(_Gallery):
    schema_version: Literal[1, 2]
    receiving_hand: Literal["screen_left", "screen_right", "unknown"] | None = None
    kind: Literal["focal_flight_review"]
    focal_id: str = Field(min_length=1, max_length=120)
    review_method: Literal["human", "model_assisted", "synthetic"]
    model_evidence: dict[str, Any] | None = None
    frames: list[_Mark] = Field(min_length=1)

    @model_validator(mode="after")
    def consistent_hand_review(self):
        if self.schema_version == 2:
            if self.receiving_hand is None or any(f.palm is None for f in self.frames):
                raise ValueError(
                    "a paired review needs a receiving hand and palm entry on every frame"
                )
        elif "receiving_hand" in self.model_fields_set or any(
            "palm" in f.model_fields_set for f in self.frames
        ):
            raise ValueError("receiving palm annotations require review schema version 2")
        return self

    @model_validator(mode="after")
    def confirmed_centers_match_overlay(self):
        tagged = {f.frame_idx: f for f in self.frames if f.center_origin == "confirmed_tracker"}
        if not tagged:
            return self
        if self.review_method == "human" or self.model_evidence is None:
            raise ValueError("confirmed centers require an assisted review with model evidence")
        evidence = self.model_evidence
        source_keys = ("source_sha256", "width", "height", "clock", "timestamp_mode", "source_pts_offset_s")
        if (evidence.get("kind") != "experimental_pixel_track_overlay"
                or any(evidence.get(key) != getattr(self, key) for key in source_keys)
                or type(evidence.get("width")) is not int or type(evidence.get("height")) is not int
                or type(evidence.get("source_pts_offset_s")) not in (float, int)
                or not isinstance(evidence.get("tracker_report_sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", evidence["tracker_report_sha256"])):
            raise ValueError("confirmed tracker evidence source, clock or report digest is invalid")
        if not isinstance(evidence.get("frames"), list):
            raise ValueError("confirmed tracker evidence frames are missing")
        seen = set()
        for row in evidence["frames"]:
            if not isinstance(row, dict) or type(row.get("frame_idx")) is not int:
                raise ValueError("invalid model evidence frame")
            index = row["frame_idx"]
            if index in seen:
                raise ValueError("duplicate model evidence frame")
            seen.add(index)
            if index not in tagged:
                continue
            frame = tagged[index]
            if (frame.state not in VISIBLE_STATES or row.get("status") != "observed"
                    or _Center.model_validate(row.get("center")) != frame.center
                    or row.get("source_pts_s", frame.source_pts_s) != frame.source_pts_s
                    or row.get("t", frame.t) != frame.t):
                raise ValueError("confirmed tracker center lacks matching observed model evidence")
        if not tagged.keys() <= seen:
            raise ValueError("confirmed tracker center is missing its model evidence frame")
        return self

    @field_validator("focal_id")
    @classmethod
    def named_flight(cls, value):
        if not value.strip():
            raise ValueError("focal ID must name a ball or flight")
        return value


class _Point(_Fields):
    frame_idx: int = Field(ge=0)
    t: float = Field(ge=0)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    track_id: int = Field(ge=0)


class _Source(_Fields):
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    clock: Literal["session_seconds_zero_at_first_source_pts"]


class _Metadata(_Fields):
    source_video: _Source | None = None


class _Tracks(_Fields):
    schema_version: Literal[1]
    purpose: Literal["review_identities_not_catch_events"]
    points: list[_Point]
    meta: _Metadata = Field(default_factory=_Metadata)


def _read_hashed(path, model, *, snapshots=None):
    if snapshots is None:
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
    else:
        if path not in snapshots:
            data = path.read_bytes()
            snapshots[path] = data, hashlib.sha256(data).hexdigest()
        data, digest = snapshots[path]
    return model.model_validate_json(data), digest


def _checked_review(manifest: Path, labels: Path, *, snapshots=None):
    """Validate matching source-clock frames, optionally reusing single-read snapshots."""
    gallery, manifest_digest = _read_hashed(manifest, _Gallery, snapshots=snapshots)
    review, review_digest = _read_hashed(labels, _Review, snapshots=snapshots)
    # The gallery format remains v1 for both kinds of portable review.
    if gallery != _Gallery.model_validate({**review.model_dump(), "schema_version": 1}):
        raise ValueError(
            "review source, clock, or frame selection differs from the gallery manifest"
        )
    if any(
        b.frame_idx != a.frame_idx + 1 or b.t <= a.t
        for a, b in zip(gallery.frames, gallery.frames[1:])
    ):
        raise ValueError("gallery frames must be consecutive and in source-clock order")
    for f in gallery.frames:
        if (
            abs(f.t - (f.source_pts_s - gallery.source_pts_offset_s)) > 1e-7
            or abs(f.offset_s - (f.t - gallery.target_t)) > 1e-7
        ):
            raise ValueError(f"inconsistent source clock at gallery frame {f.frame_idx}")

    return gallery, review, {manifest: manifest_digest, labels: review_digest}


def reception_motion(manifest: Path, labels: Path) -> dict:
    """Measure the ball relative to the receiving palm on consecutively reviewed source frames."""
    _, review, hashes = _checked_review(manifest, labels)
    if review.schema_version != 2:
        raise ValueError("reception motion needs a version 2 review with receiving palm marks")
    rows = []
    previous = None
    for frame in review.frames:
        row = {
            "frame_idx": frame.frame_idx,
            "t": frame.t,
            "ball_state": frame.state,
            "palm_state": frame.palm.state,
            "offset_px": None,
            "distance_px": None,
            "relative_velocity_px_s": None,
        }
        rows.append(row)
        if frame.state not in VISIBLE_STATES or frame.palm.center is None:
            previous = None
            continue
        x = (frame.center.x - frame.palm.center.x) * review.width
        y = (frame.center.y - frame.palm.center.y) * review.height
        row.update(offset_px={"x": x, "y": y}, distance_px=math.hypot(x, y))
        if previous:
            last_t, last_x, last_y = previous
            dt = frame.t - last_t
            row["relative_velocity_px_s"] = {"x": (x - last_x) / dt, "y": (y - last_y) / dt}
        previous = frame.t, x, y
    return {
        "schema_version": 1,
        "focal_id": review.focal_id,
        "receiving_hand": review.receiving_hand,
        "review_method": review.review_method,
        "source_sha256": review.source_sha256,
        "manifest_sha256": hashes[manifest],
        "review_sha256": hashes[labels],
        "width": review.width,
        "height": review.height,
        "coordinate_system": "ball_minus_palm_x_right_y_down",
        "paired_frames": sum(r["offset_px"] is not None for r in rows),
        "frames": rows,
    }


def score_focal_track(
    manifest: Path, labels: Path, tracks: Path, *, radius_px: float, seed_frame: int | None = None
) -> dict:
    """Freeze one ID on a declared frame and score later definite centers."""
    if not math.isfinite(radius_px) or radius_px <= 0:
        raise ValueError("radius must be finite and positive")
    gallery, review, hashes = _checked_review(manifest, labels)
    points, hashes[tracks] = _read_hashed(tracks, _Tracks)
    source = points.meta.source_video
    if source and source != _Source.model_validate(gallery.model_dump()):
        raise ValueError(
            "track export identifies a different source recording, dimensions or clock"
        )
    frames = {r.frame_idx: r for r in review.frames}
    observed = defaultdict(dict)
    for point in points.points:
        frame = frames.get(point.frame_idx)
        if frame is None:
            continue
        if not same_frame_time(frame.t, point.t):
            raise ValueError(f"track timestamp disagrees at frame {point.frame_idx}")
        if point.track_id in observed[point.frame_idx]:
            raise ValueError(f"repeated track ID {point.track_id} at frame {point.frame_idx}")
        observed[point.frame_idx][point.track_id] = point

    if seed_frame is None:
        seed_frame = next((r.frame_idx for r in review.frames if r.state in VISIBLE_STATES), None)
    elif seed_frame not in frames or frames[seed_frame].state not in VISIBLE_STATES:
        raise ValueError("seed frame must have a definite reviewed center")

    seed_candidates = []
    rows = []
    seed_id = None
    seed_status = "no_visible_center"
    totals = Counter()
    post_seed_candidate_counts = Counter()
    by_state = {state: Counter() for state in VISIBLE_STATES}
    for mark in review.frames:
        fixed = observed[mark.frame_idx].get(seed_id)
        row = {
            "frame_idx": mark.frame_idx,
            "t": mark.t,
            "state": mark.state,
            "reviewed_center": mark.center.model_dump() if mark.center else None,
            "fixed_id_center": {"x": fixed.x, "y": fixed.y} if fixed else None,
        }
        rows.append(row)
        if mark.state not in VISIBLE_STATES:
            continue
        distances = {
            i: math.hypot(
                (p.x - mark.center.x) * review.width, (p.y - mark.center.y) * review.height
            )
            for i, p in observed[mark.frame_idx].items()
        }
        within_radius_track_ids = sorted(
            (i for i, distance in distances.items() if distance <= radius_px),
            key=lambda i: (distances[i], i),
        )
        row["within_radius_track_ids"] = within_radius_track_ids
        nearest = min(distances.values(), default=None)
        inside = nearest is not None and nearest <= radius_px
        totals["visible"] += 1
        totals["any_center_matches"] += int(inside)
        nearest_ids = sorted(i for i, distance in distances.items() if distance == nearest)
        row.update(
            nearest_distance_px=nearest, nearest_track_ids=nearest_ids, any_center_match=inside
        )
        if mark.frame_idx == seed_frame:
            # Freeze every admissible ID here, before observing its later coverage.
            seed_candidates.extend({
                "track_id": track_id, "distance_px": distances[track_id],
                "counts": {"matched": 0, "outside_radius": 0, "missing": 0},
            } for track_id in within_radius_track_ids)
            seed_status = "no_match"
            if inside:
                seed_status = "ambiguous" if len(nearest_ids) > 1 else "matched"
                if seed_status == "matched":
                    seed_id = nearest_ids[0]
                    fixed = observed[mark.frame_idx][seed_id]
                    row["fixed_id_center"] = {"x": fixed.x, "y": fixed.y}
            row["seed_status"] = seed_status
        elif mark.frame_idx > seed_frame:
            post_seed_candidate_counts[
                "none" if not within_radius_track_ids else
                "one" if len(within_radius_track_ids) == 1 else "multiple"
            ] += 1
            for candidate in seed_candidates:
                candidate_distance = distances.get(candidate["track_id"])
                candidate_status = (
                    "missing" if candidate_distance is None else
                    "matched" if candidate_distance <= radius_px else "outside_radius"
                )
                candidate["counts"][candidate_status] += 1
            distance = distances.get(seed_id)
            if seed_id is None:
                status = "unseeded"
            elif distance is None:
                status = "missing"
            elif distance <= radius_px:
                status = "matched"
            else:
                status = "outside_radius"
            row.update(fixed_id_distance_px=distance, fixed_id_status=status)
            by_state[mark.state][status] += 1
            totals["post_seed_visible"] += 1
            totals["post_seed_any_center_matches"] += int(inside)
            totals[status] += 1

    counts = {
        k: totals[k]
        for k in (
            "visible",
            "any_center_matches",
            "post_seed_visible",
            "post_seed_any_center_matches",
            "matched",
            "outside_radius",
            "missing",
            "unseeded",
        )
    }
    denominator = totals["post_seed_visible"]
    coverage = totals["matched"] / denominator if seed_id is not None and denominator else None
    for candidate in seed_candidates:
        candidate["fixed_id_coverage"] = (
            candidate["counts"]["matched"] / denominator if denominator else None
        )
    coverages = [c["fixed_id_coverage"] for c in seed_candidates] if denominator else []
    seed_sensitivity = {
        "status": (
            "no_visible_center" if seed_frame is None else
            "no_candidates" if not seed_candidates else
            "multiple_candidates" if len(seed_candidates) > 1 else "unique_candidate"
        ),
        "radius_px": radius_px,
        "post_seed_visible": denominator,
        "candidates": seed_candidates,
        "coverage_min": min(coverages, default=None),
        "coverage_max": max(coverages, default=None),
    }
    return {
        "seed_sensitivity": seed_sensitivity,
        "source_binding": "video_and_clock_checked" if source else "unbound_source",
        "fixed_id_coverage": coverage,
        "schema_version": 1,
        "focal_id": review.focal_id,
        "review_method": review.review_method,
        "source_sha256": review.source_sha256,
        "manifest_sha256": hashes[manifest],
        "review_sha256": hashes[labels],
        "tracks_sha256": hashes[tracks],
        "radius_px": radius_px,
        "seed": {"frame_idx": seed_frame, "track_id": seed_id, "status": seed_status},
        "counts": counts,
        "post_seed_candidate_counts": {
            key: post_seed_candidate_counts[key] for key in ("none", "one", "multiple")
        },
        "post_seed_by_state": by_state,
        "frames": rows,
    }


def score_focal_proposals(
    video: Path, manifest: Path, labels: Path, detections: Path, *,
    radius_px: float, min_conf: float = 0.0, nearest: int = 3,
) -> dict:
    """Measure raw detector availability near one marked ball, without assigning IDs.

    Other proposals are not false positives: the review labels only one ball.
    Missing rows cannot distinguish no proposal from an uninferred source frame.
    """
    import io

    from juggletrack.pipeline.offline import parse_detections_jsonl
    from juggletrack.pipeline.source_binding import check_detector_source
    from juggletrack.tracking.export import _checked_video
    from juggletrack.types import Detection

    if not math.isfinite(radius_px) or radius_px <= 0:
        raise ValueError("radius must be finite and positive")
    if not math.isfinite(min_conf) or not 0 <= min_conf <= 1:
        raise ValueError("confidence must be finite and between 0 and 1")
    if type(nearest) is not int or nearest < 1:
        raise ValueError("nearest must be a positive integer")
    gallery, review, hashes = _checked_review(manifest, labels)
    payload = detections.read_bytes()
    hashes[detections] = hashlib.sha256(payload).hexdigest()
    binding = check_detector_source(detections, video, detections_sha256=hashes[detections])
    proposals = parse_detections_jsonl(io.BytesIO(payload), detections)
    if any(p.frame_idx < 0 or p.t < 0 or not 0 <= p.x <= 1 or not 0 <= p.y <= 1
           or not 0 <= p.confidence <= 1 or p.w < 0 or p.h < 0 for p in proposals):
        raise ValueError("invalid raw proposal coordinates, time, frame or confidence")
    # Check every saved proposal and every reviewed frame on the decoded source
    # clock, including frames that have no detector rows. The extra clock markers
    # are used only for validation, never for coverage or proposal counts.
    clocks = [Detection(frame_idx=f.frame_idx, t=f.t, x=0., y=0.) for f in gallery.frames]
    source = _checked_video(video, proposals + clocks)
    if _Source.model_validate(source) != _Source.model_validate(gallery.model_dump()):
        raise ValueError("gallery identifies a different source recording, dimensions or clock")
    by_frame = defaultdict(list)
    for index, proposal in enumerate(proposals):
        by_frame[proposal.frame_idx].append((index, proposal))

    rows = []
    states = {state: {"scored": 0, "matched": 0} for state in VISIBLE_STATES}
    for mark in review.frames:
        raw = by_frame[mark.frame_idx]
        eligible = [(i, p) for i, p in raw if p.confidence >= min_conf]
        row = {"frame_idx": mark.frame_idx, "t": mark.t, "state": mark.state,
               "reviewed_center": mark.center.model_dump() if mark.center else None,
               "raw_proposals": len(raw), "eligible_proposals": len(eligible),
               "nearest_proposals": [], "matched": None, "status": "unscored"}
        rows.append(row)
        if mark.state not in VISIBLE_STATES:
            continue
        candidates = []
        for index, proposal in eligible:
            dx = (proposal.x - mark.center.x) * review.width
            dy = (proposal.y - mark.center.y) * review.height
            candidates.append({"source_row": index, "center": {"x": proposal.x, "y": proposal.y},
                               "confidence": proposal.confidence,
                               "offset_px": {"x": dx, "y": dy}, "distance_px": math.hypot(dx, dy)})
        candidates.sort(key=lambda p: (p["distance_px"], p["source_row"]))
        matched = bool(candidates and candidates[0]["distance_px"] <= radius_px)
        row.update(nearest_proposals=candidates[:nearest], matched=matched,
                   status=("matched" if matched else "outside_radius" if candidates else
                           "below_confidence" if raw else "no_saved_proposals"))
        states[mark.state]["scored"] += 1
        states[mark.state]["matched"] += int(matched)
    for counts in states.values():
        counts["unmatched"] = counts["scored"] - counts["matched"]
        counts["coverage"] = counts["matched"] / counts["scored"] if counts["scored"] else None
    # A hidden or uncertain frame breaks the interval on both sides.
    intervals = []
    for matched_run, consecutive in groupby(rows, key=lambda row: row["matched"]):
        if matched_run is None:
            continue
        segment = list(consecutive)
        first, last = segment[0], segment[-1]
        intervals.append({
            "matched": matched_run, "frames": len(segment),
            "first_frame": first["frame_idx"], "last_frame": last["frame_idx"],
            "first_t": first["t"], "last_t": last["t"],
        })
    scored = sum(c["scored"] for c in states.values())
    matched = sum(c["matched"] for c in states.values())
    return {
        "schema_version": 1, "metric": "focal_raw_proposal_coverage",
        "focal_id": review.focal_id, "review_method": review.review_method,
        "source_sha256": source["source_sha256"], "width": review.width, "height": review.height,
        "source_clock_check": "video_and_reviewed_frames_checked",
        "detector_source_binding": binding,
        "manifest_sha256": hashes[manifest], "review_sha256": hashes[labels],
        "detections_sha256": hashes[detections], "radius_px": radius_px,
        "min_conf": min_conf, "nearest": nearest,
        "coordinate_system": "proposal_minus_reviewed_x_right_y_down_source_pixels",
        "source_row_indexing": "zero_based_nonempty_detection_rows",
        "counts": {"reviewed": len(rows), "scored": scored, "matched": matched,
                   "unmatched": scored - matched, "unscored": len(rows) - scored},
        "coverage": matched / scored if scored else None, "by_state": states,
        "coverage_intervals": intervals,
        "unmatched_frames": [r["frame_idx"] for r in rows if r["matched"] is False],
        "unscored_frames": [r["frame_idx"] for r in rows if r["matched"] is None],
        "frames": rows,
    }


def compare_focal_proposals(primary: dict, alternate: dict) -> dict:
    """Compare nearby raw observations on the exact same marked source frames."""
    keys = ("source_sha256", "manifest_sha256", "review_sha256", "radius_px", "min_conf")
    if any(primary[k] != alternate[k] for k in keys):
        raise ValueError("detector comparison requires the same source, review and scoring settings")
    groups = {"both": [], "primary_only": [], "alternate_only": [], "neither": [], "unscored": []}
    categories = {(True, True): "both", (True, False): "primary_only",
                  (False, True): "alternate_only", (False, False): "neither",
                  (None, None): "unscored"}
    for a, b in zip(primary["frames"], alternate["frames"], strict=True):
        if a["frame_idx"] != b["frame_idx"] or (a["matched"], b["matched"]) not in categories:
            raise ValueError("detector comparison frame identity or eligibility differs")
        groups[categories[a["matched"], b["matched"]]].append(a["frame_idx"])
    return dict(alternate_detections_sha256=alternate["detections_sha256"],
                alternate_source_binding=alternate["detector_source_binding"],
                alternate_counts=alternate["counts"], frames=groups,
                either_matched=primary["counts"]["matched"] + len(groups["alternate_only"]),
                scored=primary["counts"]["scored"])
