"""Audit an ordinary pixel track and its chronological reviewer-supplied restarts."""

from __future__ import annotations

from collections import Counter
import hashlib
import math
from pathlib import Path

from juggletrack.data.review import _gallery_frame_rgb
from juggletrack.eval.focal_track import VISIBLE_STATES
from juggletrack.eval.foreground_reviews import _read
from juggletrack.eval.seed_chain_evidence import guide_inputs, seed_inputs
from juggletrack.eval.seed_inspections import _inspection, _score_inputs


def _outcome(rows, index, reference):
    row = rows.get(index, {})
    status = row.get("status")
    center = row.get("center_px") if status == "observed" else None
    error = math.dist(center, reference) if center is not None and reference is not None else None
    return dict(status=status, center_px=center, distance_px=error)


def _classify(outcome, radius):
    distance = outcome["distance_px"]
    if distance is None:
        return "missing"
    return "matched" if distance <= radius else "outside_radius"


def _record_region(regions, entry, **use):
    region = regions.setdefault(entry["sha256"], dict(**entry, uses=[]))
    if any(region[k] != entry[k] for k in ("frame_idx", "box_px")):
        raise ValueError("the same region digest describes different source geometry")
    region["uses"].append(use)


def _prepare_segments(paths, review_paths, declined_paths, source, directory):
    images = {f["frame_idx"]: f for f in source["frames"]}
    cache = {}
    reviews = {}
    for path in review_paths:
        raw, data = _read(path)
        reviews[hashlib.sha256(raw).hexdigest()] = data
    used_reviews = set()
    regions = {}
    segments = []
    for path in paths:
        raw, track = _read(path)
        meta, rows = _inspection(path, source, directory, cache, snapshot=(raw, track))
        start = meta["seed_frame"]
        if segments and start <= segments[-1][0]["seed_frame"]:
            raise ValueError("supply distinct track starts in strictly increasing frame order")
        if track.get("seed_selection") is not None:
            # A guide can fall in the gap between a stopped track and a later restart.
            for index in (start - 2, start - 1):
                if index in images:
                    _gallery_frame_rgb(images[index], source, directory, cache)
        seed, inputs = seed_inputs(track, reviews, source, cache)
        if "review_sha256" in seed:
            used_reviews.add(seed["review_sha256"])
        meta["seed_input"] = seed
        for position, entry in enumerate(inputs):
            _record_region(
                regions, entry, segment=len(segments), role="seed" if position == 0 else "guide"
            )
        segments.append((meta, rows))
    if used_reviews != reviews.keys():
        raise ValueError("a supplied motion review belongs to none of the selected seeds")
    # An explicitly declined gallery documents effort even though it supplied no new track.
    # Anchor it to an original input of this chain, not to another declined gallery.
    anchors = set(regions)
    declined = {}
    for path in declined_paths:
        raw, data = _read(path)
        digest = hashlib.sha256(raw).hexdigest()
        if digest in used_reviews or digest in declined:
            raise ValueError("motion review listed as both selected and declined or declined twice")
        frames = data.get("frames")
        if not isinstance(frames, list) or len(frames) != 3 or not isinstance(frames[-1], dict):
            raise ValueError("invalid declined motion review frames")
        index = frames[-1].get("frame_idx")
        if type(index) is not int or index not in images:
            raise ValueError("declined motion successor must occur in the labeled gallery")
        for i in range(index - 2, index + 1):
            if i in images:
                _gallery_frame_rgb(images[i], source, directory, cache)
        inputs = guide_inputs(data, index, source, cache)
        if not any(e["sha256"] in anchors for e in inputs):
            raise ValueError("declined motion review must share a source region with this chain")
        for entry in inputs:
            _record_region(regions, entry, declined_review_sha256=digest, role="guide")
        declined[digest] = dict(
            review_sha256=digest,
            frame_idx=index,
            candidates=len(data["candidates"]),
            tracker_status=data.get("tracker_status"),
        )
    return segments, list(regions.values()), list(declined.values())


def score_seed_chain(
    manifest: Path,
    labels: Path,
    tracks: list[Path],
    *,
    radius_px: float,
    motion_reviews=(),
    declined_reviews=(),
    through_frame: int | None = None,
):
    """Compare ordinary observations with a sequence of reviewed restarts on a shared horizon."""
    if not tracks or not math.isfinite(radius_px) or radius_px <= 0:
        raise ValueError("supply at least one inspection and a finite positive radius")
    gallery, review, hashes = _score_inputs(manifest, labels)
    segments, regions, declined = _prepare_segments(
        tracks, motion_reviews, declined_reviews, gallery.model_dump(), manifest.parent
    )
    initial, baseline = segments[0]
    start = initial["seed_frame"]
    last = min(start + initial["max_frames"] - 1, gallery.frames[-1].frame_idx)
    if through_frame is not None:
        if type(through_frame) is not int or not start <= through_frame <= last:
            raise ValueError(
                "requested last frame must lie in the original inspection and source gallery window"
            )
        last = through_frame
    starts = {meta["seed_frame"]: n for n, (meta, _) in enumerate(segments)}
    if any(i > last for i in starts):
        raise ValueError("all restarts must fall within the shared scoring window")
    if any(not start <= item["frame_idx"] <= last for item in declined):
        raise ValueError("declined successor must fall within the shared scoring window")
    roles = ("initial_only", "with_restarts")
    totals = {k: dict(matched=0, outside_radius=0, missing=0) for k in roles}
    all_visible = {role: counts.copy() for role, counts in totals.items()}
    by_state = {}
    unscored_observations = {k: Counter() for k in roles}
    changes = Counter()
    exclusions = Counter()
    guides = {r["frame_idx"] for r in regions if any(u["role"] == "guide" for u in r["uses"])}
    frames = []
    active = 0
    for mark in review.frames:
        i = mark.frame_idx
        if not start <= i <= last:
            continue
        reference = (
            [mark.center.x * review.width, mark.center.y * review.height]
            if mark.center is not None
            else None
        )
        excluded = None
        if mark.center_origin == "confirmed_tracker":
            excluded = "confirmed_tracker"
        elif mark.state not in VISIBLE_STATES:
            excluded = mark.state or "unreviewed"

        # Preserve what was discarded even when a correction happens on a wrong observation.
        independent_visible = excluded is None and i > start
        replaced = None
        if i in starts:
            if i != start:
                replaced = _outcome(segments[active][1], i, reference)
                replaced["score"] = None if excluded else _classify(replaced, radius_px)
            active = starts[i]
            excluded = "initial_seed" if i == start else "restart_seed"
        row = dict(
            frame_idx=i,
            t=mark.t,
            source_pts_s=mark.source_pts_s,
            state=mark.state,
            center_origin=mark.center_origin,
            reference_px=reference,
            segment=active,
            guide_input=i in guides,
            excluded=excluded,
            replaced=replaced,
        )
        if excluded:
            exclusions[excluded] += 1
        for role, observations in zip(roles, (baseline, segments[active][1])):
            point = _outcome(observations, i, reference)
            if independent_visible:
                before_choice = (
                    replaced if replaced is not None and role == "with_restarts" else point
                )
                score = _classify(before_choice, radius_px)
                all_visible[role][score] += 1
                if mark.state not in by_state:
                    by_state[mark.state] = {
                        k: dict(matched=0, outside_radius=0, missing=0) for k in roles
                    }
                by_state[mark.state][role][score] += 1
            point["score"] = None if excluded else _classify(point, radius_px)
            if not excluded:
                totals[role][point["score"]] += 1
            elif point["status"] == "observed":
                unscored_observations[role][excluded] += 1
            row[role] = point
        if not excluded:
            changes[row["initial_only"]["score"], row["with_restarts"]["score"]] += 1
        frames.append(row)

    return dict(
        schema_version=1,
        metric="reviewed_restart_center_agreement",
        source_sha256=review.source_sha256,
        manifest_sha256=hashes[manifest],
        review_sha256=hashes[labels],
        review_method=review.review_method,
        focal_id=review.focal_id,
        width=review.width,
        height=review.height,
        radius_px=radius_px,
        first_frame=start,
        last_frame=last,
        segments=[meta for meta, _ in segments],
        restarts=len(segments) - 1,
        distinct_region_artifacts=len(regions),
        regions=regions,
        declined_reviews=declined,
        totals=totals,
        all_visible_before_correction=all_visible,
        before_correction_by_state=by_state,
        reference_overlay_sha256=(review.model_evidence or {}).get("tracker_report_sha256"),
        excluded=dict(exclusions),
        unscored_observations=unscored_observations,
        transitions=[
            dict(initial=a, after_restarts=b, frames=n) for (a, b), n in sorted(changes.items())
        ],
        frames=frames,
    )
