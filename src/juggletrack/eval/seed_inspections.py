"""Compare seeded pixel tracks with the same original-frame focal-ball review."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from juggletrack.data.review import _validated_seed_overlay
from juggletrack.eval.focal_track import VISIBLE_STATES, _checked_review
from juggletrack.eval.foreground_cohort import _seed_key
from juggletrack.eval.foreground_reviews import _read


def _inspection(path, manifest, directory, rgb_cache, *, snapshot=None):
    payload, data = _read(path) if snapshot is None else snapshot
    rows = data.get("frames")
    limit = data.get("max_frames")
    if (
        type(limit) is not int
        or limit < 1
        or not isinstance(rows, list)
        or not 1 <= len(rows) <= limit
        or not all(isinstance(row, dict) for row in rows)
    ):
        raise ValueError("invalid inspection length or max_frames")
    first = rows[0].get("frame_idx")
    if (
        type(first) is not int
        or first < 0
        or rows[0].get("status") != "seed"
        or not isinstance(data.get("seed"), dict)
    ):
        raise ValueError("inspection must start at its declared seed")
    if first not in {f["frame_idx"] for f in manifest["frames"]}:
        raise ValueError("include the seed frame in the source gallery")
    for i, row in enumerate(rows):
        status = row.get("status")
        if (
            row.get("frame_idx") != first + i
            or (i and status == "seed")
            or type(row.get("t")) not in (int, float)
            or (i and row["t"] <= rows[i - 1]["t"])
        ):
            raise ValueError("inspection frames must be consecutive with increasing native times")
        if status not in ("seed", "observed") and (
            i + 1 != len(rows) or row.get("center_px") is not None
        ):
            raise ValueError("a stopped inspection must end without an accepted center")
    last = rows[-1]
    if (
        len(rows) < limit
        and last["frame_idx"] < manifest["frames"][-1]["frame_idx"]
        and last.get("status") in ("seed", "observed")
    ):
        raise ValueError("inspection ends before the native gallery without a stop or frame limit")
    overlay = _validated_seed_overlay(
        path, manifest, directory, payload=payload, rgb_cache=rgb_cache
    )
    _, *seed_xywh = _seed_key(data)
    meta = {key: overlay[key] for key in ("tracker_report_sha256", "method")}
    meta.update(seed_frame=first, seed_xywh=seed_xywh, max_frames=limit)
    return meta, {row["frame_idx"]: row for row in rows}


def _score_inputs(manifest, labels):
    gallery, review, hashes = _checked_review(manifest, labels)
    directory = manifest.parent.resolve()
    for frame in gallery.frames:
        if Path(frame.image).name != frame.image or (directory / frame.image).resolve().parent != directory:
            raise ValueError("frame image must be a local gallery file")
    return gallery, review, hashes


def score_seed_inspections(
    manifest: Path, labels: Path, inspection: Path, *, radius_px: float, compare: Path | None = None
) -> dict:
    """Score one or two same-seed-frame reports on their common requested horizon."""
    if not math.isfinite(radius_px) or radius_px <= 0:
        raise ValueError("radius_px must be finite and positive")
    gallery, review, hashes = _score_inputs(manifest, labels)
    source = gallery.model_dump()
    directory = manifest.parent.resolve()
    rgb_cache = {}
    tracks = {"primary": _inspection(inspection, source, directory, rgb_cache)}
    if compare is not None:
        tracks["comparison"] = _inspection(compare, source, directory, rgb_cache)
    seed = tracks["primary"][0]["seed_frame"]
    if any(meta["seed_frame"] != seed for meta, _ in tracks.values()):
        raise ValueError("inspections must start on the same seed frame")
    end = seed + min(meta["max_frames"] for meta, _ in tracks.values())
    totals = {name: dict(matched=0, outside_radius=0, missing=0) for name in tracks}
    exclusions = Counter()
    changes = Counter()
    frames = []
    for mark in review.frames:
        i = mark.frame_idx
        if i == seed:
            excluded = "seed"
        elif not seed < i < end:
            excluded = "outside_requested_window"
        elif mark.center_origin == "confirmed_tracker":
            excluded = "confirmed_tracker"
        elif mark.state not in VISIBLE_STATES:
            excluded = mark.state or "unreviewed"
        else:
            excluded = None
        if excluded:
            exclusions[excluded] += 1
        reference = (
            [mark.center.x * review.width, mark.center.y * review.height]
            if mark.center is not None
            else None
        )
        frame = dict(
            frame_idx=i, t=mark.t, state=mark.state, reference_px=reference, excluded=excluded
        )
        for name, (_, rows) in tracks.items():
            row = rows.get(i)
            center = row.get("center_px") if row else None
            error = (
                math.dist(reference, center)
                if reference is not None and center is not None
                else None
            )
            score = None
            if excluded is None:
                if error is None:
                    score = "missing"
                else:
                    score = "matched" if error <= radius_px else "outside_radius"
                totals[name][score] += 1
            frame[name] = dict(
                status=row["status"] if row else None,
                center_px=center,
                distance_px=error,
                score=score,
            )
        if compare is not None and excluded is None:
            changes[frame["primary"]["score"], frame["comparison"]["score"]] += 1
        frames.append(frame)
    evidence = review.model_evidence or {}
    for meta, _ in tracks.values():
        meta["overlay_in_reference_review"] = meta["tracker_report_sha256"] == evidence.get(
            "tracker_report_sha256"
        )
    return dict(
        schema_version=1,
        metric="seeded_track_native_center_agreement",
        source_sha256=review.source_sha256,
        focal_id=review.focal_id,
        review_method=review.review_method,
        manifest_sha256=hashes[manifest],
        review_sha256=hashes[labels],
        width=review.width,
        height=review.height,
        radius_px=radius_px,
        seed_frame=seed,
        requested_end_exclusive=end,
        inspections={name: meta for name, (meta, _) in tracks.items()},
        totals=totals,
        excluded=dict(exclusions),
        transitions=[
            dict(primary=a, comparison=b, frames=n) for (a, b), n in sorted(changes.items())
        ],
        frames=frames,
    )
