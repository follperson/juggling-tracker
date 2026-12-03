"""Validate supplied reseed provenance; hashes bind artifacts, not reviewer honesty."""

from __future__ import annotations

import math
import re

_SOURCE = ("source_sha256", "width", "height", "clock", "timestamp_mode", "source_pts_offset_s")


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("seed input requires a lowercase SHA-256")
    return value


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("seed evidence requires finite native times and coordinates")
    return value


def _box(value, gallery):
    if not isinstance(value, list) or len(value) != 4 or any(type(v) is not int for v in value):
        raise ValueError("seed input requires integer pixel bounds")
    left, top, right, bottom = value
    if not (
        0 <= left < right <= gallery["width"]
        and 0 <= top < bottom <= gallery["height"]
        and right - left >= 8
        and bottom - top >= 8
    ):
        raise ValueError("seed input bounds must fit the source and span at least 8 pixels")
    return value


def seed_inputs(
    track: dict, reviews: dict, gallery: dict, rgb_cache: dict
) -> tuple[dict, list[dict]]:
    """Resolve input regions from already validated tracks and byte-keyed reviews.

    The caller owns parsing/hashing review bytes. Native RGB digests must be cached
    for every review frame inside the gallery; detached earlier guides are allowed.
    """
    try:
        return _seed_inputs(track, reviews, gallery, rgb_cache)
    except (KeyError, TypeError, IndexError, OverflowError, AttributeError) as exc:
        raise ValueError("invalid seed input evidence") from exc


def _seed_inputs(track, reviews, gallery, rgb_cache):
    seed = track["seed"]
    index = seed["frame_idx"]
    selection = track.get("seed_selection")
    origin = track.get("seed_origin")
    if origin != "source_region":
        if selection is not None:
            raise ValueError("motion selection requires a source-region seed")
        if origin is not None:
            raise ValueError("unknown seed origin")
        if "seed_row" in track:
            row = track["seed_row"]
            if type(row) is not int or row < 0:
                raise ValueError("invalid detector seed row")
            return dict(
                kind="detector",
                seed_row=row,
                detections_sha256=_digest(track.get("detections_sha256")),
            ), []
        return dict(kind="unspecified"), []
    box = _box(track["seed_box_px"], gallery)
    expected = [
        (box[0] + box[2]) / (2 * gallery["width"]),
        (box[1] + box[3]) / (2 * gallery["height"]),
        (box[2] - box[0]) / gallery["width"],
        (box[3] - box[1]) / gallery["height"],
    ]
    if any(
        not math.isclose(_number(seed[k]), v, abs_tol=1e-12, rel_tol=0)
        for k, v in zip(("x", "y", "w", "h"), expected)
    ):
        raise ValueError("seed region bounds disagree with normalized track seed")
    selected_hash = _digest(track["seed_region_sha256"])
    entries = [dict(sha256=selected_hash, frame_idx=index, box_px=box)]
    if selection is None:
        return dict(kind="source_region"), entries
    if not isinstance(selection, dict) or selection.get("method") != "reviewed_motion_candidate":
        raise ValueError("unknown seed selection evidence")
    digest = _digest(selection["motion_review_sha256"])
    if digest not in reviews:
        raise ValueError("motion selection requires its supplied byte-matching review")
    review = reviews[digest]
    guides = guide_inputs(review, index, gallery, rgb_cache)
    frames = review["frames"]
    if frames[2]["t"] - frames[1]["t"] > 0.1 + 1e-12:
        raise ValueError("selected successor exceeds tracker clock limits")
    first = track["frames"][0]
    if (
        frames[2]["frame_idx"] != first["frame_idx"]
        or abs(frames[2]["t"] - first["t"]) > 1e-6
        or frames[2]["frame_rgb_sha256"] != first["frame_rgb_sha256"]
    ):
        raise ValueError("motion successor differs from accepted track seed pixels or time")
    candidates = review["candidates"]
    rank = selection["candidate_rank"]
    if (
        not isinstance(candidates, list)
        or type(rank) is not int
        or not 1 <= rank <= len(candidates)
    ):
        raise ValueError("motion candidate rank is absent from review")
    ranks = [c["ordinary_rank"] for c in candidates]
    # The UI exports candidate.ordinary_rank, even after projection reordering.
    motion_rank = ranks.index(rank) + 1
    candidate = candidates[motion_rank - 1]
    if _box(candidate["box_px"], gallery) != box:
        raise ValueError("selected motion candidate box differs from track seed")
    if selected_hash in {entry["sha256"] for entry in guides}:
        raise ValueError("distinct source input regions require distinct digests")
    entries.extend(guides)
    return dict(
        kind="motion_candidate",
        review_sha256=digest,
        candidate_rank=rank,
        ordinary_rank=candidate["ordinary_rank"],
        motion_rank=motion_rank,
    ), entries


def guide_inputs(review: dict, successor_index: int, gallery: dict, rgb_cache: dict) -> list[dict]:
    """Validate and count both guide regions, including reviews with no selection.

    The caller verifies the review byte digest and supplies native RGB hashes for
    all three review frames that lie inside the evaluation gallery.
    """
    try:
        return _guide_inputs(review, successor_index, gallery, rgb_cache)
    except (KeyError, TypeError, IndexError, OverflowError, AttributeError) as exc:
        raise ValueError("invalid motion guide evidence") from exc


def _guide_inputs(review, successor_index, gallery, rgb_cache):
    if type(successor_index) is not int or successor_index < 2:
        raise ValueError("motion successor requires two preceding source frames")
    if (
        not isinstance(review, dict)
        or type(review.get("schema_version")) is not int
        or review["schema_version"] != 1
        or review.get("kind") != "seed_motion_candidate_review"
        or any(review.get(k) != gallery[k] for k in _SOURCE)
    ):
        raise ValueError("motion review source or clock differs")
    frames = review["frames"]
    if not isinstance(frames, list) or len(frames) != 3:
        raise ValueError("motion review requires two guides and one successor")
    source_frames = {f["frame_idx"]: f for f in gallery["frames"]}
    for n, frame in enumerate(frames):
        i = frame["frame_idx"]
        if type(i) is not int or i < 0 or i != successor_index - 2 + n:
            raise ValueError("motion review must end on its seed with consecutive preceding guides")
        t, pts = _number(frame["t"]), _number(frame["source_pts_s"])
        if t < 0 or abs(t - (pts - gallery["source_pts_offset_s"])) > 1e-7:
            raise ValueError("motion review native clock differs")
        if n:
            gap = t - _number(frames[n - 1]["t"])
            if gap <= 0 or (n == 1 and gap > 0.1 + 1e-12):
                raise ValueError("motion review times must increase within guide clock limits")
            if (
                n == 2
                and gap > 0.1 + 1e-12
                and (
                    review.get("tracker_status") != "abstained_clock_gap"
                    or review.get("candidates") != []
                )
            ):
                raise ValueError("successor clock gap requires an empty abstained review")
        rgb = _digest(frame["frame_rgb_sha256"])
        if i in source_frames:
            source = source_frames[i]
            if (
                abs(t - source["t"]) > 1e-6
                or abs(pts - source["source_pts_s"]) > 1e-6
                or rgb_cache.get(i) != rgb
            ):
                raise ValueError("motion review frame differs from native gallery evidence")
    candidates = review["candidates"]
    if not isinstance(candidates, list):
        raise ValueError("motion candidates must be a list")
    ranks = [c["ordinary_rank"] for c in candidates]
    if any(type(r) is not int for r in ranks) or sorted(ranks) != list(range(1, len(ranks) + 1)):
        raise ValueError("motion ordinary ranks must be unique consecutive integers")
    hashes = [_digest(review[k]) for k in ("previous_region_sha256", "seed_region_sha256")]
    if len(set(hashes)) != 2:
        raise ValueError("distinct guide regions require distinct digests")
    return [
        dict(sha256=digest, frame_idx=frame["frame_idx"], box_px=_box(frame["box_px"], gallery))
        for frame, digest in zip(frames[:2], hashes)
    ]
