"""Detection visibility along label-derived flights, independent of the event core.

Assign each prediction once per frame against *all* visible labelled balls,
including held balls. Only then select the complete, caught reference flights.
Missing labels are unjudged, break miss streaks and are reported separately.
This measures localization continuity, not persistent predicted identities.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from juggletrack.eval.detection_metrics import match_centers
from juggletrack.eval.flight_reference import FlightReference
from juggletrack.types import Detection


def score_flight_continuity(
    reference: FlightReference, trajectories: Sequence[Sequence[Detection]],
    predictions: Sequence[Detection], *, width: int, height: int, fps: float,
    frame_count: int, tolerance_px: float,
) -> dict:
    """Score visible source frames within each counted flight, inclusively.

    ``longest_miss_s`` is the number of consecutive labelled-but-unmatched
    source frames divided by fps. It includes leading/trailing misses but
    never bridges an unlabelled frame. ``unlabelled_frames`` exposes such
    uncertainty rather than crediting an invisible target as detected.
    """
    if width <= 0 or height <= 0 or frame_count <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("dimensions, frame_count and fps must be positive")
    if not math.isfinite(tolerance_px) or tolerance_px <= 0:
        raise ValueError("tolerance_px must be finite and positive")
    targets = defaultdict(list)
    predicted = defaultdict(list)
    tracks = []

    def validate(d):
        if (not 0 <= d.frame_idx < frame_count or not math.isfinite(d.x)
                or not math.isfinite(d.y) or not math.isfinite(d.t)
                or abs(d.t - d.frame_idx / fps) > 0.001):
            raise ValueError(f"invalid center or source clock at frame {d.frame_idx}")

    for ball, track in enumerate(trajectories):
        by_frame = {}
        for d in track:
            validate(d)
            if d.frame_idx in by_frame:
                raise ValueError(f"duplicate label for ball {ball} at frame {d.frame_idx}")
            by_frame[d.frame_idx] = d
            targets[d.frame_idx].append((ball, d))
        tracks.append(by_frame)
    for d in predictions:
        validate(d)
        predicted[d.frame_idx].append(d)
    matched = set()
    for idx, labels in targets.items():
        pairs = match_centers(
            [(d.x * width, d.y * height) for d in predicted[idx]],
            [(d.x * width, d.y * height) for _, d in labels], tolerance_px,
        )
        matched.update((labels[gi][0], idx) for _, gi, _ in pairs)

    rows = []
    for flight_idx, f in enumerate(reference.flights):
        if not f.counts:
            continue
        if not 0 <= f.ball < len(tracks):
            raise ValueError("reference ball is absent from trajectories")
        first = math.ceil(f.launch_t * fps - 1e-9)
        last = math.floor(f.landing_t * fps + 1e-9)
        if first < 0 or last >= frame_count or first > last:
            raise ValueError("reference flight lies outside source frames")
        observed = hits = unknown = streak = longest = 0
        longest_start = None
        ascending = [0, 0]
        descending = [0, 0]
        for idx in range(first, last + 1):
            if idx not in tracks[f.ball]:
                unknown += 1
                streak = 0
                continue
            observed += 1
            hit = (f.ball, idx) in matched
            hits += hit
            phase = ascending if idx / fps <= f.apex_t else descending
            phase[0] += 1
            phase[1] += hit
            streak = 0 if hit else streak + 1
            if streak > longest:
                longest = streak
                longest_start = idx - streak + 1
        rows.append({
            "flight_idx": flight_idx, "ball": f.ball, "apex_t": f.apex_t,
            "launch_t": f.launch_t, "landing_t": f.landing_t,
            "source_frames": last - first + 1, "visible_frames": observed,
            "matched_frames": hits, "unlabelled_frames": unknown,
            "visible_recall": hits / observed if observed else None,
            "ascending_visible": ascending[0], "ascending_matched": ascending[1],
            "descending_visible": descending[0], "descending_matched": descending[1],
            "longest_miss_frames": longest, "longest_miss_s": longest / fps,
            "longest_miss_start_frame": longest_start,
        })
    visible = sum(r["visible_frames"] for r in rows)
    hits = sum(r["matched_frames"] for r in rows)
    return {
        "metric": "within_flight_center_continuity", "tolerance_px": tolerance_px,
        "reference_trusted": reference.trusted, "flights": len(rows),
        "visible_frames": visible, "matched_frames": hits,
        "unlabelled_frames": sum(r["unlabelled_frames"] for r in rows),
        "visible_recall": hits / visible if visible else None,
        "fully_matched_flights": sum(r["matched_frames"] == r["source_frames"] for r in rows),
        "longest_miss_s": max((r["longest_miss_s"] for r in rows), default=0.0),
        "per_flight": rows,
    }
