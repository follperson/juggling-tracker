"""Match saved fitted arcs to definite airborne source marks, never catch timestamps."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from statistics import median

from juggletrack.eval.focal_track import _checked_review
from juggletrack.events.catches import landing_catches, reported_catches
from juggletrack.types import SessionResult


def score_focal_arcs(
    manifest: Path, labels: Path, analysis: Path, *, min_frames: int = 3,
    max_median_error_px: float, contact_frames: tuple[int, int] | None = None,
) -> dict:
    """Return all spatially supported candidates; preserve ambiguity and missing evidence.

    The checked gallery provides decoded frame times. No fit is evaluated outside
    its saved span, and held/falling/uncertain/unreviewed marks cannot match an arc.
    Source metadata agreement is attribution, not verification of the analysis.
    """
    if isinstance(min_frames, bool) or not isinstance(min_frames, int) or min_frames < 1:
        raise ValueError("min_frames must be a positive integer")
    if not math.isfinite(max_median_error_px) or max_median_error_px <= 0:
        raise ValueError("max_median_error_px must be finite and positive")
    gallery, review, hashes = _checked_review(manifest, labels)
    raw = analysis.read_bytes()
    session = SessionResult.model_validate_json(raw)
    ids = [arc.id for arc in session.arcs]
    if len(ids) != len(set(ids)):
        raise ValueError("saved analysis has duplicate arc IDs")
    for arc in session.arcs:
        values = (arc.t_start, arc.t_end, arc.ay, arc.by, arc.cy, arc.bx, arc.cx, arc.rmse)
        if (not all(math.isfinite(v) for v in values) or arc.t_start < 0
                or arc.t_end < arc.t_start or arc.n_points < 0 or arc.rmse < 0):
            raise ValueError(f"invalid fitted arc {arc.id}")
    if not math.isfinite(session.hand_line_y):
        raise ValueError("nonfinite saved hand height")
    for run in session.runs:
        if (not set(run.arc_ids) <= set(ids) or len(run.arc_ids) != len(set(run.arc_ids))
                or not all(math.isfinite(v) for v in (run.start_t, run.end_t))):
            raise ValueError("saved run contains invalid arc IDs or times")
    meta = session.meta
    for key, expected in (("width", gallery.width), ("height", gallery.height)):
        if key in meta and meta[key] != expected:
            raise ValueError(f"analysis {key} differs from gallery dimensions")
    declarations = {key: meta[key] for key in ("source_sha256", "detector_source_sha256")
                    if key in meta}
    for key, digest in declarations.items():
        if digest != gallery.source_sha256:
            raise ValueError(f"analysis {key} differs from gallery source SHA-256")
    if "clock" in meta and meta["clock"] != gallery.clock:
        raise ValueError("analysis clock differs from gallery clock")
    if ("source_pts_offset_s" in meta
            and meta["source_pts_offset_s"] != gallery.source_pts_offset_s):
        raise ValueError("analysis source PTS offset differs from gallery")
    binding = "metadata_source_match" if declarations else "unbound"
    interval = None
    if contact_frames is not None:
        lo, hi = contact_frames
        if (any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (lo, hi))
                or hi < lo):
            raise ValueError("contact frames must be ordered nonnegative decoded frame indices")
        by_frame = {f.frame_idx: f for f in gallery.frames}
        if lo not in by_frame or hi not in by_frame:
            raise ValueError("both inclusive contact frame bounds must be in the checked gallery")
        interval = dict(frames=[lo, hi], t=[by_frame[lo].t, by_frame[hi].t], inclusive=True)
    geometric = {e.arc_id: e for e in landing_catches(session)}
    reported = {e.arc_id: e for e in reported_catches(session)}
    for event in reported.values():
        if not all(math.isfinite(v) for v in (event.t, event.x)):
            raise ValueError("nonfinite reported catch")
    airborne = [f for f in review.frames if f.state == "airborne"]
    run_members = {i for run in session.runs for i in run.arc_ids}

    def timing(t):
        if t is None:
            return None
        result = {"t": t}
        if interval:
            lo, hi = interval["t"]
            result["signed_interval_error_s"] = t - lo if t < lo else t - hi if t > hi else 0.
            result["inside_inclusive_interval"] = lo <= t <= hi
        return result

    scores = []
    for arc in sorted(session.arcs, key=lambda a: a.id):
        rows = []
        for mark in airborne:
            if arc.t_start <= mark.t <= arc.t_end:
                dx = (arc.x_at(mark.t) - mark.center.x) * gallery.width
                dy = (arc.y_at(mark.t) - mark.center.y) * gallery.height
                error = math.hypot(dx, dy)
                if not math.isfinite(error):
                    raise ValueError(f"nonfinite fitted position for arc {arc.id}")
                rows.append(dict(frame_idx=mark.frame_idx, t=mark.t, error_px=error))
        error = median(r["error_px"] for r in rows) if rows else None
        qualifies = len(rows) >= min_frames and error <= max_median_error_px
        scores.append(dict(
            arc_id=arc.id, candidate=qualifies, counted=arc.id in geometric,
            run_member=arc.id in run_members, overlap_frames=len(rows), median_error_px=error,
            observed_span_s=[arc.t_start, arc.t_end], frames=rows,
            geometric_catch=timing(geometric[arc.id].t if arc.id in geometric else None),
            reported_catch=timing(reported[arc.id].t if arc.id in reported else None),
            timing_source=reported[arc.id].timing_source if arc.id in reported else None,
        ))
    candidates = [r["arc_id"] for r in scores if r["candidate"]]
    return dict(
        schema_version=1, metric="focal_fitted_arc_match", focal_id=review.focal_id,
        review_method=review.review_method, source_sha256=gallery.source_sha256,
        width=gallery.width, height=gallery.height, clock=gallery.clock,
        manifest_sha256=hashes[manifest], review_sha256=hashes[labels],
        analysis_sha256=hashlib.sha256(raw).hexdigest(), analysis_source_binding=binding,
        provenance_note="Metadata source agreement does not verify analysis derivation or source bytes.",
        source_declarations=declarations, contact_interval=interval,
        criteria=dict(min_frames=min_frames, max_median_error_px=max_median_error_px,
                      marks="definitely_airborne_only", extrapolation=False),
        reviewed_frames=len(review.frames), airborne_frames=len(airborne),
        unscored_frames=[f.frame_idx for f in review.frames if f.state != "airborne"],
        status="absent" if not candidates else "single" if len(candidates) == 1 else "multiple",
        candidate_arc_ids=candidates, arcs=scores,
    )
