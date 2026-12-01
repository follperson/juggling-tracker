"""Apply source-reviewed failed receptions to a separate catch ledger."""
from __future__ import annotations

import hashlib
from pathlib import Path

from juggletrack.data.review import _source_frame_pts
from juggletrack.eval.focal_arc import score_focal_arcs
from juggletrack.eval.focal_track import _checked_review
from juggletrack.events.catches import reported_catches
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.types import SessionResult


def review_failed_receptions(video: Path, analysis: Path, windows: list[tuple[Path, Path]],
                            *, radius_px: float) -> dict:
    """Remove at most one reported catch per explicitly reviewed incoming flight."""
    if not windows:
        raise ValueError("supply a gallery manifest and a failed-reception review")
    source_hash = sha256_file(video)
    payload = analysis.read_bytes()
    analysis_hash = hashlib.sha256(payload).hexdigest()
    session = SessionResult.model_validate_json(payload)
    declared = [session.meta[k] for k in ("source_sha256", "detector_source_sha256")
                if k in session.meta]
    if not declared or any(d != source_hash for d in declared):
        raise ValueError("analysis must identify this source video's SHA-256")
    pts = _source_frame_pts(video)
    catches = reported_catches(session)
    arcs = {arc.id: arc for arc in session.arcs}
    counted_ids = {event.arc_id for event in catches}
    removed = set()
    decisions = []
    for manifest, labels in windows:
        gallery, review, hashes = _checked_review(manifest, labels)
        if (gallery.source_sha256 != source_hash or gallery.source_pts_offset_s != pts[0]
                or any(f.frame_idx >= len(pts) or abs(f.source_pts_s - pts[f.frame_idx]) > 1e-6
                       for f in gallery.frames)):
            raise ValueError("review differs from the original recording or its frame clock")
        airborne = [f for f in review.frames if f.state == "airborne"]
        falling = [f for f in review.frames if f.state == "falling"]
        if (len(airborne) < 3 or len(falling) < 2 or airborne[-1].t >= falling[0].t
                or any(f.state == "held" and airborne[0].t <= f.t <= falling[-1].t
                       for f in review.frames)):
            raise ValueError("review one incoming flight with at least three airborne marks, "
                             "followed by two falling marks and no intervening retention")
        score = score_focal_arcs(manifest, labels, analysis, max_median_error_px=radius_px)
        if (hashes[labels] != score["review_sha256"] or hashes[manifest] != score["manifest_sha256"]
                or analysis_hash != score["analysis_sha256"]):
            raise ValueError("an input changed during review")
        decision = dict(focal_id=review.focal_id, review_method=review.review_method,
                        review_sha256=hashes[labels], manifest_sha256=hashes[manifest],
                        last_airborne_frame=airborne[-1].frame_idx,
                        first_falling_frame=falling[0].frame_idx,
                        first_falling_source_pts=falling[0].source_pts_s,
                        candidate_arc_ids=score["candidate_arc_ids"], removed_arc_id=None)
        decisions.append(decision)
        if score["status"] != "single":
            decision["status"] = "no_matching_flight" if score["status"] == "absent" else "ambiguous_flight"
            continue
        arc_id, = score["candidate_arc_ids"]
        fit = next(row for row in score["arcs"] if row["arc_id"] == arc_id)
        arc = arcs[arc_id]
        # Crossing the same area on ascent cannot identify the incoming ball.
        witnesses = [f for f in fit["frames"] if f["error_px"] <= radius_px
                     and 2 * arc.ay * (f["t"] - arc.t_start) + arc.by > 0]
        decision.update(descending_witnesses=witnesses, median_error_px=fit["median_error_px"])
        if len(witnesses) < 3:
            decision["status"] = "insufficient_descent"
        elif arc_id not in counted_ids:
            decision["status"] = "already_uncounted"
        elif arc_id in removed:
            decision["status"] = "already_reviewed"
        else:
            removed.add(arc_id)
            decision.update(status="removed_after_review", removed_arc_id=arc_id)
    if sha256_file(video) != source_hash:
        raise ValueError("video changed during review")
    kept = [event.model_dump() for event in catches if event.arc_id not in removed]
    return dict(schema_version=1, kind="reviewed_failed_receptions", source_sha256=source_hash,
                analysis_sha256=analysis_hash, radius_px=radius_px, decisions=decisions,
                automatic_catches=len(catches), reviewed_catches=len(kept),
                removed_catches=[e.model_dump() for e in catches if e.arc_id in removed],
                kept_catches=kept)
