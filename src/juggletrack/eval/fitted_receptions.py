"""Queue observed, uncounted fits for explicit source review, never automatic counts."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

from juggletrack.data.review import _source_frame_pts
from juggletrack.detect.template_receptions import _phase_witness
from juggletrack.eval.catch_differences import _conflicts, _read_run
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.types import Arc, CatchEvent, SessionResult
from juggletrack.video.reader import VideoReader


def review_fitted_receptions(video: Path, analysis: Path, live_session: Path | None = None) -> dict:
    """Preserve the baseline and shortlist fits without borrowing a hand height.

    The event-shaped window anchor is the last observed flight time. It asserts
    neither contact nor retention; only a reviewer can accept an additional catch.
    """
    digest = sha256_file(video)
    timestamps = _source_frame_pts(video)
    with VideoReader(video) as reader:
        width, height = reader.info.width, reader.info.height
    accepted, points, receipt = _read_run(analysis, digest, timestamps, width, height)
    session = SessionResult.model_validate_json((analysis / "analysis.json").read_bytes())
    if sha256_file(analysis / "analysis.json") != receipt["analysis_sha256"]:
        raise ValueError("analysis changed while reading fitted flights")
    if len({a.id for a in session.arcs}) != len(session.arcs):
        raise ValueError("fitted flight IDs must be unique")
    counted = {event.arc_id for _, event in accepted}
    tolerance = .02 * min(width, height)
    candidates = []
    rejected = Counter()
    for arc in session.arcs:
        if arc.id in counted:
            continue
        if not (0 <= arc.t_start < arc.apex_t() < arc.t_end
                <= timestamps[-1] - timestamps[0] + 1e-6) or arc.ay <= 0:
            rejected["unwitnessed_apex_or_source_span"] += 1
            continue
        anchor = CatchEvent(t=arc.t_end, x=arc.x_at(arc.t_end), arc_id=arc.id)
        if _conflicts(arc, anchor, accepted):
            rejected["conflicts_with_counted_flight"] += 1
            continue
        section = [p for p in points if arc.t_start <= p.t <= arc.t_end]
        evidence = _phase_witness(arc, section, width, height, tolerance)
        if not all(phase["supported"] for phase in evidence.values()):
            rejected["insufficient_observed_rise_or_fall"] += 1
            continue
        for phase in evidence.values():
            for point in phase["points"]:
                point["source_pts_s"] = timestamps[point["frame_idx"]]
        candidates.append(dict(arc=arc.model_dump(), event=anchor.model_dump(),
                               event_reference="observed_flight_end", witnesses={"detector": evidence},
                               physical_contact_verified=False))
    # Separate fitted IDs do not establish separate physical receptions. As in
    # catch-difference review, abstain on both sides of an ambiguous pair rather
    # than offering two independently acceptable additions for the same flight.
    supported = candidates
    candidates = []
    for index, candidate in enumerate(supported):
        arc = Arc.model_validate(candidate["arc"])
        anchor = CatchEvent.model_validate(candidate["event"])
        peers = ((other["arc"], other["event"]) for i, other in enumerate(supported) if i != index)
        if _conflicts(arc, anchor, ((Arc.model_validate(a), CatchEvent.model_validate(e))
                                   for a, e in peers)):
            rejected["ambiguous_uncounted_pair"] += 1
            continue
        candidates.append(candidate)
    report = dict(kind="fitted_flight_review", schema_version=1, source_sha256=digest,
                width=width, height=height, frames_decoded=len(timestamps),
                source_pts_offset_s=timestamps[0], clock="session_seconds_zero_at_first_source_pts",
                primary=receipt, tolerance_px=tolerance, candidates=candidates,
                candidate_count=len(candidates), rejected=dict(rejected),
                limitation="Observed flight ends are review anchors, not catch estimates. "
                "Incoming identity and visible hand retention require explicit source review.")

    if live_session is not None:
        from juggletrack.eval.live_fit_witness import annotate_live_fits

        original = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
        parent = dict(sha256=hashlib.sha256(original).hexdigest(), candidates=[
            dict(arc_id=c["arc"]["id"], search_stream=None, proposed_t=c["event"]["t"])
            for c in candidates])
        report["live_session"] = annotate_live_fits(candidates, live_session, digest, timestamps)
        report["unaugmented_report"] = parent
    if sha256_file(video) != digest:
        raise ValueError("source changed during fitted flight review")
    return report
