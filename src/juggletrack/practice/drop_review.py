"""Apply source-frame decisions to a separate practice report."""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_left
from pathlib import Path

from juggletrack.data.review import _source_frame_pts
from juggletrack.events.catches import reported_catches
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.practice.activity import run_activity
from juggletrack.types import SessionResult


def _marks(specs, outcome, pts, session, marked):
    for spec in specs:
        try:
            index, first, last = map(int, spec.split(":"))
        except ValueError as exc:
            raise ValueError(f"expected DROP_INDEX:FIRST_FRAME:LAST_FRAME, got {spec!r}") from exc
        if not 0 <= index < len(session.drops) or index in marked:
            raise ValueError(f"drop index {index} is unknown or marked more than once")
        if not 0 <= first < last < len(pts):
            raise ValueError(f"invalid source frame interval for drop {index}")
        t = session.drops[index].t
        if not pts[first] - pts[0] - 1e-6 <= t <= pts[last] - pts[0] + 1e-6:
            raise ValueError(f"source frame interval must span the reported time of drop {index}")
        marked[index] = dict(
            outcome=outcome,
            first_frame=first,
            last_frame=last,
            first_source_pts=pts[first],
            last_source_pts=pts[last],
        )


def _observed_losses(specs, pts, session, marked, reviewer, assert_no_matching_drop):
    """Source-only additions; a bracket supplies neither an event time nor ownership."""
    if not specs:
        return []
    if reviewer not in {"human", "model_assisted"}:
        raise ValueError("observed losses require --reviewer human or model_assisted")
    if not assert_no_matching_drop:
        raise ValueError("observed losses require --assert-no-matching-drop after checking all "
                         "existing events, including unreviewed and retained reports")
    losses = []
    for spec in specs:
        try:
            first, last = map(int, spec.split(":"))
        except ValueError as exc:
            raise ValueError(f"expected FIRST_FRAME:LAST_FRAME, got {spec!r}") from exc
        if not 0 <= first < last < len(pts):
            raise ValueError(f"invalid observed-loss source frame interval: {spec!r}")
        start, end = pts[first] - pts[0], pts[last] - pts[0]
        for i, drop in enumerate(session.drops):
            if not math.isfinite(drop.t):
                raise ValueError("invalid drop timestamp")
            mark = marked.get(i)
            overlaps_mark = mark and (first <= mark["last_frame"]
                                      and mark["first_frame"] <= last)
            if start - 1e-6 <= drop.t <= end + 1e-6 or overlaps_mark:
                raise ValueError(f"observed loss overlaps existing drop {i}; use --confirmed "
                                 "for a matching alarm; retained alarms cannot be replaced")
        if any(first <= d["last_frame"] and d["first_frame"] <= last for d in losses):
            raise ValueError("observed-loss intervals overlap or repeat")
        losses.append(dict(
            observed_loss_index=len(losses),
            outcome="confirmed_drop",
            evidence_basis="source_only",
            review_method=reviewer,
            no_matching_existing_drop_asserted=True,
            first_frame=first,
            last_frame=last,
            first_source_pts=pts[first],
            last_source_pts=pts[last],
            first_t=start,
            last_t=end,
            t=None,
            arc_id=None,
            run_index=None,
        ))
    return losses


def review_drops(
    video: Path, analysis: Path, retained: list[str], confirmed: list[str], reviewer: str,
    observed_loss: list[str] | None = None, assert_no_matching_drop: bool = False,
) -> dict:
    data = analysis.read_bytes()
    session = SessionResult.model_validate_json(data)
    digest = sha256_file(video)
    identities = [
        session.meta[k] for k in ("source_sha256", "detector_source_sha256") if k in session.meta
    ]
    if not identities or any(value != digest for value in identities):
        raise ValueError("review requires a saved analysis bound to this source video's SHA-256")
    pts = _source_frame_pts(video)
    if not pts or any(not math.isfinite(t) for t in pts) or any(
        a >= b for a, b in zip(pts, pts[1:])
    ):
        raise ValueError("source frame clock must be nonempty, finite and increasing")
    times = [t - pts[0] for t in pts]
    if (
        "frames_decoded" in session.meta
        and session.meta["frames_decoded"] != len(pts)
        or "decoded_last_t" in session.meta
        and abs(float(session.meta["decoded_last_t"]) - times[-1]) > 1e-5
    ):
        raise ValueError("saved analysis and original source frame clock disagree")
    marked = {}
    _marks(retained, "retained", pts, session, marked)
    _marks(confirmed, "confirmed_drop", pts, session, marked)
    observed = _observed_losses(
        observed_loss or [], pts, session, marked, reviewer, assert_no_matching_drop
    )
    drops = []
    for i, d in enumerate(session.drops):
        if not math.isfinite(d.t):
            raise ValueError("invalid drop timestamp")
        # An extrapolated report outside the source has no nearest witness.
        frame = None
        if 0 <= d.t <= times[-1]:
            right = bisect_left(times, d.t)
            frame = min((max(0, right - 1), right), key=lambda j: abs(times[j] - d.t))
        drops.append(
            dict(
                drop_index=i,
                **d.model_dump(),
                nearest_source_frame=frame,
                **marked.get(i, {"outcome": "unreviewed"}),
            )
        )

    arc_ids = {a.id for a in session.arcs}
    if len(arc_ids) != len(session.arcs) or any(
        not set(r.arc_ids) <= arc_ids for r in session.runs
    ):
        raise ValueError("invalid or missing fitted arc identity in saved analysis")
    catches = reported_catches(session)
    activity = run_activity(session)
    runs = []
    for i, run in enumerate(session.runs):
        ids = set(run.arc_ids)
        owned = sorted((d for d in drops if d["arc_id"] in ids), key=lambda d: d["t"])
        old_end, end, basis = run.end_t, run.end_t, "original"
        if (
            run.end_reason == "drop"
            and owned
            and abs(owned[0]["t"] - old_end) <= 1e-6
            and owned[0]["outcome"] == "retained"
        ):
            remaining = [d for d in owned if d["outcome"] != "retained"]
            if remaining:
                end = remaining[0]["t"]
                basis = remaining[0]["outcome"]
            else:
                end = activity[i].last_owned_landing_t
                if end is None:
                    raise ValueError("run has no fitted landing to restore")
                basis = "last_fitted_landing"
        runs.append(
            dict(
                run_index=i,
                start_t=run.start_t,
                automatic_end_t=old_end,
                automatic_end_reason=run.end_reason,
                reviewed_end_t=end,
                end_basis=basis,
                counted_catches=run.catches,
                last_counted_geometric_catch_t=activity[i].last_owned_catch_t,
                catches_after_automatic_end=activity[i].catches_after_end,
            )
        )
    return dict(
        kind="reviewed_drops",
        schema_version=2,
        reviewer=reviewer,
        source_sha256=digest,
        analysis_sha256=hashlib.sha256(data).hexdigest(),
        source_pts_offset_s=pts[0],
        frames=len(pts),
        automatic_drops=len(drops),
        drops_after_review=len(drops) - len(retained) + len(observed),
        confirmed_drops=len(confirmed) + len(observed),
        confirmed_automatic_drops=len(confirmed),
        observed_losses=len(observed),
        source_only_losses=observed,
        unreviewed_drops=len(drops) - len(marked),
        counted_catches=len(catches),
        drops=drops,
        runs=runs,
    )
