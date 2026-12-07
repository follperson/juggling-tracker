"""Export an offline source-frame review for candidate additions to an existing count."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Literal

import cv2
from pydantic import BaseModel, ConfigDict, Field

from juggletrack.data.review import _source_frame_pts
from juggletrack.events.catches import reported_catches
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.types import Arc, CatchEvent, SessionResult
from juggletrack.video.reader import VideoReader


class _LiveConfirmation(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False, extra="forbid")
    confirmation_index: int = Field(ge=1)
    frame_idx: int = Field(ge=0)
    phase: Literal["feed", "finalize"]
    state_t: float = Field(ge=0)
    source_pts_s: float
    estimated_event_t: float = Field(ge=0)
    evidence_source: Literal["primary", "registered_color_cohort"]
    fit_id: int


class _UnboundConfirmation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    confirmation_index: int = Field(ge=1)
    reason: Literal["missing_fit", "missing_color_provenance", "unknown_evidence_source",
                    "no_eligible_candidate_geometry"]


class _LiveSession(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False, extra="forbid")
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source: str
    config: dict
    replay_provenance: dict
    session_provenance: dict
    close_out_t: float = Field(ge=0)
    source_duration_s: float = Field(ge=0)
    processed_horizon: Literal["partial_source", "full_source"]
    confirmation_count: int = Field(ge=0)
    confirmation_index_mode: Literal["one_based_confirmation_order"]
    matched_confirmation_indices: list[int]
    omitted_confirmations: list[_UnboundConfirmation]
    unbound_confirmations: list[_UnboundConfirmation]
    limitation: str


class _Candidate(BaseModel):
    arc: Arc
    event: CatchEvent
    live_confirmations: list[_LiveConfirmation] | None = None
    live_confirmation_ambiguity: bool | None = None
    search_stream: Literal["primary", "alternate"] | None = None
    event_reference: Literal["observed_flight_end"] | None = None


class _Report(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    kind: str
    schema_version: int
    source_sha256: str
    width: int
    height: int
    frames_decoded: int
    source_pts_offset_s: float
    clock: str
    candidate_count: int = Field(ge=0)
    candidates: list[_Candidate]
    primary: dict | None = None
    live_session: _LiveSession | None = None
    unaugmented_report: dict | None = None
    accepted_count: int | None = None
    input_sha256: dict[str, str] = {}


def _verify_original_report(data: bytes, parent: dict | None) -> None:
    """Rebuild the original report in its saved order before allowing decision import."""
    if (not isinstance(parent, dict) or set(parent) != {"sha256", "candidates"}
            or not isinstance(parent["candidates"], list)):
        raise ValueError("live review requires its exact unaugmented report lineage")
    original = json.loads(data)
    original.pop("live_session")
    original.pop("unaugmented_report")
    by_id = {c["arc"]["id"]: c for c in original["candidates"]}
    ordered = []
    for identity in parent["candidates"]:
        if (not isinstance(identity, dict) or set(identity) != {"arc_id", "search_stream", "proposed_t"}
                or type(identity["arc_id"]) is not int or identity["arc_id"] not in by_id):
            raise ValueError("invalid or repeated unaugmented candidate identity")
        candidate = by_id.pop(identity["arc_id"])
        if identity["search_stream"] is not None or identity["proposed_t"] != candidate["event"]["t"]:
            raise ValueError("unaugmented candidate differs from current flight")
        candidate.pop("live_confirmations")
        candidate.pop("live_confirmation_ambiguity")
        ordered.append(candidate)
    if by_id:
        raise ValueError("unaugmented report is missing candidate identities")
    original["candidates"] = ordered
    original_bytes = (json.dumps(original, indent=2, allow_nan=False) + "\n").encode()
    if hashlib.sha256(original_bytes).hexdigest() != parent["sha256"]:
        raise ValueError("unaugmented report SHA256 differs from exact original report")


def export_catch_review(
    video: Path,
    report_path: Path,
    analysis_path: Path,
    out: Path,
    before: float = 0.55,
    after: float = 0.45,
) -> dict:
    if not all(math.isfinite(v) and v >= 0 for v in (before, after)):
        raise ValueError("review margins must be finite and nonnegative")
    data = report_path.read_bytes()
    report = _Report.model_validate_json(data)
    digest = sha256_file(video)
    if (
        report.schema_version != 1
        or report.source_sha256 != digest
        or report.clock != "session_seconds_zero_at_first_source_pts"
        or report.candidate_count != len(report.candidates)
    ):
        raise ValueError("candidate report differs from the video or expected schema")
    analysis = analysis_path.read_bytes()
    analysis_digest = hashlib.sha256(analysis).hexdigest()
    if report.kind in {"catch_difference_review", "profile_flight_review", "fitted_flight_review"} and report.primary:
        digest_matches = report.primary.get("analysis_sha256") == analysis_digest
        declared_count = report.primary.get("reported_catches")
    elif report.kind == "template_reception_review":
        digest_matches = analysis_digest in report.input_sha256.values()
        declared_count = report.accepted_count
    else:
        raise ValueError("unsupported catch review report")
    if not digest_matches:
        raise ValueError("primary analysis digest differs from the candidate report")
    accepted = reported_catches(SessionResult.model_validate_json(analysis))
    if declared_count != len(accepted):
        raise ValueError("primary catch count differs from the candidate report")
    pts = _source_frame_pts(video)
    times = [t - pts[0] for t in pts]
    if len(pts) != report.frames_decoded or abs(pts[0] - report.source_pts_offset_s) > 1e-6:
        raise ValueError("candidate report differs from the original frame clock")
    # Decode shared frames once when review windows overlap.
    needed = set()
    candidates = []
    ids = set()
    accepted = sorted(accepted, key=lambda event: event.t)
    accepted_times = [event.t for event in accepted]
    for candidate in report.candidates:
        a, e = candidate.arc, candidate.event
        if report.kind == "fitted_flight_review" and (
            candidate.event_reference != "observed_flight_end" or e.t != a.t_end
        ):
            raise ValueError("fitted flight review needs an observed-end window anchor")
        if report.kind == "profile_flight_review" and candidate.search_stream is None:
            raise ValueError("profile flight is missing its detector stream")
        key = (candidate.search_stream if report.kind == "profile_flight_review" else None, a.id)
        if (
            a.id != e.arc_id
            or key in ids
            or not 0 <= e.t <= times[-1] + 1e-6
            or not 0 <= a.t_start <= a.t_end <= times[-1] + 1e-6
            or not all(math.isfinite(v) for v in (a.ay, a.by, a.cy, a.bx, a.cx, e.x))
        ):
            raise ValueError("invalid or repeated candidate arc or time")
        ids.add(key)
        start = bisect_left(times, min(a.t_start, e.t - before) - 1e-7)
        stop = bisect_right(times, max(a.t_end, e.t + after) + 1e-7)
        indices = list(range(start, stop))
        if not indices:
            raise ValueError("no source frames in candidate window")
        if candidate.live_confirmations is not None:
            if (report.kind != "fitted_flight_review" or report.live_session is None
                    or candidate.live_confirmation_ambiguity != (len(candidate.live_confirmations) > 1)):
                raise ValueError("live fit evidence needs replay provenance and explicit ambiguity")
            for issue in candidate.live_confirmations:
                if (issue.frame_idx >= len(pts)
                        or abs(issue.source_pts_s - pts[issue.frame_idx]) > 1e-5
                        or abs(issue.state_t - times[issue.frame_idx]) > 1e-5
                        or issue.state_t > report.live_session.close_out_t + 1e-5
                        or (issue.phase == 'finalize'
                            and abs(issue.state_t - report.live_session.close_out_t) > 1e-5)
                        or a.t_end > issue.state_t + 1e-9):
                    raise ValueError("live fit evidence differs from native source clock")
        needed.update(indices)
        insert = bisect_left(accepted_times, e.t)
        candidates.append(
            dict(
                **({"live_confirmations": [v.model_dump() for v in candidate.live_confirmations],
                    "live_confirmation_ambiguity": candidate.live_confirmation_ambiguity}
                   if candidate.live_confirmations is not None else {}),
                arc=a.model_dump(),
                event=e.model_dump(),
                search_stream=key[0],
                event_reference=candidate.event_reference,
                frames=indices,
                nearest=min(indices, key=lambda i: abs(times[i] - e.t)),
                neighbors=[
                    dict(t=v.t, x=v.x, arc_id=v.arc_id)
                    for v in accepted[max(0, insert - 1) : insert + 1]
                ],
            )
        )
    manifest = dict(
        report_kind=report.kind,
        source_sha256=digest,
        report_sha256=hashlib.sha256(data).hexdigest(),
        analysis_sha256=analysis_digest,
        primary_count=len(accepted),
        width=report.width,
        height=report.height,
        source_pts_offset_s=pts[0],
        video_name=video.name,
        candidates=candidates,
        frames={i: dict(t=times[i], pts=pts[i]) for i in sorted(needed)},
    )
    if report.live_session is not None:
        if (report.kind != "fitted_flight_review"
                or report.live_session.source_sha256 != digest
                or report.live_session.confirmation_index_mode != "one_based_confirmation_order"):
            raise ValueError("live replay provenance differs from candidate source")
        live = report.live_session
        if any(c.live_confirmations is None for c in report.candidates):
            raise ValueError("live replay candidate is missing explicit confirmation evidence")
        represented = [v.confirmation_index for c in report.candidates
                       for v in (c.live_confirmations or [])]
        omitted = [r.confirmation_index for r in live.omitted_confirmations + live.unbound_confirmations]
        if (len(represented) + len(omitted) != live.confirmation_count
                or sorted(represented) != live.matched_confirmation_indices
                or sorted(represented + omitted) != list(range(1, live.confirmation_count + 1))
                or (live.processed_horizon == 'partial_source') != (live.close_out_t < times[-1] - 1e-5)
                or abs(live.source_duration_s - times[-1]) > 1e-5
                or live.close_out_t > times[-1] + 1e-5):
            raise ValueError("live replay evidence coverage or source horizon is inconsistent")
        manifest["live_session"] = report.live_session.model_dump()
        _verify_original_report(data, report.unaugmented_report)
        manifest["unaugmented_report"] = report.unaugmented_report
        # The ledger location is provenance for display, not the recording or fit
        # identity. Regenerating a page after moving an unchanged session must not
        # invalidate downloaded decisions. Bind every other report field, including
        # the ledger digest, and retain the exact report digest above for old receipts.
        content = json.loads(data)
        content["live_session"].pop("path")
        manifest["review_content_sha256"] = hashlib.sha256(
            json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        with VideoReader(video) as reader:
            if (reader.info.width, reader.info.height) != (report.width, report.height):
                raise ValueError("candidate report differs from the source display size")
            if needed:
                (out / "frames").mkdir()
                last = max(needed)
                for idx, t, frame in reader.frames():
                    if idx in needed:
                        if abs(t - times[idx]) > 0.002:
                            raise ValueError(f"source and preview clocks disagree at frame {idx}")
                        if not cv2.imwrite(
                            str(out / "frames" / f"{idx}.jpg"),
                            frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 92],
                        ):
                            raise OSError(f"could not write frame {idx}")
                        needed.remove(idx)
                    if idx == last:
                        break
                if needed:
                    raise ValueError("video ended before the requested review frames")
        if sha256_file(video) != digest:
            raise ValueError("source changed during export")
        html = Path(__file__).with_name("catch_review.html").read_text(encoding="utf-8")
        encoded = json.dumps(manifest, allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        )
        (out / "index.html").write_text(html.replace("<!--EVIDENCE-->", encoded), encoding="utf-8")
    except BaseException:
        shutil.rmtree(out)
        raise
    return manifest
