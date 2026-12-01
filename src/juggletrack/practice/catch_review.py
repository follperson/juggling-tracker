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


class _Candidate(BaseModel):
    arc: Arc
    event: CatchEvent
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
    accepted_count: int | None = None
    input_sha256: dict[str, str] = {}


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
        needed.update(indices)
        insert = bisect_left(accepted_times, e.t)
        candidates.append(
            dict(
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
