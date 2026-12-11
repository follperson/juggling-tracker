"""Evaluate the existing occupied-window labels on reviewed source frames."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator
from math import isfinite
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, model_validator

from juggletrack.data.review import _source_frame_pts, pattern_interval_page_data
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.practice.patterns import PatternWindowReview, recognize_patterns
from juggletrack.types import Detection, SessionResult
from juggletrack.video.reader import VideoReader

_NAMED = frozenset({"cascade-like", "asynchronous fountain-like"})
_SHA256 = re.compile(r"[0-9a-f]{64}")
# OpenCV reports milliseconds as a float, while ffprobe reports rational stream time.
_CLOCK_TOLERANCE_S = 1e-6
_CATEGORIES = (
    "match", "wrong_family", "unsupported_human_family", "pause_named_output",
    "pause_no_named_output", "descriptive_only", "occupied_undetermined", "skipped_window",
    "no_run", "ambiguous_run", "excluded_uncertain", "excluded_unreviewed",
)


class _StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _Endpoint(_StrictRecord):
    frame_idx: StrictInt = Field(ge=0)
    t: StrictFloat
    source_pts_s: StrictFloat


class _Interval(_StrictRecord):
    kind: Literal["pattern", "pause", "uncertain"]
    family: str | None
    first: _Endpoint
    last: _Endpoint

    @model_validator(mode="after")
    def check_label(self):
        if self.kind == "pattern":
            if self.family is None or not self.family.strip():
                raise ValueError("pattern intervals require a family")
        elif self.family is not None:
            raise ValueError("pause and uncertain intervals require a null family")
        if self.first.frame_idx > self.last.frame_idx:
            raise ValueError("interval first frame must precede or equal its last frame")
        return self


class _Review(_StrictRecord):
    schema_version: StrictInt
    kind: Literal["pattern_interval_review"]
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    clock: Literal["session_seconds_zero_at_first_source_pts"]
    timestamp_mode: Literal["ffprobe_frame_pts_no_fallback"]
    source_pts_offset_s: StrictFloat
    frame_index: Literal["zero_based_decoded_source"]
    width: StrictInt = Field(gt=0)
    height: StrictInt = Field(gt=0)
    first_frame_idx: StrictInt = Field(ge=0)
    last_frame_idx: StrictInt = Field(ge=0)
    native_frames_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    intervals: list[_Interval]

    @model_validator(mode="after")
    def check_intervals(self):
        if self.schema_version != 1:
            raise ValueError("pattern interval review requires schema_version 1")
        previous = self.first_frame_idx - 1
        if self.last_frame_idx < self.first_frame_idx:
            raise ValueError("gallery frame range must be ordered")
        self.intervals.sort(key=lambda interval: interval.first.frame_idx)
        for interval in self.intervals:
            if interval.first.frame_idx <= previous or interval.last.frame_idx > self.last_frame_idx:
                raise ValueError("intervals must be inside the gallery and cannot overlap")
            previous = interval.last.frame_idx
        return self


def detector_clock_sidecar(analysis: Path, session: SessionResult) -> Path | None:
    """Find the original raw stream beside an analysis when the user kept it."""
    name = session.meta.get("detector_detections_filename")
    if name is None:
        return None
    if not isinstance(name, str) or not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError("analysis detector stream filename must be a basename")
    path = analysis.with_name(name)
    return path if path.is_file() else None


def _verify_gallery(review: _Review, manifest: object, pts: list[float]) -> None:
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int or (
        manifest["schema_version"] != 1
    ):
        raise ValueError("expected a schema 1 source-review gallery manifest")
    try:
        page = pattern_interval_page_data(manifest)
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError("gallery manifest lacks the native pattern-review frame ledger") from exc
    if page["binding"] != review.model_dump(exclude={"schema_version", "kind", "intervals"}):
        raise ValueError("review and gallery source, clock, range, or native frame digest disagree")
    if review.source_pts_offset_s != pts[0] or review.last_frame_idx >= len(pts):
        raise ValueError("gallery range or PTS offset disagrees with native source frames")
    frames = page["frames"]
    indices = range(review.first_frame_idx, review.last_frame_idx + 1)
    if len(frames) != len(indices):
        raise ValueError("gallery frame ledger must cover its entire consecutive range")
    for idx, row in zip(indices, frames, strict=True):
        if (type(row["frame_idx"]) is not int or row["frame_idx"] != idx
                or type(row["source_pts_s"]) not in {int, float} or row["source_pts_s"] != pts[idx]
                or type(row["t"]) not in {int, float} or row["t"] != pts[idx] - pts[0]
                or row["image"] != f"frame_{idx:08d}.png"
                or not isinstance(row["image_sha256"], str)
                or _SHA256.fullmatch(row["image_sha256"]) is None):
            raise ValueError(f"gallery ledger disagrees with native source at frame {idx}")
    for interval in review.intervals:
        for endpoint in (interval.first, interval.last):
            idx = endpoint.frame_idx
            if endpoint.source_pts_s != pts[idx] or endpoint.t != pts[idx] - pts[0]:
                raise ValueError(f"interval endpoint disagrees with native source at frame {idx}")


def _check_analysis_source(session: SessionResult, source_hash: str) -> None:
    identities = [session.meta[k] for k in ("source_sha256", "detector_source_sha256")
                  if k in session.meta]
    if not identities:
        raise ValueError("analysis has no source SHA-256; rerun juggletrack analyze on VIDEO "
                         "with --save-intermediates and a fresh --out directory")
    if any(value != source_hash for value in identities):
        raise ValueError("analysis source SHA-256 is invalid, conflicting, or differs from the video")


def _check_sidecar(session: SessionResult, sidecar: Path, times: list[float]) -> str:
    digest = hashlib.sha256()
    with sidecar.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            row = Detection.model_validate_json(line)
            if (not 0 <= row.frame_idx < len(times) or not isfinite(row.t)
                    or abs(row.t - times[row.frame_idx]) > _CLOCK_TOLERANCE_S):
                raise ValueError(f"bound detector stream disagrees with native clock at "
                                 f"frame {row.frame_idx}")
    actual = digest.hexdigest()
    if actual != session.meta.get("detector_detections_sha256"):
        raise ValueError("detector stream SHA-256 differs from the analysis")
    return actual


def _check_source_clock(video: Path, review: _Review, session: SessionResult,
                        times: list[float]) -> list[float]:
    decoder_times = []
    with VideoReader(video) as reader:
        for key in ("width", "height"):
            expected = getattr(reader.info, key)
            if getattr(review, key) != expected or session.meta.get(key, expected) != expected:
                raise ValueError("gallery or analysis dimensions differ from the displayed video")
        decoded = 0
        for idx, decoded_t, frame in reader.frames():
            if idx != decoded or idx >= len(times) or (
                not isfinite(decoded_t) or abs(decoded_t - times[idx]) > _CLOCK_TOLERANCE_S
            ):
                raise ValueError(f"analysis decoder clock disagrees with native PTS at frame {idx}")
            if frame.shape[:2] != (review.height, review.width):
                raise ValueError(f"decoded dimensions differ from gallery at frame {idx}")
            decoder_times.append(decoded_t)
            decoded += 1
        if decoded != len(times) or session.meta.get("frames_decoded", decoded) != decoded:
            raise ValueError("analysis decoder frame count disagrees with native PTS")
    for key, expected_t in (
        ("decoded_first_t", times[0]), ("decoded_last_t", times[-1]),
    ):
        value = session.meta.get(key, expected_t)
        if type(value) not in {float, int} or not abs(value - expected_t) <= _CLOCK_TOLERANCE_S:
            raise ValueError(f"analysis {key} disagrees with native PTS")
    return decoder_times


def _frame_verdict(kind: str, human_family: str | None, t: float,
                   windows: list[tuple[int, PatternWindowReview, list[float]]]) -> dict:
    active = [(number, review, starts) for number, review, starts in windows
              if review.start_t <= t <= review.end_t]
    family = None
    window = None
    if not active:
        coverage = "no_run"
    elif len(active) > 1:
        coverage = "ambiguous_run"
    else:
        _, review, starts = active[0]
        window = review.window_at(t, starts)
        if window is None:
            coverage = "skipped_window"
        else:
            coverage = "occupied_window"
            family = window.evidence.family

    if kind in {"uncertain", "unreviewed"}:
        category = f"excluded_{kind}"
    elif kind == "pattern" and human_family not in _NAMED:
        category = "unsupported_human_family"
    elif coverage != "occupied_window":
        category = coverage
    elif kind == "pause":
        category = "pause_named_output" if family in _NAMED else "pause_no_named_output"
    elif family == "undetermined":
        category = "occupied_undetermined"
    elif family not in _NAMED:
        category = "descriptive_only"
    else:
        category = "match" if family == human_family else "wrong_family"
    return dict(category=category, coverage=coverage, run_numbers=[row[0] for row in active],
                window_index=window.window_index if window else None, output_family=family,
                partial=window.partial if window else None)


def _interval_ranges(review: _Review) -> Iterator[tuple[str, str | None, int, int]]:
    next_idx = review.first_frame_idx
    for interval in review.intervals:
        if next_idx < interval.first.frame_idx:
            yield "unreviewed", None, next_idx, interval.first.frame_idx - 1
        yield interval.kind, interval.family, interval.first.frame_idx, interval.last.frame_idx
        next_idx = interval.last.frame_idx + 1
    if next_idx <= review.last_frame_idx:
        yield "unreviewed", None, next_idx, review.last_frame_idx


def validate_pattern_review_widths(widths: list[float]) -> None:
    if not widths:
        raise ValueError("at least one --window-seconds value is required")
    for width in widths:
        if not isfinite(width) or width <= 0:
            raise ValueError("window seconds must be finite and positive")
    if len(set(widths)) != len(widths):
        raise ValueError("window seconds must be distinct")


def evaluate_pattern_review(video: Path, session: SessionResult, review_bytes: bytes,
                            manifest_bytes: bytes, *, window_seconds: float,
                            sidecar: Path | None = None) -> dict:
    """Evaluate one window width; retained for existing API callers."""
    return evaluate_pattern_review_batch(video, session, review_bytes, manifest_bytes,
                                         window_seconds=[window_seconds], sidecar=sidecar)[0]


def evaluate_pattern_review_batch(video: Path, session: SessionResult, review_bytes: bytes,
                                  manifest_bytes: bytes, *, window_seconds: list[float],
                                  sidecar: Path | None = None) -> list[dict]:
    """Evaluate ordered distinct widths after verifying source artifacts once."""
    validate_pattern_review_widths(window_seconds)
    review = _Review.model_validate_json(review_bytes)
    source_hash = sha256_file(video)
    if review.source_sha256 != source_hash:
        raise ValueError("review source SHA-256 differs from the video")
    _check_analysis_source(session, source_hash)
    pts = _source_frame_pts(video)
    _verify_gallery(review, json.loads(manifest_bytes), pts)
    times = [t - pts[0] for t in pts]
    decoder_times = _check_source_clock(video, review, session, times)
    sidecar_digest = _check_sidecar(session, sidecar, times) if sidecar is not None else None
    if sha256_file(video) != source_hash:
        raise ValueError("source video changed during evaluation")
    review_hash = hashlib.sha256(review_bytes).hexdigest()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    reports_by_width = []
    for width in window_seconds:
        counts, intervals = _score_pattern_review_width(
            review, session, decoder_times, times, pts, width,
        )
        reports_by_width.append(dict(schema_version=1, kind="pattern_review_eval", source_sha256=source_hash,
                    review_sha256=review_hash,
                    gallery_manifest_sha256=manifest_hash,
                    native_frames_sha256=review.native_frames_sha256,
                    detector_clock_stream_sha256=sidecar_digest,
                    window_seconds=width, counted_unit="source_frame",
                    comparison_clock="current_decoder_seconds_matched_to_native_frame",
                    counts=counts, intervals=intervals))
    return reports_by_width


def _score_pattern_review_width(review: _Review, session: SessionResult,
                                decoder_times: list[float], times: list[float], pts: list[float],
                                width: float) -> tuple[dict, list[dict]]:
    windows = [(run.run_number, run.window_review,
                [w.start_t for w in run.window_review.windows])
               for run in recognize_patterns(session, window_seconds=width)]
    reports = []
    totals = Counter(dict.fromkeys(_CATEGORIES, 0))
    for kind, family, first, last in _interval_ranges(review):
        counts = Counter()
        segments = []
        previous = None
        for idx in range(first, last + 1):
            verdict = _frame_verdict(kind, family, decoder_times[idx], windows)
            counts[verdict["category"]] += 1
            if verdict != previous:
                segments.append(dict(first_frame_idx=idx, last_frame_idx=idx, **verdict))
                previous = verdict
            else:
                segments[-1]["last_frame_idx"] = idx
        totals.update(counts)
        first_endpoint = dict(frame_idx=first, t=times[first], source_pts_s=pts[first])
        last_endpoint = dict(frame_idx=last, t=times[last], source_pts_s=pts[last])
        reports.append(dict(kind=kind, family=family, first=first_endpoint, last=last_endpoint,
                            counts=dict(counts), segments=segments))
    return dict(totals), reports
