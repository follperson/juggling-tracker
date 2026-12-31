"""Offline video pipeline: video -> detections -> event core -> artifacts.

Intermediates are persisted (spec: stages re-runnable independently) —
`detections.jsonl` lets you re-tune the event core without re-detecting.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from juggletrack.detect.registered import BallProfile

from pydantic import ValidationError

from juggletrack.analyze import AnalyzeConfig, analyze_detections
from juggletrack.detect import BallDetector, BatchBallDetector
from juggletrack.practice.streak_stats import streak_stats
from juggletrack.types import Detection, SessionResult
from juggletrack.video.reader import READ_AHEAD, Frame, VideoInfo, VideoReader


def detect_frames(
    reader: VideoReader, detector: BallDetector, stride: int,
    *, required_window: tuple[float, float | None] | None = None,
) -> tuple[list[Detection], int]:
    """Return detections and the number of frames decoded.

    Without a full stream to save, independent detectors can skip batches
    outside the requested time window. Keep boundary batches intact so a
    selected frame has the same batch neighbors as in a whole-video pass.
    The caller still filters individual observations by their timestamps.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if isinstance(detector, BatchBallDetector):
        size, detect = detector.batch_size, detector.detect_batch
    else:
        size, detect = 1, lambda frames: detector.detect(frames[0][2], *frames[0][:2])

    # Only detectors that explicitly allow it can skip history.
    can_skip = getattr(detector, "can_skip_batch", None)

    def infer(frames: list[Frame]) -> list[Detection]:
        if required_window is not None and can_skip is not None and can_skip(frames[0][0]):
            start, stop = required_window
            if not any(t >= start and (stop is None or t < stop) for _, t, _ in frames):
                return []
        return detect(frames)

    dets: list[Detection] = []
    batch: list[Frame] = []
    decoded = 0
    for frame in reader.frames(ahead=max(size, READ_AHEAD)):
        decoded += 1
        if frame[0] % stride == 0:
            batch.append(frame)
        if len(batch) == size:
            dets.extend(infer(batch))
            batch = []
    if batch:
        dets.extend(infer(batch))
    return dets, decoded


def detect_video(
    reader: VideoReader, detector: BallDetector, *, stride: int = 1
) -> list[Detection]:
    return detect_frames(reader, detector, stride)[0]


def save_detections_jsonl(dets: Iterable[Detection], path: str | Path) -> None:
    with open(path, "w") as f:
        for d in dets:
            f.write(d.model_dump_json() + "\n")


_FINITE_FIELDS = ("t", "x", "y", "w", "h", "confidence")


def load_detections_jsonl(path: str | Path) -> list[Detection]:
    """Raise ValueError naming the file and line of a row that does not parse,
    or whose time, position, size or confidence is NaN or infinite."""
    with open(path) as rows:
        return parse_detections_jsonl(rows, path)


def parse_detections_jsonl(rows: Iterable[bytes | str], path: str | Path) -> list[Detection]:
    """Validate an open stream, retaining the source name in parse errors."""
    dets: list[Detection] = []
    for lineno, line in enumerate(rows, start=1):
        if not line.strip():
            continue
        try:
            d = Detection.model_validate_json(line)
        except ValidationError as exc:
            err = exc.errors()[0]
            field = ".".join(map(str, err["loc"]))
            raise ValueError(
                f"{path}:{lineno}: {field + ': ' if field else ''}{err['msg']}"
            ) from exc
        bad = next((name for name in _FINITE_FIELDS if not math.isfinite(getattr(d, name))),
                   None)
        if bad is not None:
            raise ValueError(f"{path}:{lineno}: {bad} is not finite ({getattr(d, bad)})")
        dets.append(d)
    return dets


def check_frames_in_video(
    dets: list[Detection], frame_count: int, *, video_path: str | Path | None = None,
) -> None:
    """Raise ValueError when a detection's frame lies outside [0, frame_count).

    This catches detections from a longer video, not every mismatched pair.
    If frame_count is a header estimate, supply video_path to verify apparent
    overruns by decoding to EOF. Frames within the header need no pixel pass.
    """
    bad = next((d.frame_idx for d in dets if not 0 <= d.frame_idx < frame_count), None)
    if bad is not None and bad >= 0 and video_path is not None:
        # Container counts can round down (e.g. NUT reports 2399 for 2400
        # decodable frames). Sequential decoding is authoritative; seeking to
        # the disputed frame is not reliable across codecs/backends.
        with VideoReader(video_path) as reader:
            frame_count = sum(1 for _ in reader.frames())
        bad = next((d.frame_idx for d in dets if not 0 <= d.frame_idx < frame_count), None)
    if bad is not None:
        raise ValueError(
            f"detection at frame {bad} is outside the video's {frame_count} frames; "
            "were these detections made from this video?"
        )


class AnalysisStartError(ValueError):
    """The requested practice start is outside the recording."""


class OfflineRun(NamedTuple):
    session: SessionResult
    detections: list[Detection]
    info: VideoInfo


def run_offline(
    video_path: str | Path,
    source: BallDetector | list[Detection],
    *,
    config: AnalyzeConfig | None = None,
    out_dir: str | Path | None = None,
    save_intermediates: bool = False,
    stride: int = 1,
    recover_color_runs: bool | None = None,
    recovery_profiles: list[BallProfile] | None = None,
    profile_motion_recovery: bool = False,
    recover_low_catches: bool = False,
    check_floor_y: float | None = None,
    validate_source_frames: bool = False,
    from_s: float = 0.,
    to_s: float | None = None,
) -> OfflineRun:
    """Detect (or take saved detections), analyse, and write artifacts.

    Select observations in [from_s, to_s) on the source clock. By default
    include the entire recording. Preserve frame numbers. When saving
    intermediates, keep the complete sampled detector stream even when
    analyzing a shorter interval.

    Full-frame detector runs use color recovery by default. Saved detections
    normally need only a header. A positive start also verifies that the
    recording reaches the selected time, even for a quiet interval. With
    stride > 1, recovery is also opt-in because it examines every source frame.
    Explicit recovery_profiles try source-pixel enrollment only after all other
    analysis produces no runs, including when replaying saved detections.
    Completed pixel decodes record their observed source bounds beside the
    original header count/duration; the exclusive bound includes the final
    frame timestamp without estimating its display duration. Explicit saved
    CLI recovery can reuse this pass to validate saved frame indices. When
    recovery has no eligible pixel work, a saved frame beyond the header
    estimate still triggers a decode to check whether it exists.
    """
    from juggletrack.pipeline.source_binding import (
        save_bound_stream,
        sha256_file,
        write_report_atomically,
    )

    if not math.isfinite(from_s) or from_s < 0:
        raise AnalysisStartError("analysis start must be finite and nonnegative")
    if to_s is not None and (not math.isfinite(to_s) or to_s <= from_s):
        raise ValueError("analysis end must be finite and later than the start")
    if check_floor_y is not None and not 0 < check_floor_y < 1:
        raise ValueError("floor level must be between 0 and 1, exclusive")
    if type(profile_motion_recovery) is not bool:
        raise ValueError("profile motion recovery must be a boolean")
    if recovery_profiles is not None:
        from juggletrack.detect.registered import BallProfile

        if not isinstance(recovery_profiles, list) or any(
                not isinstance(profile, BallProfile) for profile in recovery_profiles):
            raise ValueError("recovery profiles must be a list of BallProfile objects")
    if profile_motion_recovery and not recovery_profiles:
        raise ValueError("profile motion recovery requires explicit recovery profiles")

    # Only a detector pass establishes origin. Replaying arbitrary observations
    # against a video must not promote them to raw detector evidence.
    bind_detector = out_dir is not None and save_intermediates and not isinstance(source, list)
    source_digest = sha256_file(video_path) if bind_detector else None
    frames_decoded = None
    decoded_span = None
    with VideoReader(video_path) as reader:
        info = reader.info
        if isinstance(source, list):
            # Header duration can be stale, especially on variable-rate video.
            if from_s and not any(t >= from_s for _, t, _ in reader.frames()):
                raise AnalysisStartError("analysis start is after the last video frame")
            dets = sorted(
                (d for d in source if d.frame_idx % stride == 0), key=lambda d: d.frame_idx
            )
        else:
            window = None
            if not save_intermediates and (from_s or to_s is not None):
                window = (from_s, to_s)
            dets, frames_decoded = detect_frames(reader, source, stride, required_window=window)
            decoded_span = reader.decoded_span

    # Apply the selection before clustering and static filtering, keeping
    # reusable detector evidence separate from the observations analyzed.
    raw_dets = dets
    if from_s and decoded_span is not None and from_s >= decoded_span.end_exclusive_t:
        raise AnalysisStartError("analysis start is after the last video frame")
    if from_s or to_s is not None:
        dets = [d for d in dets if d.t >= from_s and (to_s is None or d.t < to_s)]
    session = analyze_detections(dets, config)
    for part in session.uncounted or []:
        # The part was counted without the boxes outside the given times.
        part.start_t = max(part.start_t, from_s)
        if to_s is not None:
            part.end_t = min(part.end_t, to_s)
    if from_s:
        session.meta["analysis_from_s"] = from_s
    if to_s is not None:
        session.meta["analysis_to_s"] = to_s
    if decoded_span is not None:
        session.meta.update(decoded_span.metadata())
    if recover_low_catches and (session.drops or check_floor_y is not None):
        from juggletrack.pipeline.low_catches import recover_low_catches as check_return

        session = check_return(
            video_path, dets, session, config or AnalyzeConfig(), floor_y=check_floor_y,
        )
    if recover_color_runs is None:
        recover_color_runs = stride == 1 and not isinstance(source, list)
    if recover_color_runs:
        from juggletrack.pipeline.color_recovery import supplement_color_runs

        session = supplement_color_runs(video_path, info, dets, session, config or AnalyzeConfig())
    if recovery_profiles and not session.runs:
        from juggletrack.pipeline.color_recovery import supplement_registered_runs

        session = supplement_registered_runs(video_path, info, session, recovery_profiles,
                                            config or AnalyzeConfig(),
                                            profile_motion_recovery=profile_motion_recovery)
    if check_floor_y is not None:
        from juggletrack.pipeline.floor import check_floor

        session = check_floor(video_path, dets, session, check_floor_y, config or AnalyzeConfig())
    if isinstance(source, list) and validate_source_frames:
        if ("decoded_end_exclusive_t" not in session.meta
                and any(d.frame_idx >= info.frame_count for d in source)):
            # Pixel recovery had nothing to examine, but a saved frame past
            # the header estimate still deserves an actual EOF check.
            with VideoReader(video_path) as reader:
                for _ in reader.frames():
                    pass
                session.meta.update(reader.decoded_span.metadata())
        frame_count = (int(session.meta["frames_decoded"])
                       if "decoded_end_exclusive_t" in session.meta else info.frame_count)
        check_frames_in_video(source, frame_count)
    session.meta.update(
        video_path=info.path, fps=info.fps, width=info.width, height=info.height,
        frame_count=info.frame_count, duration_s=info.duration, stride=stride,
    )
    if frames_decoded is not None:
        session.meta["frames_decoded"] = frames_decoded

    session.streak_stats = streak_stats(session)

    if out_dir is not None:
        if bind_detector and sha256_file(video_path) != source_digest:
            raise ValueError("source changed during detector analysis")
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        if save_intermediates:
            saved = out / "detections.jsonl"
            if bind_detector:
                stream_digest = save_bound_stream(raw_dets, saved)
                session.meta.update(detector_binding_version=1,
                                    detector_source_sha256=source_digest,
                                    detector_detections_filename=saved.name,
                                    detector_detections_sha256=stream_digest)
            else:
                save_detections_jsonl(raw_dets, saved)
        write_report_atomically(out / "analysis.json", session.model_dump_json(indent=2))
    return OfflineRun(session, dets, info)


def analyze_video(
    video_path: str | Path,
    detector: BallDetector,
    *,
    config: AnalyzeConfig | None = None,
    out_dir: str | Path | None = None,
    save_intermediates: bool = False,
    stride: int = 1,
) -> SessionResult:
    return run_offline(
        video_path, detector, config=config, out_dir=out_dir,
        save_intermediates=save_intermediates, stride=stride,
    ).session
