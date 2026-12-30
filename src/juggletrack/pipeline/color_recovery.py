"""Recover separate offline runs from visible moving props in gaps between counted runs."""
from __future__ import annotations

from itertools import takewhile
from math import inf, isclose, isfinite, nextafter, sqrt, ulp
from pathlib import Path

from juggletrack.analyze import AnalyzeConfig, _events_from_arcs
from juggletrack.arcs.local_cascade import recover_local_flights
from juggletrack.detect.discover import discover_profiles
from juggletrack.detect.registered import BallProfile, registered_proposals
from juggletrack.events.catches import reported_catches
from juggletrack.events.contact_motion import timed_catches
from juggletrack.types import ColorRecoveredRun, Detection, SessionResult
from juggletrack.video.reader import VideoInfo, VideoReader

# Shorter gaps cannot accommodate a full independently verified recovery run.
MIN_RUN_SPAN_S = 1.


def _same_boundary_time(t: float, boundary: float) -> bool:
    # The absolute floor covers fit arithmetic near zero; two ULPs cover
    # adding a local quadratic root to a later source timestamp. No fraction
    # of recording duration or observation/localization tolerance is allowed.
    return isfinite(boundary) and isclose(
        t, boundary, rel_tol=0., abs_tol=max(1e-12, 2 * ulp(boundary)),
    )


def uncovered_intervals(session: SessionResult, duration: float) -> list[tuple[float, float]]:
    duration = min(duration, session.meta.get("analysis_to_s", inf))
    arcs = {a.id: a for a in session.arcs}
    intervals = []
    for run in session.runs:
        kept = [arcs[i] for i in run.arc_ids if i in arcs]
        lo = min([run.start_t, *(a.t_start for a in kept)])
        hi = max([run.end_t, *(a.t_end for a in kept)])
        intervals.append((lo, hi))
    gaps = []
    cursor = float(session.meta.get("analysis_from_s", 0.))
    for lo, hi in sorted(intervals):
        if min(lo, duration) - cursor >= MIN_RUN_SPAN_S:
            gaps.append((cursor, min(lo, duration)))
        cursor = max(cursor, hi)
    if duration - cursor >= MIN_RUN_SPAN_S:
        gaps.append((cursor, duration))
    return gaps


def _practice_frames(reader: VideoReader, session: SessionResult, only: set[int] | None = None):
    """Frames of the practice window, or just those with an index in ``only``."""
    start = session.meta.get("analysis_from_s", 0.)
    stop = session.meta.get("analysis_to_s", inf)
    return reader.frames(
        wanted=lambda index, t: start <= t < stop and (only is None or index in only))


def _recovery_end(session: SessionResult) -> float:
    # Without a completed source decode, the header cannot bound a real tail.
    # An already-required pixel pass follows the trailing slice through EOF.
    return float(session.meta.get("decoded_end_exclusive_t", inf))


def _record_span(base: SessionResult, reader: VideoReader) -> SessionResult:
    if reader.decoded_span is None:
        return base
    return base.model_copy(update={"meta": {**base.meta, **reader.decoded_span.metadata()}})


def _gap_frames(reader: VideoReader, gaps: list[tuple[float, float]]):
    """Frames inside the gaps, stopping the pass at the first one after the last gap."""
    end = max((hi for _, hi in gaps), default=-inf)

    def in_gap_or_after(index: int, t: float) -> bool:
        return t >= end or any(lo <= t < hi for lo, hi in gaps)

    return takewhile(lambda f: f[1] < end, reader.frames(wanted=in_gap_or_after))


def supplement_color_runs(
    video: str | Path, info: VideoInfo, detections: list[Detection],
    base: SessionResult, cfg: AnalyzeConfig,
) -> SessionResult:
    gaps = uncovered_intervals(base, _recovery_end(base))
    counted = {event.arc_id for event in reported_catches(base)}
    if len(counted) < 2 or not gaps:
        return base
    with VideoReader(video) as reader:
        # Colors are learned at detections, so no other frame is needed.
        frames = _practice_frames(reader, base, {d.frame_idx for d in detections})
        profiles = discover_profiles(frames, detections,
                                     [a for a in base.arcs if a.id in counted], support_arcs=base.arcs)
        if "decoded_end_exclusive_t" not in base.meta:
            # Enrollment stops at its final seed. Finish the same pass once
            # so a saved replay can decide whether a real trailing gap exists.
            for _ in frames:
                pass
        base = _record_span(base, reader)
    gaps = uncovered_intervals(base, _recovery_end(base))
    if not profiles or not gaps:
        return base

    def replay(enrollment: list[BallProfile]) -> SessionResult:
        nonlocal base, gaps
        with VideoReader(video) as reader:
            colors = list(registered_proposals(_gap_frames(reader, gaps), enrollment,
                                               profile_merge_fraction=.75))
            base = _record_span(base, reader)
        gaps = uncovered_intervals(base, _recovery_end(base))
        return add_color_runs(base, colors, gaps, cfg)

    supported = replay(profiles)
    if supported is not base or len(profiles) < 2:
        return supported
    # A small YOLO box can cover just one colored patch of a spinning ball.
    # Test up to twice the visible patch area, with allowance for the drop in
    # saturation under motion blur. The alternative must independently pass
    # the same flight checks in the same gaps.
    broader = [p.model_copy(update={"radius_fraction": min(.499, p.radius_fraction * sqrt(2)),
                                    "saturation_min": max(35., p.saturation_min * .85)})
               for p in profiles]
    return replay(broader)


def add_color_runs(base: SessionResult, colors: list[Detection],
                   gaps: list[tuple[float, float]], cfg: AnalyzeConfig, *,
                   alternating_subgroups: bool = False) -> SessionResult:
    """Add independently verified groups wholly outside the original run evidence."""
    extra_arcs = []
    extra_runs = []
    extra_catches = []
    last_source_t = base.meta.get("decoded_last_t")
    decoded_end = base.meta.get("decoded_end_exclusive_t")
    # DecodedSpan uses nextafter specifically to include the final frame.
    # Only this verified EOF marker has inclusive source-time semantics;
    # an internal gap or an arbitrary caller cutoff remains exclusive.
    has_decoded_end = (isinstance(last_source_t, (int, float)) and isfinite(last_source_t)
                       and decoded_end == nextafter(last_source_t, inf))
    next_id = max((a.id for a in base.arcs), default=-1) + 1
    for lo, hi in gaps:
        includes_final_frame = has_decoded_end and hi == decoded_end
        points = [d for d in colors if lo <= d.t < hi]
        if not points:
            continue
        groups = recover_local_flights(
            points, resid_tol=cfg.resid_tol, min_points=cfg.min_points, min_duration=cfg.min_duration,
            link_max_dt=cfg.link_max_dt, link_max_dist=cfg.link_max_dist, g_range=cfg.g_range,
            static_cell=cfg.static_cell, static_max_span_s=cfg.static_max_span_s,
            alternating_subgroups=alternating_subgroups,
        )
        for group in groups:
            arcs = [a.model_copy(update={"id": next_id + i}) for i, a in enumerate(group.arcs)]
            trial = _events_from_arcs(arcs, points[-1].t, cfg, hand_line_override=group.hand_line)
            if len(trial.runs) != 1 or trial.drops:
                continue
            run = trial.runs[0]
            # Fitting a witnessed launch exactly at the gap edge can put the
            # quadratic root a few floating-point steps on either side. Keep
            # this numerical correction far below any observation tolerance;
            # a genuinely earlier launch still belongs outside this gap.
            if _same_boundary_time(run.start_t, lo):
                run = run.model_copy(update={"start_t": lo})
            if (run.catches != len(arcs) or run.end_t - run.start_t < MIN_RUN_SPAN_S
                    or run.start_t < lo or run.end_t >= hi
                    # The upper edge is exclusive: uncertain equality must
                    # not admit a flight belonging to the neighboring run.
                    or (not includes_final_frame and _same_boundary_time(run.end_t, hi))
                    or any(run.start_t <= old.end_t and old.start_t <= run.end_t for old in extra_runs)):
                continue
            if cfg.estimate_contact_times:
                extra_catches.extend(timed_catches(points, trial))
            extra_runs.append(ColorRecoveredRun(**run.model_dump(), hand_line_y=group.hand_line))
            extra_arcs.extend(arcs)
            next_id += len(arcs)
    if not extra_runs:
        return base
    catches = None
    if cfg.estimate_contact_times:
        catches = sorted([*reported_catches(base), *extra_catches], key=lambda c: (c.t, c.arc_id))
    return base.model_copy(update={
        "arcs": [*base.arcs, *extra_arcs], "runs": sorted([*base.runs, *extra_runs], key=lambda r: r.start_t),
        "catches": catches,
        "uncounted": [(start, end) for start, end in base.uncounted or []
                      if not any(r.start_t < end and r.end_t > start for r in extra_runs)] or None,
        "meta": {**base.meta, "color_recovered_runs": sum(isinstance(r, ColorRecoveredRun) for r in base.runs)
                 + len(extra_runs),
                 "color_recovered_catches": sum(r.catches for r in [*base.runs, *extra_runs]
                                                if isinstance(r, ColorRecoveredRun))},
    })


def supplement_registered_runs(
    video: str | Path, info: VideoInfo, base: SessionResult,
    profiles: list[BallProfile], cfg: AnalyzeConfig, *, profile_motion_recovery: bool = False,
) -> SessionResult:
    """Use explicitly enrolled source-pixel colors only after an empty analysis.

    Unlike automatic recovery this needs no seed catches. It may try maximal
    alternating subgroups, each subject to the original physical verifier.
    """
    if base.runs or not profiles:
        return base
    gaps = uncovered_intervals(base, _recovery_end(base))
    if not gaps:
        return base
    with VideoReader(video) as reader:
        colors = list(registered_proposals(_gap_frames(reader, gaps), profiles,
                                           profile_merge_fraction=.75))
        base = _record_span(base, reader)
    gaps = uncovered_intervals(base, _recovery_end(base))
    recovered = add_color_runs(base, colors, gaps, cfg, alternating_subgroups=True)
    if profile_motion_recovery:
        from juggletrack.detect.profile_motion import (
            merge_profile_motion, merge_profile_motion_temporal, profile_motion_proposals,
        )

        # Retain motion witnesses across gaps inside the selected practice interval.
        with VideoReader(video) as reader:
            motion = list(profile_motion_proposals(_practice_frames(reader, base), profiles))
            width, height = reader.info.width, reader.info.height
            recovered = _record_span(recovered, reader)
        combined = merge_profile_motion(colors, motion, profiles, width, height)
        enrolled = recovered
        gaps = uncovered_intervals(enrolled, _recovery_end(enrolled))
        recovered = add_color_runs(enrolled, combined, gaps, cfg, alternating_subgroups=True)
        if len(recovered.runs) > len(enrolled.runs) and motion:
            from functools import cache

            from juggletrack.pipeline.profile_flights import complete_profile_runs

            @cache
            def temporal_fit():
                points = merge_profile_motion_temporal(colors, motion, profiles, width, height)
                return add_color_runs(enrolled, points, gaps, cfg, alternating_subgroups=True)

            motion_fit = add_color_runs(enrolled, motion, gaps, cfg, alternating_subgroups=True)
            recovered = complete_profile_runs(recovered, enrolled, motion_fit, temporal_fit, motion, cfg)
        recovered = recovered.model_copy(update={
            "meta": {**recovered.meta, "profile_motion_recovery": True},
        })
    if not recovered.runs:
        return recovered
    return recovered.model_copy(update={
        "meta": {**recovered.meta, "registered_recovery_profiles": len(profiles)},
    })
