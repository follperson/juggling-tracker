"""Debug overlay: draw what the event core concluded on top of the source video."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import cv2

from juggletrack.arcs.extract import assign_detections
from juggletrack.events.catches import reported_catches
from juggletrack.pipeline.draw import (
    draw_arc_tails,
    draw_detections,
    draw_drop_marker,
    draw_hand_line,
    draw_hud,
)
from juggletrack.types import Detection, SessionResult, run_hand_line
from juggletrack.video.reader import VideoReader


if TYPE_CHECKING:
    from juggletrack.practice.patterns import RunPattern


def _pattern_label(pattern: RunPattern, t: float, window_starts: list[float]) -> str | None:
    """Look up source-time evidence; skipped sparse bins remain unknown."""
    if not pattern.start_t <= t <= pattern.end_t:
        return None
    review = getattr(pattern, "window_review", None)
    if review is None:
        return pattern.family
    index = bisect_right(window_starts, t) - 1
    if index >= 0:
        window = review.windows[index]
        if window.start_t <= t < window.end_t or (t == window.end_t == review.end_t):
            qualifier = "; partial" if window.partial else ""
            return f"window {window.window_index}{qualifier}: {window.evidence.family}"
    return "window: undetermined (no assigned flight evidence)"


def render_overlay(
    video_path: str | Path,
    session: SessionResult,
    out_path: str | Path,
    *,
    detections: list[Detection] | None = None,
    tail_s: float = 0.4,
    dots: str = "verified",
    patterns: list[RunPattern] | None = None,
) -> None:
    """Render the debug overlay.

    ``dots`` controls which raw detections get drawn as small circles:
    "verified" (default) draws only detections the arc gate assigned to a
    fitted arc -- junk detections (e.g. eye pupils) are rejected from counts
    by that same gate, so they're hidden here too, by default, to avoid
    alarming the user with dots that don't affect the result. "all" draws
    every detection (the old, unfiltered behavior). "none" draws no dots.
    """
    if dots not in ("verified", "all", "none"):
        raise ValueError(f"dots must be 'verified', 'all', or 'none' (got {dots!r})")

    dets = list(detections or [])
    if dots == "none":
        dets = []
    elif dots == "verified" and dets:
        assigned = assign_detections(dets, session.arcs)
        dets = [d for d, arc_id in zip(dets, assigned) if arc_id != -1]

    dets_by_frame: dict[int, list[Detection]] = defaultdict(list)
    for d in dets:
        dets_by_frame[d.frame_idx].append(d)

    by_arc = {c.arc_id: c.t for c in reported_catches(session)}
    catch_times_by_run = [
        sorted(by_arc[i] for i in run.arc_ids if i in by_arc)
        for run in session.runs
    ]
    arcs_by_id = {a.id: a for a in session.arcs}
    by_run = {p.run_number: p for p in patterns or []}
    window_starts = {
        p.run_number: [w.start_t for w in p.window_review.windows]
        for p in patterns or [] if hasattr(p, "window_review")
    }

    with VideoReader(video_path) as reader:
        w, h = reader.info.width, reader.info.height
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), reader.info.fps, (w, h)
        )
        if not writer.isOpened():
            raise RuntimeError(f"cv2.VideoWriter failed to open: {out_path}")

        for idx, t, frame in reader.frames():
            active = next(
                (i for i, r in enumerate(session.runs) if r.start_t - 0.5 <= t <= r.end_t + 0.5),
                None,
            )
            if session.arcs:
                height = (run_hand_line(session.runs[active], session.hand_line_y)
                          if active is not None else session.hand_line_y)
                draw_hand_line(frame, height)
            draw_detections(frame, dets_by_frame.get(idx, []))
            draw_arc_tails(frame, session.arcs, t, tail_s=tail_s)
            drops_so_far = sum(1 for d in session.drops if d.t <= t)
            if active is not None:
                caught = bisect_right(catch_times_by_run[active], t)
                hud = f"run {active + 1}/{len(session.runs)}  catches {caught}  drops {drops_so_far}"
            else:
                hud = f"runs {len(session.runs)}  drops {drops_so_far}"
            draw_hud(frame, hud)
            if active is not None and by_run:
                pattern = by_run.get(active + 1)
                # An earlier run's padded catch HUD may overlap the next window.
                if window_starts and (pattern is None or not pattern.start_t <= t <= pattern.end_t):
                    pattern = next((p for p in by_run.values() if p.start_t <= t <= p.end_t), None)
                if pattern is not None:
                    label = _pattern_label(pattern, t, window_starts.get(pattern.run_number, []))
                    if label is not None:
                        draw_hud(frame, label, y=48)

            for drop in session.drops:
                if drop.t <= t <= drop.t + 0.5:
                    # DropEvent carries no y field (see types.py); recover the
                    # drop's vertical position from its source arc at drop.t,
                    # falling back to the hand line if the arc is unknown.
                    drop_arc = arcs_by_id.get(drop.arc_id)
                    y_frac = drop_arc.y_at(drop.t) if drop_arc is not None else session.hand_line_y
                    draw_drop_marker(frame, drop.x, y_frac)

            writer.write(frame)
        writer.release()
