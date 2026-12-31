"""Debug overlay: draw what the event core concluded on top of the source video."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from contextlib import contextmanager, suppress
from itertools import chain, groupby, pairwise
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING

import cv2
import numpy as np

from juggletrack.arcs.extract import assign_detections
from juggletrack.events.catches import reported_catches
from juggletrack.pipeline.draw import (
    _px,
    _scale,
    draw_arc_tails,
    draw_detections,
    draw_drop_marker,
    draw_hand_line,
    draw_hud,
)
from juggletrack.pipeline.framing import run_ending
from juggletrack.types import Detection, SessionResult, run_hand_line
from juggletrack.video.reader import VideoReader


if TYPE_CHECKING:
    from juggletrack.practice.motion import MotionCue
    from juggletrack.practice.patterns import RunPattern


def _pattern_label(pattern: RunPattern, t: float, window_starts: list[float]) -> str | None:
    """Look up source-time evidence; skipped sparse bins remain unknown."""
    if not pattern.start_t <= t <= pattern.end_t:
        return None
    review = getattr(pattern, "window_review", None)
    if review is None:
        return pattern.family
    window = review.window_at(t, window_starts)
    if window is not None:
        qualifier = "; partial" if window.partial else ""
        return f"window {window.window_index}{qualifier}: {window.evidence.family}"
    return "window: undetermined (no assigned flight evidence)"


def _dim_behind(frame: np.ndarray, text: str, y: int) -> None:
    """Dim the picture where ``draw_hud`` puts this line, so it can be read on a bright sky."""
    s = _scale(frame)
    (w, h), below = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, _px(2, s))
    left, base, pad = _px(10, s), _px(y, s), _px(3, s)
    behind = frame[max(0, base - h - pad):base + below, left - pad:left + w + pad]
    # The rings of --dots tracked are already on the frame. Leave them bright.
    orange = (0, 170, 255)
    rings = cv2.inRange(behind, orange, orange) > 0
    behind //= 3
    behind[rings] = orange


@contextmanager
def _timestamp_writer(out_path: str | Path, fps: float, source_path: str | Path):
    """Atomically publish a flushed overlay; isolate PyAV from OpenCV's libraries."""
    out_path = Path(out_path)
    fd, name = tempfile.mkstemp(
        prefix=f".{out_path.stem}-", suffix=out_path.suffix or ".mp4", dir=out_path.parent,
    )
    os.close(fd)
    temporary = Path(name)
    try:
        if out_path.suffix.lower() not in ("", ".mp4"):
            writer = None
            try:
                def write(image, t):
                    nonlocal writer
                    if writer is None:
                        h, w = image.shape[:2]
                        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps, (w, h))
                        if not writer.isOpened():
                            raise RuntimeError(f"OpenCV could not encode overlay: {out_path}")
                    writer.write(image)

                yield write
                if writer is None:
                    raise ValueError("overlay source contained no decoded frames")
            finally:
                if writer is not None:
                    writer.release()
        else:
            # A file for stderr prevents a blocked encoder if its error output
            # exceeds a pipe buffer. Rendered frames are only streamed over stdin.
            with tempfile.TemporaryFile() as errors:
                process = subprocess.Popen(
                    # -P: never import from the folder in which somebody starts the program.
                    [sys.executable, "-P", "-m", "juggletrack.video.encode_overlay",
                     str(temporary), str(fps), str(Path(source_path).resolve())],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors,
                )
                try:
                    def write(image, t):
                        if not math.isfinite(t) or t < 0:
                            raise ValueError("overlay requires finite nonnegative frame times")
                        h, w = image.shape[:2]
                        if image.shape != (h, w, 3) or image.dtype.name != "uint8":
                            raise ValueError("overlay requires uint8 BGR frames")
                        process.stdin.write(struct.pack("!IId", w, h, t))
                        process.stdin.write(np.ascontiguousarray(image).data)

                    pipe_failed = False
                    try:
                        yield write
                        process.stdin.close()
                    except BrokenPipeError:
                        pipe_failed = True
                    process.wait(timeout=60)
                    if pipe_failed or process.returncode != 0:
                        errors.seek(0)
                        detail = errors.read().decode("utf-8", errors="replace").strip()
                        raise RuntimeError(f"Overlay encoder failed: {detail or process.returncode}")
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
                    with suppress(BrokenPipeError):
                        process.stdin.close()
        os.replace(temporary, out_path)
    finally:
        temporary.unlink(missing_ok=True)


def render_overlay(
    video_path: str | Path,
    session: SessionResult,
    out_path: str | Path,
    *,
    detections: list[Detection] | None = None,
    tail_s: float = 0.4,
    dots: str = "verified",
    patterns: list[RunPattern] | None = None,
    motion: dict[int, list[MotionCue]] | None = None,
) -> None:
    """Render the debug overlay.

    ``dots`` controls which raw detections get drawn as small circles:
    "tracked" adds orange position estimates between verified dots in short gaps.
    "verified" (default) draws only detections the arc gate assigned to a
    fitted arc -- junk detections (e.g. eye pupils) are rejected from counts
    by that same gate, so they're hidden here too, by default, to avoid
    alarming the user with dots that don't affect the result. "all" draws
    every detection (the old, unfiltered behavior). "none" draws no dots.
    """
    if Path(video_path).resolve() == Path(out_path).resolve():
        raise ValueError("overlay output must differ from the source video")
    if dots not in ("verified", "tracked", "all", "none"):
        raise ValueError(f"dots must be 'verified', 'tracked', 'all', or 'none' (got {dots!r})")

    start = session.meta.get("analysis_from_s", 0.)
    stop = session.meta.get("analysis_to_s", math.inf)
    # A replay can supply the original, untrimmed detector stream.
    if detections and (start or stop < math.inf):
        detections = [d for d in detections if start <= d.t < stop]
    dets = list(detections or [])
    if dots == "none":
        dets = []
    elif dots in ("verified", "tracked") and dets:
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
    run_starts = [run.start_t for run in session.runs]
    # Balls in the air at a drop can still be caught after the run's end_t.
    settled = [max([run.end_t, *times]) for run, times in zip(session.runs, catch_times_by_run)]
    arcs_by_id = {a.id: a for a in session.arcs}
    by_run = {p.run_number: p for p in patterns or []}
    window_starts = {
        p.run_number: [w.start_t for w in p.window_review.windows]
        for p in patterns or [] if hasattr(p, "window_review")
    }

    with VideoReader(video_path) as reader, _timestamp_writer(
        out_path, reader.info.fps, video_path,
    ) as write:
        frames = reader.frames()
        if dots == "tracked" and detections:
            from .bridge import tracked

            lines = {i: run_hand_line(run, session.hand_line_y)
                     for run in session.runs for i in run.arc_ids}
            # The bridge reads ahead and draws directly on its inputs. Keep
            # excluded images out even when saved and decoded clocks differ.
            groups = groupby(frames, lambda row: start <= row[1] < stop)
            frames = chain.from_iterable(
                tracked(group, detections, assigned, arcs_by_id, session.hand_line_y, hand_by_arc=lines)
                if selected else group
                for selected, group in groups
            )
        for (idx, t, frame), (_, next_t, _) in pairwise(chain(frames, [(None, math.inf, None)])):
            if not start <= t < stop:
                write(frame, t)
                continue
            active = next(
                (i for i, r in enumerate(session.runs) if r.start_t - 0.5 <= t <= r.end_t + 0.5),
                None,
            )
            # The latest run stays on screen until the next one starts.
            latest = bisect_right(run_starts, t) - 1
            if latest >= 0:
                run = session.runs[latest]
                hud = f"run {latest + 1}/{len(session.runs)}"
                # A last catch can come after the last frame. That frame shows the final number.
                last_frame = next_t >= stop or bisect_right(run_starts, next_t) - 1 > latest
                if t >= settled[latest] or last_frame:
                    hud += f"  catches {run.catches}  {run_ending(run, session.hand_line_y)}"
                else:
                    caught = bisect_right(catch_times_by_run[latest], t)
                    # Only this run's drops, or the count could contradict its ending.
                    dropped = sum(d.t <= t and d.arc_id in run.arc_ids for d in session.drops)
                    hud += f"  catches {caught}  drops {dropped}"
            else:
                hud = f"runs {len(session.runs)}  drops {sum(d.t <= t for d in session.drops)}"
            texts = [(hud, 24)]
            if dots == "tracked" and dets:
                texts.append(("Orange rings = estimates", 72 if by_run else 48))
            if active is not None and by_run:
                pattern = by_run.get(active + 1)
                # An earlier run's padded catch HUD may overlap the next window.
                if (window_starts or motion) and (pattern is None or not pattern.start_t <= t <= pattern.end_t):
                    pattern = next((p for p in by_run.values() if p.start_t <= t <= p.end_t), None)
                if pattern is not None:
                    label = _pattern_label(pattern, t, window_starts.get(pattern.run_number, []))
                    if motion:
                        label = next((cue.label for cue in motion.get(pattern.run_number, [])
                                      if cue.start_t <= t <= cue.end_t), label)
                    if label is not None:
                        texts.append((label, 48))

            # High throws share the top with the text: dim first, so their marks stay bright.
            for text, y in texts:
                _dim_behind(frame, text, y)
            if session.arcs:
                height = (run_hand_line(session.runs[active], session.hand_line_y)
                          if active is not None else session.hand_line_y)
                draw_hand_line(frame, height)
            draw_detections(frame, dets_by_frame.get(idx, []))
            draw_arc_tails(frame, session.arcs, t, tail_s=tail_s)
            for text, y in texts:
                draw_hud(frame, text, y=y)

            for drop in session.drops:
                if drop.t <= t <= drop.t + 0.5:
                    # DropEvent carries no y field (see types.py); recover the
                    # drop's vertical position from its source arc at drop.t,
                    # falling back to the hand line if the arc is unknown.
                    drop_arc = arcs_by_id.get(drop.arc_id)
                    y_frac = drop_arc.y_at(drop.t) if drop_arc is not None else session.hand_line_y
                    draw_drop_marker(frame, drop.x, y_frac)

            write(frame, t)
