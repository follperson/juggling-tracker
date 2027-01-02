"""Live capture loop: webcam or file -> detector -> RealtimeAnalyzer -> HUD.

cv2 is allowed at module scope here (unlike arcs/extract.py, realtime.py):
this is the capture/display layer, mirroring video/reader.py's carve-out.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Literal

import cv2
import numpy as np

from juggletrack.arcs.extract import assign_detections
from juggletrack.detect import BallDetector
from juggletrack.detect.yolo import YOLODetector
from juggletrack.pipeline.draw import (
    draw_arc_tails,
    draw_detections,
    draw_hand_line,
)
from juggletrack.pipeline.drop_timeline import DropTimeline
from juggletrack.pipeline.framing import LeavingThrows, PictureRate, hands_too_low
from juggletrack.pipeline.live_text import LatestStreak, dim_live_text, draw_live_text, latest_with_catch
from juggletrack.pipeline.realtime import RealtimeAnalyzer, RealtimeConfig, RealtimeState, RunRecord
from juggletrack.practice.motion import MotionPreview
from juggletrack.types import Arc, CatchEvent, Detection
from juggletrack.video.recording import LiveRecording


def _hud_lines(state: RealtimeState, run_history: list[int], fps: float) -> list[str]:
    """The live HUD's text, as plain strings (no cv2 -- easy to test in
    isolation). Branches on run_active like the offline overlay's
    idle/active HUD (pipeline/overlay.py) instead of always showing
    "run N" with a stale catches_current_run of 0 between runs. A second
    line (spec §8's "run history") lists the last few completed runs'
    catch counts, when any exist yet."""
    if state.run_active:
        main = (
            f"run {state.runs_completed + 1}  catches {state.catches_current_run}"
            f"  drops seen {state.drops_total}  fps {fps:.0f}"
        )
    else:
        main = (
            f"runs {state.runs_completed}  catches {getattr(state, 'primary_catches_total', state.catches_total)}"
            f"  drops seen {state.drops_total}  fps {fps:.0f}"
        )
    if hasattr(state, "supplemental_catches_total"):
        main = "primary " + main
    lines = [main]
    if hasattr(state, "supplemental_catches_total"):
        lines.append(f"color cohorts {state.supplemental_cohorts_completed}"
                     f"  catches {state.supplemental_catches_total}")
        lines.append(f"attached support withheld {state.attached_support_withheld_catches_total}")
        lines.append(f"combined catches {state.catches_total}"
                     f"  primary overlaps {state.suppressed_primary_catches_total}")
        if state.supplemental_cohort_history:
            lines.append("color history: " + ", ".join(
                str(c) for c in state.supplemental_cohort_history))
    if hasattr(state, "color_enrollment_status"):
        lines.append(f"color enrollment {state.color_enrollment_status}"
                     f"  prefix {state.color_calibration_until:g}s")
    if run_history:
        label = "primary history: " if hasattr(state, "supplemental_catches_total") else "history: "
        lines.append(label + ", ".join(str(c) for c in run_history[-5:]))
    # A catch that no saved streak holds yet counts in the total only. Account
    # for the difference between runs, when the total is on screen.
    if not state.run_active and len(run_history) == state.runs_completed:
        total = getattr(state, "primary_catches_total", state.catches_total)
        other = total - sum(run_history)
        prefix = "primary " if hasattr(state, "supplemental_catches_total") else ""
        if other >= 0 and len(run_history) > 5:
            lines.append(f"{prefix}catches in earlier runs: {sum(run_history[:-5])}")
        if other > 0:
            lines.append(f"other {prefix}catches: {other}")
    return lines


# The first is the Enter key of a number pad on a Mac.
_ENTER = (3, 10, 13)
_ESCAPE = 27
# The arrow keys of a Mac.
_LEFT, _RIGHT = 0xF702, 0xF703


def _wait_key(delay: int) -> int:
    """The pressed key, 255 without one. The keys of a Mac that write no character, such as
    the arrows, keep their whole code: its low byte can be an Enter, a digit or a correction key."""
    code = cv2.waitKeyEx(delay)
    return code if 0xF700 <= code <= 0xF8FF else code & 0xFF


@dataclass(frozen=True)
class _Length:
    """The length of a streak as the person counted it."""

    run: int
    catches: int


@dataclass
class PracticeScore:
    """Keep practice adjustments separate from automatic confirmations."""

    primary_runs: tuple[RunRecord, ...] = ()
    # The hand line of each streak, by its place in primary_runs. A streak that
    # only the last analysis finds has none.
    hand_lines: dict[int, float] = field(default_factory=dict)
    # The fewest pictures a second that a webcam gave over ten seconds. None for a file
    # and for a session too short to tell.
    slowest_rate: float | None = None
    # The digits of a streak length before Enter.
    typed: str = ""
    # When the latest digit came of a number that an open streak spoiled. Enter ends the number.
    _early_t: float = float("-inf")
    # The run that the keys correct, when it can be another than the latest: while a number
    # is typed, and in the final review.
    _chosen: int | None = None
    # Integers take a catch from a specific primary run. Total-only edits and streak
    # edits share a single undo order, even across breaks.
    _edits: list[int | _Length | Literal["catch", "drop", "add_drop"]] = field(default_factory=list)

    @property
    def edited(self) -> bool:
        return bool(self._edits)

    @property
    def removed(self) -> int:
        """Number of catches removed, including streak corrections. Lengths that the
        person entered can add more than was removed, which makes it negative."""
        return (self._edits.count("catch") + sum(run.catches for run in self.primary_runs)
                - sum(self._counts))

    @property
    def removed_drops(self) -> int:
        return self._edits.count("drop")

    @property
    def added_drops(self) -> int:
        return self._edits.count("add_drop")

    @property
    def has_drop_edits(self) -> bool:
        return bool(self.removed_drops or self.added_drops)

    def drop_total(self, state: RealtimeState) -> int:
        return state.drops_total + self.added_drops - self.removed_drops

    @property
    def _counts(self) -> list[int]:
        """Practice counts in primary record order. An entered length replaces the count,
        so a catch that the counter confirms later does not change it."""
        counts = [run.catches for run in self.primary_runs]
        for edit in self._edits:
            if isinstance(edit, _Length):
                counts[edit.run] = edit.catches
            elif isinstance(edit, int):
                counts[edit] -= 1
        return counts

    def catch_total(self, state: RealtimeState) -> int:
        return max(0, state.catches_total - self.removed)

    @property
    def primary_run_catches(self) -> list[int] | None:
        """Practice counts in primary record order, only for streak edits."""
        return self._counts if any(isinstance(edit, (int, _Length)) for edit in self._edits) else None

    @property
    def primary_run_entered(self) -> list[bool] | None:
        """Whether the person entered the length of each primary run, only if they did."""
        entered = {edit.run for edit in self._edits if isinstance(edit, _Length)}
        return [run in entered for run in range(len(self.primary_runs))] if entered else None

    @property
    def latest(self) -> int | None:
        """The place of the primary run that the large number shows. Without any catch, the last."""
        if not self.primary_runs:
            return None
        latest = latest_with_catch(self.primary_runs, self._counts)
        return len(self.primary_runs) - 1 if latest is None else latest

    @property
    def run(self) -> int | None:
        """The place of the primary run that the keys correct."""
        return self.latest if self._chosen is None else self._chosen

    @property
    def _catches_edited(self) -> bool:
        return any(edit not in ("drop", "add_drop") for edit in self._edits)

    @property
    def can_shorten(self) -> bool:
        return self.run is not None and self._counts[self.run] > 0

    def handle_key(self, key: int, state: RealtimeState, *, final: bool = False) -> None:
        digit = ord("0") <= key <= ord("9")
        if key in _ENTER:
            self._early_t = float("-inf")
        if state.run_active:
            if digit or self.typed:
                self._early_t = state.t
            # A number without Enter must not reach the next streak.
            self.typed = ""
        elif digit and not final and state.t - self._early_t < 1:
            # The rest of a number that was begun before the streak closed is another number.
            self._early_t = state.t
        elif digit:
            if self.run is not None and len(self.typed) < 4:
                # A late catch can make another run the latest. The number stays with this one.
                self._chosen = self.run
                self.typed = str(int(self.typed + chr(key)))
        elif self.typed:
            # The other keys do nothing until the number is entered or gone.
            if key in _ENTER:
                self._edits.append(_Length(self.run, int(self.typed)))
                self.typed = ""
            elif key in (8, 127, ord("u")):
                self.typed = self.typed[:-1]
            elif key == _ESCAPE:
                self.typed = ""
        elif key == ord("u") and self._edits:
            match self._edits.pop():
                case _Length(run=run) | int(run):
                    self._chosen = run
        elif key == ord("a") and final:
            # A break can still have a late confirmation waiting to arrive.
            self._edits.append("add_drop")
        elif key == ord("d") and self.drop_total(state) > 0:
            self._edits.append("drop")
        elif key in (ord("p"), ord("n"), _LEFT, _RIGHT) and final and self.primary_runs:
            step = -1 if key in (ord("p"), _LEFT) else 1
            self._chosen = min(max(self.run + step, 0), len(self.primary_runs) - 1)
        elif key == ord("-") or (key == ord("s") and self.can_shorten):
            before = self.catch_total(state)
            self._edits.append("catch" if key == ord("-") else self.run)
            if self.catch_total(state) == before:
                self._edits.pop()
        if not self.typed and not final:
            self._chosen = None

    def remove_hint(self) -> str:
        if self.can_shorten:
            return f"[-] catch -1  [s] run {self.run + 1} & total -1"
        return "[-] catch -1"

    def hint(self, state: RealtimeState) -> str:
        if state.run_active:
            return ""
        if self._catches_edited:
            return f"Practice {self.catch_total(state)} catches"
        return self.remove_hint() if state.catches_total else ""

    def hints(self, state: RealtimeState) -> list[str]:
        if state.run_active:
            return []
        if self.typed:
            return [f"Run {self.run + 1}: {self._counts[self.run]} catches -> {self.typed}_",
                    "[Enter] save  [Backspace] delete"]
        lines = []
        if self._edits:
            last = self._edits[-1]
            kind = ("entered length" if isinstance(last, _Length) else
                    "drop edit" if last in ("drop", "add_drop") else "catch edit")
            lines.append(f"[u] undo {kind}")
        if self.has_drop_edits:
            lines.append(f"Practice drops {self.drop_total(state)}")
        if self.drop_total(state) > 0:
            lines.append("[d] drop -1")
        if catch_hint := self.hint(state):
            lines.append(catch_hint)
            if self._catches_edited and self.catch_total(state):
                lines.append(self.remove_hint())
        if self.run is not None:
            lines.append(f"[0-9] real length of run {self.run + 1}")
        return lines


def _score_view(practice: PracticeScore, state: RealtimeState) -> np.ndarray:
    """Show the editable totals alongside the automatic count after capture stops."""
    image = np.full((432, 720, 3), (38, 29, 22), dtype=np.uint8)
    white, muted, mint = (248, 245, 239), (190, 175, 158), (182, 230, 108)

    def text(x, y, message, scale=.58, color=white, thickness=1):
        cv2.putText(image, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                    thickness, cv2.LINE_AA)

    text(32, 43, "Practice score", .84, thickness=2)
    text(549, 42, "[Enter] Save" if practice.typed else "[Enter] Done", color=mint)
    catches = practice.catch_total(state)
    drops = practice.drop_total(state)
    for x, label, value, original in (
        (32, "Catches", catches, state.catches_total),
        (380, "Drops" if practice.has_drop_edits else "Drops seen", drops, state.drops_total),
    ):
        text(x, 94, label, .68)
        text(x, 154, str(value), 1.65, mint, 3)
        text(x, 187, f"Automatic {original}", color=muted)
    counts = practice.primary_run_catches or [r.catches for r in practice.primary_runs]
    if counts:
        run = practice.run
        length = f"{counts[run]} -> {practice.typed}_" if practice.typed else f"{counts[run]}"
        text(32, 232, f"Run {run + 1} of {len(counts)}:  {length}", color=mint)
        text(32, 262, f"Automatic {practice.primary_runs[run].catches}", color=muted)
        text(380, 262, f"Best run {max(counts)}")
    cv2.line(image, (32, 284), (688, 284), (91, 73, 60))
    if practice.typed:
        text(32, 320, "[Backspace] Delete a digit")
        return image
    if practice.edited:
        text(494, 232, "[u] Undo last edit", color=mint)
    if catches:
        text(32, 320, "[-] Remove a catch")
        if practice.can_shorten:
            text(32, 358, "[s] This run and total -1")
    text(380, 320, "[a] Add a missed drop")
    if drops:
        text(380, 358, "[d] Remove a drop")
    if counts:
        text(32, 396, "[0-9] Type this run's real length")
    if len(counts) > 1:
        text(380, 396, "[p] [n] Previous, next run")
    return image


def _review_score(practice: PracticeScore, state: RealtimeState, stop: SessionStop | None = None) -> None:
    """Use the break controls on the final score, including late confirmations."""
    title = "juggletrack score"
    try:
        cv2.imshow(title, _score_view(practice, state))
        while stop is None or not stop.requested:
            key = _wait_key(50)
            done = key in (*_ENTER, _ESCAPE) and not practice.typed
            if done or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key != 255:
                practice.handle_key(key, state, final=True)
                cv2.imshow(title, _score_view(practice, state))
    except cv2.error as exc:
        print(f"warning: practice score window unavailable ({exc})", file=sys.stderr)
    except KeyboardInterrupt:
        pass
    finally:
        with suppress(cv2.error, KeyboardInterrupt):
            cv2.destroyWindow(title)


# Consecutive failed reads a webcam is allowed before it counts as gone: a
# dropped frame is a transient hiccup, not a stopped camera.
_WEBCAM_READ_RETRIES = 3


class SourceOpenError(ValueError):
    """The capture could not open the source."""


# `uv run` can pass a signal on, so one key press may arrive twice.
_REPEAT_S = 1.0


class SessionStop:
    """Ends a live session early and keeps what it counted.

    The first Ctrl-C, SIGTERM or closed terminal sets ``requested``. The loop then ends
    after the current picture, so nothing interrupts the counter halfway. Repeats within
    a second belong to the same request. A later one raises KeyboardInterrupt, the way
    out of a hang, unless that is inside a single call of a C library. After
    ``forgive_one`` the next signal counts as the first again.
    """

    def __init__(self) -> None:
        self.requested = False
        # The error that ended the loop, until ``raise_error``.
        self.error: Exception | None = None
        self._pressed = False
        self._quiet_until = 0.0

    def _on_signal(self, _signum, _frame) -> None:
        again = self._pressed
        if again and time.monotonic() < self._quiet_until:
            return
        self.requested = self._pressed = True
        self._quiet_until = time.monotonic() + _REPEAT_S
        if again:
            raise KeyboardInterrupt

    def forgive_one(self) -> None:
        """Take the next signal as a first one, so that it does not interrupt the saving."""
        self._pressed = False

    def raise_error(self) -> None:
        """Raise the error that ended the loop, if any. Call this once the session is saved."""
        error, self.error = self.error, None
        if error is not None:
            raise error

    @contextmanager
    def on_signals(self) -> Iterator[None]:
        previous = {}
        for name in ("SIGINT", "SIGTERM", "SIGHUP"):
            number = getattr(signal, name, None)  # Windows has no SIGHUP.
            # nohup and background jobs ignore a signal on purpose.
            if number is not None and signal.getsignal(number) != signal.SIG_IGN:
                previous[number] = signal.signal(number, self._on_signal)
        try:
            yield
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)
            if self.error is not None:
                # A later error ended the command. Python shows only that one.
                traceback.print_exception(self.error)


class SetupCancelled(Exception):
    """Camera setup ended before practice started."""


def _warmup_frame(frame: np.ndarray) -> np.ndarray:
    """Keep a private preview image even when the camera reuses its buffer."""
    h, w = frame.shape[:2]
    scale = 640 / max(h, w)
    if scale >= 1:
        return frame.copy()
    size = max(1, round(w * scale)), max(1, round(h * scale))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


_OUTSIDE_CAMERA = (183, 92, 24)
_DETAIL_RADIUS = 64


def _ball_detail(frame: np.ndarray, detections: list[Detection]) -> np.ndarray | None:
    """Keep a small source crop even if zoom is first requested during replay."""
    # Multiple proposals can describe one ball. The pane shows the
    # detector's first choice, never a second opinion on framing.
    if not detections:
        return None
    ball = max(detections, key=lambda d: d.confidence)
    if sum(d.confidence == ball.confidence for d in detections) > 1:
        return None
    return _crop_at(frame, ball)


def _crop_at(
    frame: np.ndarray, ball: Detection, *, radius: int = _DETAIL_RADIUS,
) -> np.ndarray | None:
    if not (0 <= ball.x <= 1 and 0 <= ball.y <= 1 and 0 < ball.confidence <= 1):
        return None
    h, w = frame.shape[:2]
    x = min(round(ball.x * w), w - 1)
    y = min(round(ball.y * h), h - 1)
    # Keep the detection centered. Moving the crop inwards at an edge
    # would make it hard to tell which part of a throw left the picture.
    left, top = max(0, x - radius), max(0, y - radius)
    right, bottom = min(w, x + radius), min(h, y + radius)
    patch = np.full((2 * radius, 2 * radius, 3), _OUTSIDE_CAMERA, dtype=frame.dtype)
    x0, y0 = radius + left - x, radius + top - y
    patch[y0:y0 + bottom - top, x0:x0 + right - left] = frame[top:bottom, left:right]
    return patch


@dataclass
class _SetupDetail:
    patch: np.ndarray | None
    missing: bool


def _with_ball_detail(view: np.ndarray, detail: _SetupDetail) -> np.ndarray:
    """Show native camera pixels beside the unchanged whole-throw view."""
    height, width = view.shape[:2]
    shown = cv2.copyMakeBorder(view, 0, max(0, 332 - height), 0, 280, cv2.BORDER_CONSTANT)
    panel = shown[:, width:]
    panel[:] = (32, 29, 26)
    font = cv2.FONT_HERSHEY_SIMPLEX
    white = (240, 240, 240)
    patch = detail.patch
    label = "Top detection   2x"
    if detail.missing and patch is not None:
        label = "Last position 1x (no detection)" if patch.shape[1] == 256 else "Last position (no detection)"
    cv2.putText(panel, label, (12, 25), font, .62, white, 1, cv2.LINE_AA)
    if patch is None:
        cv2.putText(panel, "No clear detection", (24, 171), font, .55, white, 1, cv2.LINE_AA)
    else:
        panel[38:294, 12:268] = cv2.resize(patch, (256, 256), interpolation=cv2.INTER_NEAREST)
        panel[307:321, 12:34] = _OUTSIDE_CAMERA
        cv2.putText(panel, "Outside camera view", (44, 320), font, .55, white, 1, cv2.LINE_AA)
    return shown


def _setup_view(
    frame: np.ndarray, hint: str | None = None, *, held: str | None = None, imgsz: int | None = None,
) -> np.ndarray:
    """Show the entire throw at the same size in warm-up and replay."""
    controls = "P replay   R reset   SPACE start   Q quit"
    if hint is None:
        lines = (
            f"{held or 'Replay   0.5x'}   Z zoom",
            "J previous frame   K next frame",
            "P live   R reset   SPACE start   Q quit",
        )
    else:
        title = "Setup   Toss one ball   Z zoom"
        if imgsz is not None:
            shortcut = "3 for 320" if imgsz == 640 else "6 for 640"
            title = f"Toss 1 ball  Z zoom  {imgsz}px  {shortcut}"
        lines = (title, hint, controls)

    # Size both footers from the longest row so P never resizes the window.
    font = cv2.FONT_HERSHEY_SIMPLEX
    height, width = frame.shape[:2]
    scale = min(.8, .94 * width / cv2.getTextSize(controls, font, 1, 1)[0][0])
    line_height = max(18, round(40 * scale))
    view = cv2.copyMakeBorder(frame, 0, len(lines) * line_height, 0, 0, cv2.BORDER_CONSTANT)
    for i, line in enumerate(lines, 1):
        y = height + i * line_height - line_height // 4
        color = (160, 230, 255) if i == 2 else (235, 235, 235)
        cv2.putText(view, line, (int(width * .03), y), font, scale, color, 1, cv2.LINE_AA)
    return view


def _setup_read(cap) -> tuple[bool, np.ndarray | None]:
    """Some camera backends raise on disconnect instead of returning False."""
    try:
        return cap.read()
    except cv2.error:
        return False, None


def _reconnect_camera(cap, source: int, stop: SessionStop | None) -> None:
    """Reopen the same index only on request. The user checks the new view before practice."""
    if stop is not None and stop.requested:
        raise SetupCancelled("Setup cancelled")
    cap.release()
    title = "juggletrack live"
    prompt = np.zeros((176, 640, 3), np.uint8)
    lines = (f"Camera {source} stopped", "Reconnect it and press C to try again",
             "Q to quit   Closes after 30 seconds")
    for row, line in enumerate(lines):
        cv2.putText(prompt, line, (24, 48 + 48 * row), cv2.FONT_HERSHEY_SIMPLEX,
                    .85, (235, 235, 235), 2, cv2.LINE_AA)
    try:
        cv2.imshow(title, prompt)
        # Pump window events and check for a stop signal while the device is gone.
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            key = _wait_key(100)
            if (key in (ord("q"), ord("Q"), _ESCAPE) or (stop is not None and stop.requested)
                    or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1):
                raise SetupCancelled("Setup cancelled")
            if key in (ord("c"), ord("C")):
                with suppress(cv2.error):
                    if cap.open(source):
                        return
                cap.release()
                if stop is not None and stop.requested:
                    raise SetupCancelled("Setup cancelled")
                prompt[:64] = 0
                cv2.putText(prompt, f"Camera {source} still unavailable", (24, 48),
                            cv2.FONT_HERSHEY_SIMPLEX, .85, (160, 230, 255), 2, cv2.LINE_AA)
                cv2.imshow(title, prompt)
    except cv2.error as exc:
        raise SetupCancelled("Camera stopped during setup") from exc
    raise SetupCancelled("Camera stopped during setup")


def _camera_setup(
    cap, detector: BallDetector, stop: SessionStop | None = None, *, allow_resize: bool = True,
) -> bool:
    """Return True on Space, False if the camera stops sending pictures."""
    from juggletrack.pipeline.framing import SETUP_REPLAY_S, FramingCheck

    # Change the same detector that will count practice. Fixed exports and
    # sessions with a separate calibration size keep their requested settings.
    adjustable = (detector if allow_resize and isinstance(detector, YOLODetector)
                  and detector.variable_imgsz and detector.imgsz in (320, 640) else None)
    check = FramingCheck()
    # Two seconds at up to 60 Hz. Only the optional warm-up owns this history.
    history: deque[tuple[float, np.ndarray, _SetupDetail]] = deque(maxlen=121)
    zoom = False
    replay = False
    cursor = 0
    paused = False
    playback_origin = None
    start = time.monotonic()
    idx = 0
    read_retries_left = _WEBCAM_READ_RETRIES
    while True:
        if stop is not None and stop.requested:
            raise SetupCancelled("Setup cancelled")
        ok, frame = _setup_read(cap)
        if not ok:
            if read_retries_left > 0:
                read_retries_left -= 1
                continue
            return False
        read_retries_left = _WEBCAM_READ_RETRIES
        t = time.monotonic() - start
        if replay:
            # Continue reading the camera. Space must always start practice
            # on the next fresh frame, including halfway through playback.
            if playback_origin is None:
                playback_origin = (history[cursor][0], t)
            if not paused:
                first, started = playback_origin
                target = first + (t - started) / 2
                # Keep every buffered frame reachable even if a slow camera
                # read skips a frame during automatic playback.
                while cursor + 1 < len(history) and history[cursor + 1][0] <= target:
                    cursor += 1
            _, overview, detail = history[cursor]
            held = f"Paused   {cursor + 1}/{len(history)}" if paused else None
            preview = _setup_view(overview, held=held)
        else:
            while history and t - history[0][0] > SETUP_REPLAY_S:
                history.popleft()
            overview = _warmup_frame(frame)
            detections = detector.detect(frame, idx, t)
            message = check.preview(frame, t, detections)
            # Save pixels from this exposure even if only the previous
            # position is known. Replay keeps the label with the crop.
            last = check.last_position if not detections else None
            if last is None:
                detail = _SetupDetail(_ball_detail(frame, detections), missing=False)
            else:
                # Widen the view if recent motion could take the ball
                # beyond the crop. Never move the center on a guess.
                radius = _DETAIL_RADIUS
                if check.estimated_travel_px(t) >= radius:
                    radius *= 2
                patch = _crop_at(frame, last, radius=radius)
                detail = _SetupDetail(patch, missing=patch is not None)
            history.append((t, overview, detail))
            preview = _setup_view(overview, message, imgsz=adjustable.imgsz if adjustable else None)
        if zoom:
            preview = _with_ball_detail(preview, detail)
        idx += 1
        try:
            cv2.imshow("juggletrack live", preview)
            key = _wait_key(1)
        except cv2.error as exc:
            raise SetupCancelled("Camera setup requires a working display") from exc
        if key == ord(" "):
            return True
        if key in (ord("q"), ord("Q"), 27):
            raise SetupCancelled("Setup cancelled")
        if key in (ord("z"), ord("Z")):
            zoom = not zoom
        resize = False
        if adjustable and not replay and key in (ord("3"), ord("6")):
            size = 320 if key == ord("3") else 640
            if size != adjustable.imgsz:
                adjustable.imgsz = size
                resize = True
        toggle = key in (ord("p"), ord("P"))
        if toggle and not replay:
            replay = True
            # Start with the new view. J can still step back across the move.
            cursor = check.replay_start(history)
            # One new picture would otherwise flash past in a single tick.
            paused = cursor > 0 and cursor == len(history) - 1
        elif replay and key in (ord("j"), ord("J"), ord("k"), ord("K")):
            paused = True
            delta = -1 if key in (ord("j"), ord("J")) else 1
            cursor = min(len(history) - 1, max(0, cursor + delta))
        elif resize or key in (ord("r"), ord("R")) or (
            replay and (toggle or (not paused and cursor == len(history) - 1))
        ):
            # A new detector size or camera position invalidates earlier guidance.
            check = FramingCheck()
            history.clear()
            playback_origin = None
            replay = False


def _keep_screen_on() -> subprocess.Popen | None:
    """macOS turns the display off when nobody touches a key, as in a long practice.
    The helper also ends by itself with this process."""
    try:
        return subprocess.Popen(["/usr/bin/caffeinate", "-d", "-w", str(os.getpid())])
    except OSError:
        return None


def _print_hint(message: str) -> None:
    """Print a hint. When nobody reads stderr any more, for example after Ctrl-C
    with ``2>&1 | tee``, the hint is lost and the session goes on."""
    with suppress(OSError):
        print(f"hint: {message}", file=sys.stderr)


def run_live(
    source: int | str,
    detector: BallDetector,
    *,
    config: RealtimeConfig | None = None,
    display: bool = True,
    max_frames: int | None = None,
    on_state: Callable[[RealtimeState, np.ndarray], None] | None = None,
    drop_timeline: DropTimeline | None = None,
    catch_events: list[dict] | None = None,
    recovery_profiles: list | None = None,
    recovery_after: float = 0.,
    learn_colors_for: float | None = None,
    color_enrollment: dict | None = None,
    calibration_detector: BallDetector | None = None,
    color_support_evidence: dict | None = None,
    color_preview=None,
    practice: PracticeScore | None = None,
    review_score: bool = False,
    check_floor_y: float | None = None,
    check_framing: bool = False,
    preview_catches: bool = False,
    pattern_motion: bool = False,
    stop: SessionStop | None = None,
    recording: LiveRecording | None = None,
) -> tuple[RealtimeState, float]:
    """Run the realtime engine over a webcam (``source: int``) or file
    (``source: str``) until the stream ends, ``max_frames`` is reached,
    the user presses Ctrl-C, or (when ``display``) the user presses ``q``.

    With ``stop``, a request there ends the session too. An error after the
    first counted frame is then stored in ``stop.error`` instead of raised.

    Returns ``(final_state, mean_processing_fps)`` -- ``final_state`` comes
    from ``RealtimeAnalyzer.finalize()`` so a run still open at the last
    frame is force-closed exactly like the offline analyzer would close it.
    ``mean_processing_fps`` is warmup-corrected: the first couple of
    frame-to-frame intervals can carry residual cap-open/backend-init
    latency and would otherwise drag a from-the-start mean down.
    """
    if check_floor_y is not None and not 0 < check_floor_y < 1:
        raise ValueError("check_floor_y must be strictly between 0 and 1")
    if review_score and (not display or practice is None):
        raise ValueError("score review requires a display and a practice score")
    if learn_colors_for is not None and (recovery_profiles or recovery_after):
        raise ValueError("learn_colors_for cannot be combined with explicit color profiles or activation")
    if color_preview is not None and not recovery_profiles and learn_colors_for is None:
        raise ValueError("color previews require enrolled profiles or streaming enrollment")
    if calibration_detector is not None and learn_colors_for is None:
        raise ValueError("calibration_detector requires learn_colors_for")
    learner = None
    if learn_colors_for is not None:
        from juggletrack.pipeline.live_enrollment import StreamingColorEnrollment

        learner = StreamingColorEnrollment(learn_colors_for, config or RealtimeConfig())
    if check_framing and (not display or isinstance(source, str)):
        raise ValueError("camera setup requires a webcam and display")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SourceOpenError(f"could not open source: {source!r}")
    fps_meta = cap.get(cv2.CAP_PROP_FPS) or 30.0
    is_file = isinstance(source, str)
    # A file source's own frame count, known up front -- lets the loop tell
    # a clean end-of-stream apart from stopping well short of it (see the
    # short-read warning in `finally` below).
    expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0

    if drop_timeline is not None:
        if check_floor_y is not None:
            drop_timeline.report["check_floor_y"] = check_floor_y
        drop_timeline.report.update(
            file_fps_metadata=fps_meta if is_file else None,
            expected_file_frames=expected_frames if is_file else None,
        )
    analyzer = RealtimeAnalyzer(config)
    analyzer.preview_catches = preview_catches
    analyzer.preview_motion = pattern_motion
    paired = None
    use_paired = config is not None and config.catch_matching == "paired"
    if use_paired or check_floor_y is not None:
        from juggletrack.pipeline.paired_landing import PairedLanding

        paired = PairedLanding(analyzer.cfg)
        if use_paired:
            analyzer.check_parallel = paired.recover
            analyzer.check_fall = paired.fell_through
        if check_floor_y is not None:
            analyzer.check_lift = partial(paired.lifted, floor=check_floor_y)
            if analyzer.cfg.catch_matching in ("flight", "paired"):
                analyzer.check_slip = partial(paired.slipped, floor=check_floor_y)
    color = None
    if recovery_profiles:
        from juggletrack.pipeline.live_color import LiveColorRecovery

        color = LiveColorRecovery(recovery_profiles, analyzer.cfg, after=recovery_after)
    catch_source = "primary"
    if drop_timeline is not None and drop_timeline.provisional:
        analyzer.capture_drop_candidates = True
    calibration_detector_calls = 0
    idx = 0
    t_wall0: float | None = None
    frame_ts: list[float] = []
    fps_ema = 0.0
    run_history: list[int] = []
    leaving = LeavingThrows()
    motion = MotionPreview() if pattern_motion else None
    framing_hint = ""
    framing_hint_t = 0.0
    pictures = PictureRate()
    got = perf_counter()
    printed_hints: set[str] = set()
    latest_streak = LatestStreak()
    # For the large text. A hint stays until the next streak, so it does not flicker.
    hints: set[str] = set()
    records: tuple[RunRecord, ...] = ()
    # The hand line in every frame of the running streak.
    hand_lines: list[float] = []
    hands_low = False

    def judge_hands() -> bool:
        """Whether the streak that just closed had its hands too low. The first says so."""
        records = analyzer.run_records
        line = median(hand_lines)
        hand_lines.clear()
        if practice is not None:
            practice.hand_lines[len(records) - 1] = line
        low = hands_too_low(line, records[-1].catches)
        if low and "bottom" not in printed_hints:
            printed_hints.add("bottom")
            _print_hint("your hands are close to the lower edge of the picture, so a dropped "
                        "ball can fall out of it unseen: step back")
        return low

    stream_ended = False
    stop_reason = "source_end"
    last_frame_idx: int | None = None
    clock_mode = "file_pts" if is_file else "webcam_relative_monotonic"
    last_feed_t = 0.0
    phase = "feed"
    native_pts = None
    local_file = is_file and Path(source).is_file()
    if catch_events is not None or drop_timeline is not None:
        # POS_MSEC can be rebased to zero even when the file's native PTS
        # starts elsewhere. Keep the engine clock intact and bind recordings
        # separately to exact decoded-frame PTS. Probing is optional: cameras,
        # streams and systems without ffprobe must still run the live loop.
        if local_file:
            from juggletrack.data.review import _source_frame_pts

            try:
                native_pts = _source_frame_pts(Path(source))
            except (OSError, ValueError):
                pass

    if catch_events is not None:
        def record_catch(event: CatchEvent, arc: Arc, hand_line: float) -> None:
            source_pts = (native_pts[last_frame_idx]
                          if native_pts is not None and last_frame_idx is not None
                          and last_frame_idx < len(native_pts) else None)
            catch_events.append(dict(
                estimated_event_t=event.t, x=event.x, hand_line_y=hand_line, fit=arc.model_dump(),
                **({"evidence_source": "paired_landing"} if paired and paired.recovered is arc else
                   {"evidence_source": catch_source} if color is not None or learner is not None else {}),
                frame_idx=last_frame_idx, state_t=last_feed_t, phase=phase, clock_mode=clock_mode,
                source_pts_s=source_pts,
                source_session_t=(source_pts - native_pts[0] if source_pts is not None else None),
                source_pts_mode=('ffprobe_native_frame_pts' if source_pts is not None
                                 else 'unavailable_unverified'),
                backend_pts_s=(last_feed_t + first_msec / 1000.0)
                if is_file and pts_ok and last_frame_idx is not None else None,
            ))

        analyzer.on_catch_confirmed = record_catch
    if color is not None or learner is not None:
        def primary_catch(event: CatchEvent, arc: Arc, hand_line: float) -> None:
            accepted = (learner.primary_confirmation(event, arc) if learner is not None
                        else color.primary_confirmation(event, arc))
            if accepted and color_preview is not None:
                color_preview.confirm(event, arc, last_feed_t, last_frame_idx, "primary", phase=phase)
            if accepted and catch_events is not None:
                record_catch(event, arc, hand_line)

        analyzer.on_catch_confirmed = primary_catch
    def drop_position(state_t: float) -> tuple[str, float | None]:
        # Native PTS may have an epoch hidden by the capture backend. A source
        # frame is verified only while its rebased clock agrees with the engine.
        if not is_file or not pts_ok:
            return clock_mode, None
        # Nonlocal streams and injected captures retain their backend-clock
        # receipts. A real local file must instead pass native verification.
        if not local_file:
            return clock_mode, (state_t + first_msec / 1000.0
                                if last_frame_idx is not None else None)
        if (native_pts is not None and last_frame_idx is not None
                and last_frame_idx < len(native_pts)
                and abs(state_t - (native_pts[last_frame_idx] - native_pts[0])) <= 1e-5):
            return clock_mode, native_pts[last_frame_idx]
        return "file_native_pts_unverified", None

    # File-source PTS health rule -- same algorithm as VideoReader.frames()
    # (video/reader.py): trust CAP_PROP_POS_MSEC until a frame with idx>0
    # reports a non-monotonic or zero value (a common "unsupported"
    # sentinel on some backends), then permanently rebase off the last
    # known-good (t, idx) pair instead of jumping to the absolute idx/fps
    # clock (which can go backward relative to where PTS had already
    # drifted). Duplicated here rather than shared: VideoReader exposes a
    # generator over a whole read pass, while this loop interleaves
    # detection/HUD work per frame and also drives webcam sources through
    # an entirely different (wall-clock) branch -- the two call shapes
    # don't share a natural extraction point without a larger refactor.
    pts_ok = True
    first_msec = 0.0
    prev_msec = 0.0
    last_good_t = 0.0
    last_good_idx = 0
    # File sources never retry: a file read failure is end-of-stream or
    # corruption, not a transient hiccup.
    read_retries_left = _WEBCAM_READ_RETRIES
    screen = _keep_screen_on() if display and not is_file and sys.platform == "darwin" else None
    setting_up = check_framing
    try:
        while True:
            if setting_up:
                if not _camera_setup(cap, detector, stop, allow_resize=calibration_detector is None):
                    _reconnect_camera(cap, source, stop)
                    continue
                setting_up = False
            if stop is not None and stop.requested:
                if not frame_ts:
                    raise SetupCancelled("Stopped before the first picture")
                stop_reason = "keyboard_interrupt"
                break
            if max_frames is not None and idx >= max_frames:
                stop_reason = "max_frames"
                break
            # A read that fails and is tried again is part of the wait.
            if read_retries_left == _WEBCAM_READ_RETRIES:
                asked = perf_counter()
            ok, frame = _setup_read(cap) if check_framing and not frame_ts else cap.read()
            if check_framing and not frame_ts and stop is not None and stop.requested:
                raise SetupCancelled("Stopped before the first picture")
            if not ok:
                if not is_file and read_retries_left > 0:
                    read_retries_left -= 1
                    continue
                if check_framing and not frame_ts:
                    # Space ended setup, but no practice picture arrived.
                    # A new camera view needs a fresh preview and another Space.
                    _reconnect_camera(cap, source, stop)
                    read_retries_left = _WEBCAM_READ_RETRIES
                    setting_up = True
                    continue
                stream_ended = True
                break
            read_retries_left = _WEBCAM_READ_RETRIES
            worked, got = asked - got, perf_counter()
            now_wall = time.monotonic()
            if t_wall0 is None:
                # Anchor AFTER the first successful read, not before
                # cap.read() -- otherwise frame 0's timestamp (webcam
                # branch) and every fps figure already carries whatever
                # cap-open/detector-construction latency preceded the loop.
                t_wall0 = now_wall

            if is_file:
                if pts_ok:
                    msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                    if idx == 0:
                        if msec < 0:
                            pts_ok = False
                            t = last_good_t + (idx - last_good_idx) / fps_meta
                        else:
                            first_msec = msec
                            prev_msec = msec
                            t = 0.0
                            last_good_t, last_good_idx = t, idx
                    elif msec <= prev_msec or msec == 0.0:
                        pts_ok = False
                        t = last_good_t + (idx - last_good_idx) / fps_meta
                    else:
                        t = (msec - first_msec) / 1000.0
                        prev_msec = msec
                        last_good_t, last_good_idx = t, idx
                else:
                    t = last_good_t + (idx - last_good_idx) / fps_meta
            else:
                t = now_wall - t_wall0

            if recording is not None:
                # Nothing is drawn on the picture yet. A file can wait, a webcam cannot.
                recording.add(frame, idx, t, wait=is_file)
            dets = detector.detect(frame, idx, t)
            last_frame_idx = idx
            last_feed_t = t
            clock_mode = (
                ("file_pts" if pts_ok else "file_fps_fallback_rebased")
                if is_file else "webcam_relative_monotonic"
            )
            if learner is not None:
                # A separate detector supplies prefix appearance seeds only.
                # Primary events and post-prefix tracking keep their original stream.
                calibration_dets = (calibration_detector.detect(frame, idx, t)
                                    if calibration_detector is not None and t <= learner.before
                                    else dets)
                if calibration_detector is not None and t <= learner.before:
                    calibration_detector_calls += 1
                learner.observe(frame, idx, t, calibration_dets, primary_detections=dets)
                color = learner.recovery
            if color_preview is not None and color is not None:
                color.preview = color_preview
            if paired is not None:
                paired.observe(frame, t, idx)
            state = analyzer.feed(dets, t)
            if color is not None:
                catch_source = "registered_color_cohort"
                for event, arc, hand in color.feed(frame, idx, t, dets):
                    if catch_events is not None:
                        record_catch(event, arc, hand)
                catch_source = "primary"
                state = color.snapshot(state)
            if learner is not None:
                state = learner.snapshot(state)
            if drop_timeline is not None:
                drop_clock, drop_pts = drop_position(state.t)
                drop_timeline.observe(
                    analyzer.confirmed_drop_times, state, frame_idx=idx,
                    clock_mode=drop_clock, phase="feed",
                    candidate_snapshot=(analyzer.drop_candidate_snapshot
                                        if drop_timeline.provisional else None),
                    source_pts_s=drop_pts,
                )

            if state.runs_completed:
                # Read every record again: a closed streak can still gain a catch.
                records = analyzer.run_records
                if practice is not None:
                    practice.primary_runs = records
                run_history = [run.catches for run in records]

            # HUD fps is an EMA of INSTANTANEOUS per-frame fps (reflects a
            # recent slowdown/speedup quickly); the warmup-corrected mean
            # returned to the caller is computed separately, below.
            if frame_ts:
                dt = now_wall - frame_ts[-1]
                if dt > 0:
                    inst_fps = 1.0 / dt
                    fps_ema = inst_fps if fps_ema == 0.0 else 0.2 * inst_fps + 0.8 * fps_ema
            frame_ts.append(now_wall)

            # The raw rolling window can include catches already credited to
            # a closed run. Keep the original state for callbacks and replay.
            shown = state
            if state.run_active and run_history:
                shown = state.model_copy(update={"catches_current_run": analyzer.current_streak})
            hud = _hud_lines(shown, run_history, fps_ema)
            if state.run_active:
                hints.clear()
            if recording is not None:
                if recording.error is None:
                    hud[0] = f"REC  {hud[0]}"
                else:
                    hud.append("Not recording, still counting")
                    hints.add("not recording")
                    if "recording" not in printed_hints:
                        printed_hints.add("recording")
                        _print_hint(f"the video is not being saved: {recording.error}. The count goes on")
            if preview_catches:
                label = "Pending primary catches" if color is not None else "Pending catches"
                hud.insert(1, f"{label}: {len(analyzer.pending_catch_times)}")
            if run_history and not state.run_active:
                hud.append(f"Best primary run: {max(run_history)} catches")
            if display and practice is not None:
                hud[1:1] = practice.hints(state)
                if counts := practice.primary_run_catches:
                    recent = ", ".join(str(c) for c in counts[-5:])
                    hud.append(f"Practice runs: {recent}  best {max(counts)}")
            if color_preview is not None:
                hud.append(f"Tentative color catches: {color_preview.pending}")
            if motion is not None:
                cue = analyzer.motion_cue if state.run_active else None
                if label := motion.label(cue, t, dets, analyzer.cfg.analyze):
                    hud.append(f"Recent: {label}")
            if edge := leaving.feed(t, dets):
                if edge not in printed_hints:
                    printed_hints.add(edge)
                    _print_hint(f"throws leave the picture at the {edge}, which can cost "
                                "catches: step back")
                framing_hint = f"Throws leave at the {edge}: step back"
                framing_hint_t = t
            # Only in the break after those throws, when the juggler can act on it.
            last_start = records[-1].start_t if state.runs_completed else 0.0
            if framing_hint and not state.run_active and framing_hint_t >= last_start:
                hud.append(framing_hint)
                hints.add("step back")
            if state.run_active:
                hand_lines.append(state.hand_line_y)
            else:
                if hand_lines:
                    hands_low = judge_hands()
                if hands_low:
                    hud.append("Hands low, a drop can go unseen: step back")
                    hints.add("step back")
            # The speed of a file replay does not change its count.
            if not is_file and (few := pictures.feed(t, worked)):
                start, advice, hint = {
                    "computer": ("this computer is too busy and counts only", "close other programs",
                                 "close apps"),
                    "camera": ("the camera sends only", "add light", "add light"),
                    "unclear": ("the counter gets only", "close other programs first, then add light",
                                "close apps"),
                }[few.cause]
                if few.cause not in printed_hints:
                    printed_hints.add(few.cause)
                    _print_hint(f"{start} {few.per_second:.0f} pictures a second, which can cost "
                                f"catches and drops: {advice}")
                if not state.run_active:
                    hud.append(f"Only {few.per_second:.0f} pictures a second: {advice}")
                    hints.add(hint)
            large = latest_streak.feed(
                t, shown.catches_current_run, records,
                corrected=practice.primary_run_catches if practice is not None else None, hints=hints)
            # High throws share the top with the text: dim first, so their marks stay bright.
            dim_live_text(frame, large, hud)
            draw_hand_line(frame, state.hand_line_y)
            if dets:
                verified = assign_detections(dets, state.window_arcs)
                draw_detections(frame, [d for d, a in zip(dets, verified) if a != -1])
            draw_arc_tails(frame, state.window_arcs, t)
            draw_live_text(frame, large, hud)

            if on_state is not None:
                on_state(state, frame)
            if display:
                # A display backend can fail to open a window (headless
                # CI, no X/Wayland session, a permission-denied
                # framebuffer) well after `display=True` was requested
                # legitimately -- fall back to headless rather than
                # crashing the whole session; finalize()/--out still run
                # normally either way.
                try:
                    cv2.imshow("juggletrack live", frame)
                    key = _wait_key(1)
                    quit_pressed = key == ord("q")
                    if practice is not None:
                        practice.handle_key(key, state)
                except cv2.error as exc:
                    print(
                        f"warning: cv2.imshow failed ({exc}); continuing headless",
                        file=sys.stderr,
                    )
                    display = False
                    quit_pressed = False
                    if screen is not None:
                        screen.kill()
                if quit_pressed:
                    stop_reason = "quit_key"
                    break
            idx += 1
    except KeyboardInterrupt as exc:
        if check_framing and t_wall0 is None:
            raise SetupCancelled("Setup cancelled") from exc
        stop_reason = "keyboard_interrupt"
    except Exception as exc:
        if stop is None or not frame_ts:
            raise
        stop_reason = "error"
        stop.error = exc
    finally:
        # A slow camera invites another Ctrl-C, which must not cost the session.
        with suppress(KeyboardInterrupt):
            cap.release()
        if display:
            # OpenCV without window support raises here, which would replace
            # whatever error is already ending the session.
            with suppress(cv2.error, KeyboardInterrupt):
                cv2.destroyAllWindows()
        if screen is not None:
            with suppress(KeyboardInterrupt):
                screen.kill()
                screen.wait()
        if stop is not None:
            stop.forgive_one()
        # A file whose reads failed well short of its own reported frame
        # count likely hit a decode problem partway through, not a clean
        # end-of-stream. 90%: tolerates a handful of trailing frames a
        # container's metadata over-counts without flagging a real,
        # much-larger truncation.
        if (
            is_file and stream_ended
            and expected_frames > 0 and idx < 0.9 * expected_frames
        ):
            print(
                f"warning: only read {idx}/{expected_frames} frames from "
                f"{source!r}; stream may have ended early",
                file=sys.stderr,
            )

    if len(frame_ts) >= 3:
        # Warmup-corrected mean: drop the frame-0-to-1 interval too
        # (residual lazy-init latency can still bleed into it on some
        # backends), averaging from frame 1 onward instead.
        mean_fps = (len(frame_ts) - 2) / (frame_ts[-1] - frame_ts[1])
    elif len(frame_ts) >= 2:
        mean_fps = (len(frame_ts) - 1) / (frame_ts[-1] - frame_ts[0])
    else:
        mean_fps = 0.0
    phase = "finalize"
    final = analyzer.finalize()
    if hand_lines:
        judge_hands()
    if practice is not None:
        practice.primary_runs = analyzer.run_records if final.runs_completed else ()
        practice.slowest_rate = pictures.slowest
    if color is not None:
        catch_source = "registered_color_cohort"
        for event, arc, hand in color.finalize(last_feed_t):
            if catch_events is not None:
                record_catch(event, arc, hand)
        catch_source = "primary"
        final = color.snapshot(final)
        if color_support_evidence is not None:
            color_support_evidence.update(color.support.report())
    if learner is not None:
        learner.finalize(last_feed_t)
        final = learner.snapshot(final)
        if color_enrollment is not None:
            color_enrollment.update(learner.receipt)
            color_enrollment["primary_detector_calls"] = len(frame_ts)
            color_enrollment["separate_calibration_detector_calls"] = calibration_detector_calls
    if drop_timeline is not None:
        drop_clock, drop_pts = drop_position(final.t)
        drop_timeline.observe(
            analyzer.confirmed_drop_times, final, frame_idx=last_frame_idx,
            clock_mode=drop_clock, phase="finalize",
            candidate_snapshot=(analyzer.drop_candidate_snapshot
                                if drop_timeline.provisional else None),
            source_pts_s=drop_pts,
        )
        if is_file and stream_ended and expected_frames > 0 and idx < 0.9 * expected_frames:
            stop_reason = "short_read"
        drop_timeline.finish(final, stop_reason=stop_reason, frames_processed=len(frame_ts))
    if (review_score and display and practice is not None
            and frame_ts and stop_reason not in ("keyboard_interrupt", "error")):
        _review_score(practice, final, stop)
        if stop is not None:
            stop.forgive_one()
    return final, mean_fps
