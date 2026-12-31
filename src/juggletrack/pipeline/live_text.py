"""The text in the live window: one large number and a few short words that can be
read from about 3 m, and the small lines for whoever stands at the keyboard.
"""
from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import count

import cv2
import numpy as np

from juggletrack.pipeline.draw import WHITE, YELLOW, _px, _scale, draw_hud, text_area
from juggletrack.pipeline.realtime import RunRecord

# A closed streak can still gain a catch or a drop. In 14 recordings, 24 streaks closed
# before the end. Of the 17 that then stayed the same for this long, 2 changed later.
SETTLE_S = 1.5
# Only the first that applies is shown. A recording that failed stays failed, so it comes
# last and hides no other.
HINTS = ("step back", "close apps", "add light", "not recording")
# Heights as parts of the shorter side of the picture. At 3 m, a word in a window 25 cm wide
# is then about as high as the smallest text advised for reading (16 arc minutes).
_NUMBER, _WORDS = .26, .1
_LINE = 24


@dataclass(frozen=True)
class LargeText:
    """What the juggler reads. The number is yellow while it can change, then white."""

    number: int
    final: bool
    words: str = ""
    hint: str = ""


def latest_with_catch(records: Sequence[RunRecord], corrected: Sequence[int] | None = None) -> int | None:
    """The place of the latest streak that has a catch, by the counter or by the person."""
    return next((i for i in reversed(range(len(records)))
                 if records[i].catches or (corrected and corrected[i])), None)


class LatestStreak:
    """Follows the latest streak that has a catch, running or closed."""

    def __init__(self) -> None:
        self._last: tuple[int, int, int] | None = None
        self._unchanged_since = 0.0

    def feed(self, t: float, running: int, records: Sequence[RunRecord], *,
             corrected: Sequence[int] | None = None, hints: Collection[str] = ()) -> LargeText | None:
        """``running`` is the count of the open streak, 0 without one. ``corrected`` holds the
        count of each record after the user's own corrections."""
        last = latest_with_catch(records, corrected)
        if last is None:
            return LargeText(running, final=False) if running else None
        record = records[last]
        if (now := (last, record.catches, record.drops)) != self._last:
            self._last, self._unchanged_since = now, t
        catches = corrected[last] if corrected else record.catches
        if running:
            return LargeText(running, final=False, words=f"last {catches}")
        if t - self._unchanged_since < SETTLE_S:
            return LargeText(catches, final=False, words="counting")
        ending = {0: "no drop seen", 1: "drop"}.get(record.drops, f"{record.drops} drops")
        return LargeText(catches, final=True, words=ending,
                         hint=next((hint for hint in HINTS if hint in hints), ""))


@lru_cache(maxsize=32)
def _font(height: int) -> tuple[float, int]:
    """Scale and thickness for digits of this height. It depends on the version of OpenCV."""
    scale, thickness = height / 21, _px(.12, height)
    image = np.zeros((3 * height, 3 * height), np.uint8)
    cv2.putText(image, "0", (height, 2 * height), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thickness)
    return scale * height / np.count_nonzero(image.any(axis=1)), thickness


@lru_cache(maxsize=64)
def _drawn(text: str, height: int, color: tuple[int, int, int]) -> np.ndarray:
    """The text on black. It is kept, because a large digit takes about .3 ms to draw."""
    scale, thickness = _font(height)
    (width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    image = np.zeros((round(1.5 * height), width + _px(.05, height), 3), np.uint8)
    cv2.putText(image, text, (0, round(1.05 * height)), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)
    return image


@lru_cache(maxsize=4)
def _panel(large: LargeText, short_side: int) -> np.ndarray:
    number, words = round(_NUMBER * short_side), round(_WORDS * short_side)
    gap = _px(10, max(1., short_side / 480))
    digits = [_drawn(digit, number, WHITE if large.final else YELLOW) for digit in str(large.number)]
    rows = [(gap, np.hstack(digits))]
    top = number + 2 * gap
    for text, color in ((large.words, WHITE), (large.hint, YELLOW)):
        if text:
            rows.append((top, _drawn(text, words, color)))
            top += round(1.4 * words)
    panel = np.zeros((top + gap, gap + max(row.shape[1] for _, row in rows), 3), np.uint8)
    for start, row in rows:
        area = panel[start:start + row.shape[0], gap:gap + row.shape[1]]
        np.maximum(area, row[:area.shape[0]], out=area)
    return panel


def places(widths: Sequence[float], height: float, right: float, below: float) -> list[tuple[float, float]]:
    """Left end and baseline of each small line, for a picture 480 on its shorter side.

    The lines stand below the panel, which ends at ``right`` and ``below``. When there is no
    room for all of them, the shortest stand beside it, where a long one could be cut off.
    """
    room = max(0, int((height - below - 6) // _LINE)) if right else len(widths)
    beside = set(sorted(range(len(widths)), key=widths.__getitem__)[:max(0, len(widths) - room)])
    left, top = count(1), count(1)
    return [(right + 10, _LINE * next(top)) if i in beside else (10, below + _LINE * next(left))
            for i in range(len(widths))]


def _layout(frame: np.ndarray, large: LargeText | None, lines: Sequence[str],
            ) -> tuple[np.ndarray, list[tuple[str, float, float]]]:
    """The panel with the large text, and each small line with its left end and baseline."""
    height, width = frame.shape[:2]
    s = _scale(frame)
    panel = (np.zeros((0, 0, 3), np.uint8) if large is None else
             _panel(large, min(height, width))[:height, :width])
    below, right = panel.shape[:2]
    widths = [cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, .6, 2)[0][0] for line in lines]
    return panel, [(line, x, y) for line, (x, y) in
                   zip(lines, places(widths, height / s, right / s, below / s))]


def dim_live_text(frame: np.ndarray, large: LargeText | None, lines: Sequence[str]) -> None:
    """Dim the picture behind the text. Marks of the balls drawn after this stay bright."""
    panel, small = _layout(frame, large, lines)
    areas = [text_area(frame, line, y=y, x=x) for line, x, y in small]
    for area in (frame[:panel.shape[0], :panel.shape[1]], *areas):
        area //= 3


def draw_live_text(frame: np.ndarray, large: LargeText | None, lines: Sequence[str]) -> None:
    panel, small = _layout(frame, large, lines)
    area = frame[:panel.shape[0], :panel.shape[1]]
    np.maximum(area, panel, out=area)
    for line, x, y in small:
        draw_hud(frame, line, y=y, x=x)
