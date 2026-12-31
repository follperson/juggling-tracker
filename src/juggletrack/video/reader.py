"""cv2-backed video reading. The only module (with pipeline/) allowed to import cv2.

Phone videos carry rotation metadata; OpenCV >= 4.5 applies it automatically
(CAP_PROP_ORIENTATION_AUTO defaults on), so width/height are post-rotation.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel

Frame = tuple[int, float, np.ndarray]
READ_AHEAD = 4  # frames; one holds 6 MB at 1080p


class VideoInfo(BaseModel):
    path: str
    fps: float
    width: int
    height: int
    frame_count: int
    duration: float


@dataclass(frozen=True)
class DecodedSpan:
    """A completed pass's observed source clock, not a display duration."""

    frames: int
    first_t: float | None
    last_t: float | None

    @property
    def end_exclusive_t(self) -> float:
        # Include the final observed frame in half-open slices without inventing
        # its unknown display duration (especially on VFR recordings).
        return math.nextafter(self.last_t, math.inf) if self.last_t is not None else 0.

    def metadata(self) -> dict[str, float | int]:
        values: dict[str, float | int] = {
            "frames_decoded": self.frames,
            "decoded_end_exclusive_t": self.end_exclusive_t,
        }
        if self.first_t is not None and self.last_t is not None:
            values.update(decoded_first_t=self.first_t, decoded_last_t=self.last_t)
        return values


class VideoReader:
    def __init__(self, path: str | Path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"video not found: {path}")
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise ValueError(f"cv2 could not open video: {path}")
        fps = self._cap.get(cv2.CAP_PROP_FPS) or 0.0
        frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or frame_count <= 0:
            raise ValueError(f"video has no readable frames/fps: {path}")
        self.info = VideoInfo(
            path=str(path),
            fps=fps,
            width=int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            frame_count=frame_count,
            duration=frame_count / fps,
        )
        self._pass_started = False
        self._decoder: ThreadPoolExecutor | None = None
        self.decoded_span: DecodedSpan | None = None

    def frames(
        self, *, ahead: int = READ_AHEAD, wanted: Callable[[int, float], bool] | None = None,
    ) -> Iterator[Frame]:
        """Yield (frame_idx, timestamp_seconds, BGR frame) from the start.

        A worker thread decodes up to ``ahead`` frames before they are asked
        for, so the caller's work overlaps the decoding. An error in decoding
        is raised here, after the frames that came before it.
        ``decoded_span`` is set when the caller reaches the end, not when the
        worker does.

        With ``wanted``, yield only the frames whose index and time pass it. The others
        still count in ``decoded_span``, but are not turned upright or converted
        to BGR. The worker calls ``wanted``.

        A seek to frame 0 can land past the first GOP on MPEG-TS/M2TS input,
        so a second pass reopens the file instead of seeking. The reader
        remembers that a pass began, because not every backend reports its
        position.
        """
        self._stop_decoder()
        if self._pass_started:
            self._cap.release()
            self._cap = cv2.VideoCapture(self.info.path)
        self._pass_started = True
        self.decoded_span = None
        self._decoder = decoder = ThreadPoolExecutor(1, thread_name_prefix="decode")
        rows = self._decode(wanted)
        pending = deque(decoder.submit(next, rows, None) for _ in range(ahead))
        first_t = last_t = None
        count = 0
        while (frame := pending.popleft().result()) is not None:
            pending.append(decoder.submit(next, rows, None))
            last_t = frame[1]
            if first_t is None:
                first_t = last_t
            count += 1
            if frame[2] is not None:
                yield frame
        self.decoded_span = DecodedSpan(count, first_t, last_t)

    def _stop_decoder(self) -> None:
        """Wait for a read in progress: releasing the capture under it crashes."""
        if self._decoder is not None:
            self._decoder.shutdown(cancel_futures=True)
            self._decoder = None

    def _decode(
        self, wanted: Callable[[int, float], bool] | None,
    ) -> Iterator[tuple[int, float, np.ndarray | None]]:
        """Read the open capture to its end, putting a time on each frame.

        Phone (VFR) footage has a container fps that is only an *average*;
        idx/fps drifts from the actual decode time and degrades downstream
        parabola fits. Prefer cv2's per-frame presentation timestamp
        (CAP_PROP_POS_MSEC, read AFTER a successful ``grab()``) and fall back
        to idx/fps only when PTS looks unusable.

        Measured on a synthetic constant-fps clip (macOS, mp4v/avfoundation
        backend): POS_MSEC after reading frame idx==0 is 0.0, and after frame
        idx==1 is ~33.33ms (=1000/30) -- i.e. this backend reports
        *start-of-frame* PTS, not end-of-frame, so idx 0's timestamp is
        already 0.0 with no offset needed. Other backends are known to report
        POS_MSEC using an end-of-frame convention (first frame ~1000/fps
        instead of 0); to stay correct there too, we treat whatever PTS is
        observed at idx==0 as the epoch and subtract it from every
        subsequent PTS, so t always starts at 0.0 and stays aligned to the
        same convention the backend uses.

        Sanity/fallback rule: PTS is trusted (``self._pts_ok``) until a frame
        with idx > 0 reports ``msec <= previous_msec`` (non-monotonic) or
        ``msec == 0`` (a common "unsupported" sentinel on some backends).
        idx == 0 reporting msec == 0 is normal/expected and never breaks
        trust. Once broken, timestamps are REBASED off the last known-good
        (idx, t) pair -- ``t = last_good_t + (idx - last_good_idx) / fps`` --
        rather than jumping to the absolute ``idx / fps`` clock. PTS can
        already have drifted away from ``idx / fps`` (that's the whole point
        of preferring it -- VFR footage's real per-frame duration isn't the
        container's average fps), so jumping to the absolute clock at the
        seam can go backward in time relative to the last trusted
        timestamp. Continuing on the last-good-anchored offset clock for the
        rest of the iteration keeps every timestamp strictly increasing
        across the seam, at the cost of a small constant offset from
        ``idx / fps`` for the remainder of the clip -- still far better than
        a non-monotonic jump, which downstream parabola fits can't tolerate
        at all.
        """
        idx = 0
        pts_ok = True
        first_msec = 0.0
        prev_msec = 0.0
        last_good_t = 0.0
        last_good_idx = 0
        while True:
            if not self._cap.grab():
                break
            if pts_ok:
                msec = self._cap.get(cv2.CAP_PROP_POS_MSEC)
                if idx == 0:
                    if msec < 0:
                        pts_ok = False
                        t = last_good_t + (idx - last_good_idx) / self.info.fps
                    else:
                        first_msec = msec
                        prev_msec = msec
                        t = 0.0
                        last_good_t, last_good_idx = t, idx
                elif msec <= prev_msec or msec == 0.0:
                    pts_ok = False
                    t = last_good_t + (idx - last_good_idx) / self.info.fps
                else:
                    t = (msec - first_msec) / 1000.0
                    prev_msec = msec
                    last_good_t, last_good_idx = t, idx
            else:
                t = last_good_t + (idx - last_good_idx) / self.info.fps
            frame = None
            if wanted is None or wanted(idx, t):
                ok, frame = self._cap.retrieve()
                if not ok:
                    break
            yield idx, t, frame
            idx += 1

    def release(self) -> None:
        self._stop_decoder()
        self._cap.release()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *exc) -> None:
        self.release()
