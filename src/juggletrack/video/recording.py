"""Save the pictures of a live session while they are counted."""
from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from queue import Full, Queue

import numpy as np

# Width, height, index, time in ticks, time in seconds. The BGR picture follows.
HEADER = struct.Struct("!IIIqd")
_TICKS_PER_S = 90_000
# About a second of pictures. At 1920x1080 that is 190 MB.
_WAITING = 30
_FINISH_S = 8.0
# The session file still has to fit on the disk.
KEEP_FREE = 10**9
_NO_ANSWER = "the program that writes it does not answer"


class LiveRecording:
    """Writes raw.mp4 and frames.csv into a folder. A webcam's counter never waits for it.

    ``add`` copies a picture into a queue, a thread hands it to an encoder process. The
    encoder is in a process group of its own, so Ctrl-C does not reach it. When this
    process is killed, the encoder finishes the video by itself.

    ``before_first`` runs at the first picture, unless the disk is almost full. Before
    that picture the folder stays as it is.
    """

    def __init__(self, folder: Path, before_first: Callable[[], object] = lambda: None) -> None:
        self.video, self._clock = folder / "raw.mp4", folder / "frames.csv"
        self.error: str | None = None
        self.added = 0
        self._sent = 0
        self._before_first = before_first
        self._last_ticks = -1
        self._last_put = time.monotonic()
        self._closed = False
        self._queue: Queue[tuple[bytes, np.ndarray] | None] = Queue(_WAITING)
        self._messages = tempfile.TemporaryFile()
        self._encoder = subprocess.Popen(
            # -P: never import from the folder in which somebody starts `live`.
            [sys.executable, "-P", "-m", "juggletrack.video.encode_recording", str(folder)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._messages,
            start_new_session=True,
        )
        self._sender = threading.Thread(target=self._send, daemon=True)
        self._sender.start()

    @property
    def lost(self) -> int:
        """How many pictures the video lacks. Final after ``close``."""
        return self.added - self._sent

    @property
    def saved(self) -> bool:
        """Whether there is a video. A file that was there before does not count."""
        return self._sent > 0 and self.video.exists()

    def add(self, picture: np.ndarray, idx: int, t: float, *, wait: bool = False) -> None:
        """Take a copy of the picture. The video loses it when the encoder is a second
        behind, unless ``wait``. An encoder that takes nothing for 8 seconds is given up."""
        self.added += 1
        if self.added == 1:
            self._make_room()
        ticks = round(t * _TICKS_PER_S)
        if self.error is not None or ticks <= self._last_ticks:
            return
        height, width = picture.shape[:2]
        item = HEADER.pack(width, height, idx, ticks, t), picture.copy()
        try:
            self._queue.put(item, wait, _FINISH_S)
        except Full:
            if wait or time.monotonic() - self._last_put > _FINISH_S:
                self.error = _NO_ANSWER
        else:
            self._last_ticks, self._last_put = ticks, time.monotonic()

    def _make_room(self) -> None:
        folder = self.video.parent
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(folder).free < KEEP_FREE:
                raise OSError("the disk is almost full")
            self._before_first()
            for path in (self.video, self._clock):
                if os.path.lexists(path):
                    self.error = f"{path} is already there"
        except OSError as exc:
            self.error = exc.strerror or str(exc)

    def _send(self) -> None:
        while (item := self._queue.get()) is not None:
            if self.error is not None:
                continue
            try:
                for part in item:
                    self._encoder.stdin.write(part)
                self._encoder.stdin.flush()
            except OSError as exc:
                if self.error is None:
                    self.error = self._reason() if isinstance(exc, BrokenPipeError) else exc.strerror or str(exc)
            else:
                self._sent += 1
        try:
            self._encoder.stdin.close()
        except OSError:
            pass

    def _reason(self) -> str:
        """Why the encoder has ended."""
        code = self._encoder.wait()
        self._messages.seek(0)
        lines = self._messages.read().decode(errors="replace").strip().splitlines()
        return lines[-1] if lines else f"the program that writes it has ended ({code})"

    def close(self) -> None:
        """Finish the video with what is still in the queue."""
        if self._closed:
            return
        self._closed = True
        deadline = time.monotonic() + _FINISH_S
        try:
            self._queue.put(None, timeout=_FINISH_S)
            self._sender.join(max(0, deadline - time.monotonic()))
            code = self._encoder.wait(max(0, deadline - time.monotonic()))
        except (Full, subprocess.TimeoutExpired):
            self.error = self.error or _NO_ANSWER
            self._encoder.kill()
        else:
            if code and self.error is None:
                self.error = self._reason()

    def __enter__(self) -> LiveRecording:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
