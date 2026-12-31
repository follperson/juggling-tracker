import threading
import time

import cv2
import numpy as np
import pytest

from juggletrack.video.reader import DecodedSpan, VideoReader
from tests.helpers import write_test_video


@pytest.fixture()
def video_path(tmp_path):
    path = tmp_path / "orbit.mp4"
    write_test_video(path, n_frames=60, fps=30.0, size=(320, 240))
    return path


def test_info_fields(video_path):
    with VideoReader(video_path) as reader:
        info = reader.info
        assert info.fps == pytest.approx(30.0, rel=0.01)
        assert (info.width, info.height) == (320, 240)
        assert info.frame_count == 60
        assert info.duration == pytest.approx(2.0, rel=0.02)


def test_frames_iteration(video_path):
    with VideoReader(video_path) as reader:
        frames = list(reader.frames())
    assert len(frames) == 60
    idx0, t0, frame0 = frames[0]
    assert idx0 == 0 and t0 == 0.0
    assert frame0.shape == (240, 320, 3) and frame0.dtype == np.uint8
    idx9, t9, _ = frames[9]
    assert idx9 == 9 and t9 == pytest.approx(9 / 30.0)


def test_frame_timestamps_track_decode_pts_within_2ms(video_path):
    """VFR fix: timestamps should come from cv2's per-frame PTS (POS_MSEC),
    not idx/fps. On a constant-fps synthetic clip the two agree almost
    exactly, so this also pins backward compatibility."""
    with VideoReader(video_path) as reader:
        frames = list(reader.frames())
    for idx, t, _ in frames:
        assert t == pytest.approx(idx / 30.0, abs=0.002)


def test_frame_timestamps_strictly_increasing(video_path):
    with VideoReader(video_path) as reader:
        frames = list(reader.frames())
    times = [t for _, t, _ in frames]
    assert all(b > a for a, b in zip(times, times[1:]))


def test_frame_timestamps_prefer_decode_pts_over_container_fps(
    video_path, monkeypatch
):
    """The container reports 30fps, but decode PTS drifting to a real 24fps
    (simulating a VFR phone capture where the header fps is only an average)
    must win over idx/container_fps."""
    import cv2

    class _DriftingPtsCap:
        def __init__(self, real):
            self._real = real
            self._idx = 0

        def grab(self):
            ok = self._real.grab()
            if ok:
                self._idx += 1
            return ok

        def get(self, prop_id):
            if prop_id == cv2.CAP_PROP_POS_MSEC:
                return (self._idx - 1) * (1000.0 / 24.0)
            return self._real.get(prop_id)

        def __getattr__(self, name):
            return getattr(self._real, name)

    with VideoReader(video_path) as reader:
        monkeypatch.setattr(reader, "_cap", _DriftingPtsCap(reader._cap))
        asked = []
        frames = list(reader.frames(wanted=lambda idx, t: asked.append((idx, t)) is None))

    assert asked == [f[:2] for f in frames]
    for idx, t, _ in frames:
        assert t == pytest.approx(idx / 24.0, abs=1e-9)
        assert t != pytest.approx(idx / 30.0, abs=1e-9) or idx == 0


def test_frame_timestamps_fall_back_to_idx_over_fps_when_pts_unavailable(
    video_path, monkeypatch
):
    """Some backends report all-zero POS_MSEC; the reader must detect that
    and fall back to idx/fps for every frame rather than mixing time bases."""
    import cv2

    class _ZeroMsecCap:
        """Proxy that zeroes POS_MSEC and forwards everything else to the
        real cv2.VideoCapture (whose attributes are read-only, so it can't
        be monkeypatched directly)."""

        def __init__(self, real):
            self._real = real

        def get(self, prop_id):
            if prop_id == cv2.CAP_PROP_POS_MSEC:
                return 0.0
            return self._real.get(prop_id)

        def __getattr__(self, name):
            return getattr(self._real, name)

    with VideoReader(video_path) as reader:
        monkeypatch.setattr(reader, "_cap", _ZeroMsecCap(reader._cap))
        frames = list(reader.frames())

    for idx, t, _ in frames:
        assert t == idx / 30.0


def test_frame_timestamps_rebase_at_pts_seam_stay_monotonic(video_path, monkeypatch):
    """When PTS goes from healthy to unhealthy mid-stream, the fallback must
    rebase off the last known-good (idx, t) pair -- t = last_good_t +
    (idx - last_good_idx) / fps -- not jump to the absolute idx / fps clock.

    A PTS clock running at a real rate different from the container's
    average fps (simulating VFR drift, same mechanism as
    test_frame_timestamps_prefer_decode_pts_over_container_fps: 24fps real
    PTS against a 30fps container) has already diverged from idx/fps by the
    time it breaks. Frame 9's real PTS-derived t is 9/24 = 0.375, while
    idx/fps at that same idx is 9/30 = 0.3 -- so jumping to the absolute
    idx/fps clock at the seam (frame 10: 10/30 = 0.3333) goes BACKWARD
    relative to the last trusted timestamp (0.375), breaking monotonicity
    exactly at the seam.
    """
    import cv2

    class _HealthyThenZeroPtsCap:
        """Reports real-seeming (24fps-rate) PTS for the first 10 frames,
        then the common all-zero "unsupported" sentinel from frame 10 on."""

        def __init__(self, real):
            self._real = real
            self._idx = 0

        def grab(self):
            ok = self._real.grab()
            if ok:
                self._idx += 1
            return ok

        def get(self, prop_id):
            if prop_id == cv2.CAP_PROP_POS_MSEC:
                if self._idx - 1 < 10:
                    return (self._idx - 1) * (1000.0 / 24.0)
                return 0.0
            return self._real.get(prop_id)

        def __getattr__(self, name):
            return getattr(self._real, name)

    with VideoReader(video_path) as reader:
        monkeypatch.setattr(reader, "_cap", _HealthyThenZeroPtsCap(reader._cap))
        frames = list(reader.frames())

    times = [t for _, t, _ in frames]
    assert all(b > a for a, b in zip(times, times[1:])), (
        "timestamps must stay strictly monotonic across the PTS seam"
    )
    # The seam itself must continue from the last known-good PTS (0.375 at
    # idx=9), not jump back to the absolute idx/fps clock (10/30=0.3333,
    # which would be a backward jump).
    assert times[10] == pytest.approx(times[9] + 1 / 30.0)
    # Every post-seam step is a uniform 1/fps delta off that rebased clock.
    post_seam = times[10:]
    deltas = [b - a for a, b in zip(post_seam, post_seam[1:])]
    assert all(d == pytest.approx(1 / 30.0) for d in deltas)


@pytest.mark.parametrize("suffix", [".ts", ".m2ts"])
def test_transport_stream_reads_from_first_frame(tmp_path, suffix):
    """A seek to frame 0 on a just-opened MPEG transport stream lands past the
    first frames, so frames() must start from the capture as opened."""
    import cv2

    path = tmp_path / f"clip{suffix}"
    n_frames = 90
    writer = cv2.VideoWriter(
        str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp2v"), 30.0, (160, 120)
    )
    assert writer.isOpened()
    for i in range(n_frames):
        writer.write(np.full((120, 160, 3), i * 2, np.uint8))
    writer.release()

    cap = cv2.VideoCapture(str(path))
    _, first_decoded = cap.read()
    cap.release()

    with VideoReader(path) as reader:
        first_pass = list(reader.frames())
        second_pass = list(reader.frames())

    for frames in (first_pass, second_pass):
        assert len(frames) == n_frames
        idx0, t0, frame0 = frames[0]
        assert (idx0, t0) == (0, 0.0)
        assert np.array_equal(frame0, first_decoded)


@pytest.mark.parametrize("first_pass_frames", [5, None], ids=["partial", "full"])
def test_second_pass_starts_over_when_the_backend_reports_no_position(
    video_path, monkeypatch, first_pass_frames,
):
    """Not every OpenCV backend implements CAP_PROP_POS_FRAMES. One that
    does not reports 0 after any number of reads, so the reader has to know
    on its own that a pass has begun."""
    import cv2

    class _NoPositionCap:
        def __init__(self, real):
            self._real = real

        def get(self, prop_id):
            if prop_id == cv2.CAP_PROP_POS_FRAMES:
                return 0.0
            return self._real.get(prop_id)

        def __getattr__(self, name):
            return getattr(self._real, name)

    with VideoReader(video_path) as reader:
        monkeypatch.setattr(reader, "_cap", _NoPositionCap(reader._cap))
        first = []
        for item in reader.frames():
            first.append(item)
            if len(first) == first_pass_frames:
                break
        second = list(reader.frames())

    assert len(second) == reader.info.frame_count
    assert (second[0][0], second[0][1]) == (0, 0.0)
    assert np.array_equal(second[0][2], first[0][2])


class _WatchedCap:
    """Counts reads, can fail or block at one of them, and notes a release during a read."""

    def __init__(self, real, *, fail_at=None, block_at=None):
        self._real, self._fail_at, self._block_at = real, fail_at, block_at
        self.reads, self.reading, self.released_while_reading = 0, False, False
        self.blocked, self.unblock = threading.Event(), threading.Event()

    def grab(self):
        self.reading = True
        self.reads += 1
        if self.reads == self._block_at:
            self.blocked.set()
            assert self.unblock.wait(10)
        if self.reads == self._fail_at:
            raise RuntimeError("bad packet")
        ok = self._real.grab()
        self.reading = False
        return ok

    def release(self):
        self.released_while_reading |= self.reading
        self._real.release()

    def __getattr__(self, name):
        return getattr(self._real, name)


def _decode_threads():
    return [t for t in threading.enumerate() if t.name.startswith("decode")]


def _reads_when_settled(cap, expected):
    """The number of reads, after time for the expected ones and for any extra."""
    deadline = time.monotonic() + 10
    while cap.reads < expected and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.1)
    return cap.reads


def test_reads_ahead_of_the_caller_but_no_further_than_asked(video_path, monkeypatch):
    with VideoReader(video_path) as reader:
        cap = _WatchedCap(reader._cap)
        monkeypatch.setattr(reader, "_cap", cap)
        frames = reader.frames(ahead=5)
        next(frames)
        assert _reads_when_settled(cap, 1 + 5) == 1 + 5
        next(frames)
        assert _reads_when_settled(cap, 2 + 5) == 2 + 5


def test_span_is_not_complete_until_the_caller_reaches_the_end(video_path):
    with VideoReader(video_path) as reader:
        n = reader.info.frame_count
        frames = reader.frames(ahead=n + 5)
        for _ in range(n):
            next(frames)
        assert reader.decoded_span is None
        assert next(frames, None) is None
        assert reader.decoded_span.frames == n


def test_decoding_error_follows_the_frames_before_it(video_path, monkeypatch):
    seen = []
    with VideoReader(video_path) as reader:
        monkeypatch.setattr(reader, "_cap", _WatchedCap(reader._cap, fail_at=8))
        with pytest.raises(RuntimeError, match="bad packet"):
            for idx, _, _ in reader.frames(ahead=20):
                seen.append(idx)
    assert seen == list(range(7))


def test_frame_that_cannot_be_retrieved_ends_the_pass(video_path, monkeypatch):
    with VideoReader(video_path) as reader:
        cap = _WatchedCap(reader._cap)
        cap.retrieve = lambda: (False, None) if cap.reads == 8 else cap._real.retrieve()
        monkeypatch.setattr(reader, "_cap", cap)
        assert [idx for idx, _, _ in reader.frames()] == list(range(7))
        assert reader.decoded_span.frames == 7


def test_interrupted_caller_leaves_no_thread_reading_a_released_video(video_path, monkeypatch):
    with pytest.raises(KeyboardInterrupt):
        with VideoReader(video_path) as reader:
            cap = _WatchedCap(reader._cap, block_at=4)
            monkeypatch.setattr(reader, "_cap", cap)
            for _ in reader.frames():
                assert cap.blocked.wait(10)
                threading.Timer(0.2, cap.unblock.set).start()
                raise KeyboardInterrupt
    assert not cap.released_while_reading
    assert not _decode_threads()


def test_unwanted_frames_are_counted_but_not_converted(video_path, monkeypatch):
    with VideoReader(video_path) as reader:
        whole = list(reader.frames())
        retrieved = []
        cap = reader._cap

        class CountingCap:
            def retrieve(self):
                retrieved.append(True)
                return cap.retrieve()

            def __getattr__(self, name):
                return getattr(cap, name)

        cap = cv2.VideoCapture(str(video_path))
        monkeypatch.setattr(cv2, "VideoCapture", lambda path: CountingCap())
        some = list(reader.frames(wanted=lambda idx, t: idx % 2 and 0.5 <= t < 1.0))
        assert reader.decoded_span == DecodedSpan(len(whole), 0.0, whole[-1][1])
    expected = [f for f in whole if f[0] % 2 and 0.5 <= f[1] < 1.0]
    assert [f[:2] for f in some] == [f[:2] for f in expected]
    assert all(np.array_equal(a[2], b[2]) for a, b in zip(some, expected, strict=True))
    assert len(retrieved) == len(expected) == 8


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        VideoReader("/nonexistent/nope.mp4")


def test_unreadable_file_raises(tmp_path):
    bogus = tmp_path / "not_a_video.mp4"
    bogus.write_bytes(b"this is not an mp4")
    with pytest.raises(ValueError):
        VideoReader(bogus)
