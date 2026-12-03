import importlib

import numpy as np
import pytest

from juggletrack.data.review import _source_frame_pts
from juggletrack.data.verify_pixel_frames import verify_pixel_frames
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.video.reader import VideoReader
from tests.helpers import write_test_video

module = importlib.import_module("juggletrack.data.verify_pixel_frames")


@pytest.fixture
def film(tmp_path):
    video = tmp_path / "source.mp4"
    write_test_video(video, n_frames=5, fps=10, size=(80, 60))
    with VideoReader(video) as reader:
        pixels = [image for _, _, image in reader.frames()]
    return video, sha256_file(video), _source_frame_pts(video), pixels


def test_sparse_out_of_order_and_duplicate_native_queries(film):
    video, digest, pts, pixels = film
    verify_pixel_frames(
        video,
        source_sha256=digest,
        frames=[(4, pts[4], pixels[4]), (1, pts[1], pixels[1]), (1, pts[1], pixels[1].copy())],
    )


def test_hash_consistent_wrong_gallery_frame_is_rejected(film):
    video, digest, pts, pixels = film
    # A seek-exported PNG can have a valid PNG/review hash but show the wrong
    # decoded frame. Matching its declared source hash/index/PTS is insufficient.
    assert not np.array_equal(pixels[1], pixels[2])
    with pytest.raises(ValueError, match="pixels/geometry differ at frame 1"):
        verify_pixel_frames(video, source_sha256=digest, frames=[(1, pts[1], pixels[2])])


def test_digest_and_native_pts_are_checked(film):
    video, digest, pts, pixels = film
    with pytest.raises(ValueError, match="SHA256"):
        verify_pixel_frames(video, source_sha256="0" * 64, frames=[(1, pts[1], pixels[1])])
    with pytest.raises(ValueError, match="native source PTS differs"):
        verify_pixel_frames(video, source_sha256=digest, frames=[(1, pts[1] + 0.001, pixels[1])])
    verify_pixel_frames(video, source_sha256=digest, frames=[(1, pts[1] + 0.5e-6, pixels[1])])


@pytest.mark.parametrize("index", [-1, True, 1.5, 5])
def test_invalid_or_out_of_range_index(film, index):
    video, digest, pts, pixels = film
    with pytest.raises(ValueError, match="indices|out of range"):
        verify_pixel_frames(video, source_sha256=digest, frames=[(index, pts[1], pixels[1])])


def test_short_decode_and_nonsequential_indices_fail(film, monkeypatch):
    video, digest, pts, pixels = film
    original = VideoReader.frames
    monkeypatch.setattr(VideoReader, "frames", lambda self: iter([(0, 0.0, pixels[0])]))
    with pytest.raises(ValueError, match="ended before native frame 4"):
        verify_pixel_frames(video, source_sha256=digest, frames=[(4, pts[4], pixels[4])])
    monkeypatch.setattr(VideoReader, "frames", lambda self: iter([(1, 0.0, pixels[1])]))
    with pytest.raises(ValueError, match="decoded indices"):
        verify_pixel_frames(video, source_sha256=digest, frames=[(1, pts[1], pixels[1])])
    monkeypatch.setattr(VideoReader, "frames", original)


def test_source_mutation_during_decode_fails(film, monkeypatch):
    video, digest, pts, pixels = film
    original = VideoReader.frames

    def changed(reader):
        for row in original(reader):
            if row[0] == 1:
                with video.open("ab") as stream:
                    stream.write(b"changed")
            yield row

    monkeypatch.setattr(VideoReader, "frames", changed)
    with pytest.raises(ValueError, match="source changed"):
        verify_pixel_frames(video, source_sha256=digest, frames=[(1, pts[1], pixels[1])])


@pytest.mark.parametrize("change", [lambda x: x[::2], lambda x: x.astype(np.float32)])
def test_wrong_geometry_or_pixel_dtype_fails(film, change):
    video, digest, pts, pixels = film
    with pytest.raises(ValueError, match="geometry|uint8 BGR"):
        verify_pixel_frames(video, source_sha256=digest, frames=[(1, pts[1], change(pixels[1]))])
