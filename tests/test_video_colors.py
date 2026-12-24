"""Decoded colors must stay the ones the ball detector was trained on."""
import re
import subprocess
import sys

import cv2
import numpy as np
import pytest

from juggletrack.video.reader import VideoReader

# ITU-T H.273 code points: primaries, transfer, matrix.
HDR_PHONE = (9, 18, 9)
BT709 = (1, 1, 1)

# The FFmpeg color converter in this OpenCV package. OpenCV follows a video's color
# tags from converter 8.12 on.
_FOUND = re.search(r"swscale: +YES \((\d+)\.(\d+)", cv2.getBuildInformation())
CONVERTER = tuple(map(int, _FOUND.groups())) if _FOUND else ()

# Runs in its own process, because PyAV and OpenCV each load their own FFmpeg.
WRITE_CLIP = """
import sys
import av
import numpy as np

path, *tags = sys.argv[1], *map(int, sys.argv[2:])
with av.open(path, mode="w") as container:
    stream = container.add_stream("libx264", rate=30, options={"crf": "1"})
    stream.width = stream.height = 64
    stream.pix_fmt = "yuv420p10le"
    context = stream.codec_context
    context.color_primaries, context.color_trc, context.colorspace = tags
    frame = av.VideoFrame(64, 64, "yuv420p10le")
    for plane, value in zip(frame.planes, (400, 600, 700)):
        plane.update(np.full(plane.buffer_size // 2, value, dtype="<u2").tobytes())
    for i in range(5):
        frame.pts = i
        container.mux(stream.encode(frame))
    container.mux(stream.encode())
with av.open(path) as container:
    context = container.streams.video[0].codec_context
    assert [context.color_primaries, context.color_trc, context.colorspace] == tags
"""


@pytest.mark.xfail(
    sys.platform == "linux" and CONVERTER >= (8, 12),
    reason="this OpenCV build converts by the video's color tags (issue 183)",
    raises=AssertionError,
    strict=True,
)
@pytest.mark.parametrize("tags", [HDR_PHONE, BT709], ids=["hdr", "bt709"])
def test_color_tags_leave_the_decoded_colors_alone(tmp_path, tags):
    path = tmp_path / "flat.mp4"
    subprocess.run([sys.executable, "-c", WRITE_CLIP, str(path), *map(str, tags)], check=True)

    with VideoReader(path) as reader:
        _, _, frame = next(iter(reader.frames()))

    # Blue, green, red by the BT.601 formula, whatever the tags say.
    # BT.709 and BT.2020 give at least 12 more green.
    np.testing.assert_allclose(frame.reshape(-1, 3).mean(0), (142, 51, 173), atol=4)
