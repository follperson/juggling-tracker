import json
import shutil
import subprocess

import pytest

from juggletrack.data import sample_video as sampler
from juggletrack.data.review import _source_frame_pts
from juggletrack.pipeline.source_binding import sha256_file

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                                reason="frame-pair test requires ffmpeg and ffprobe")


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "vfr.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc2=s=64x48:r=30:d=0.5", "-vf",
                    "settb=1/90000,setpts=180000+N*3000+floor(N/3)*1100",
                    "-fps_mode", "passthrough", "-enc_time_base", "1/90000",
                    "-c:v", "libx264", "-qp", "0", str(path)], check=True)
    return path


@pytest.mark.parametrize("phase", [0, 1])
def test_pairs_preserve_source_epoch_vfr_intervals_and_selected_pixels(source, tmp_path, phase):
    out = tmp_path / "pair"
    receipt = sampler.sample_video(source, out, stride=2, phase=phase)
    original = _source_frame_pts(source)
    assert original[0] > 0
    assert receipt == json.loads((out / "frames.json").read_text())
    assert receipt["sample_sha256"] == sha256_file(out / "video.mp4")
    assert receipt["source_sha256"] == sha256_file(source)
    assert receipt["source_session_offset_s"] == pytest.approx(original[phase] - original[0])
    assert [r["source_frame_idx"] for r in receipt["frames"]] == list(range(phase, len(original), 2))
    assert [r["source_pts_s"] for r in receipt["frames"]] == original[phase::2]
    assert [r["t"] for r in receipt["frames"]] == pytest.approx([t-original[phase] for t in original[phase::2]])
    with pytest.raises(FileExistsError):
        sampler.sample_video(source, out, stride=2, phase=phase)


def test_reject_clock_drift_and_clean_only_new_directory(source, tmp_path, monkeypatch):
    out = tmp_path / "pair"
    def clock(path):
        pts = _source_frame_pts(path)
        if path != source:
            pts[-1] += .001
        return pts
    monkeypatch.setattr(sampler, "_source_frame_pts", clock)
    with pytest.raises(ValueError, match="timestamps"):
        sampler.sample_video(source, out, stride=2)
    assert not out.exists()
    assert source.is_file()
