import pytest

from juggletrack.data.native_frames import export_native_frames
from juggletrack.pipeline.source_binding import sha256_file
from tests.helpers import write_test_video


@pytest.mark.parametrize(('indices', 'pts'), [({-1}, [0., .1]), ({True}, [0., .1]),
                                               ({1.5}, [0., .1]), ({2}, [0., .1]),
                                               ({1}, [0., float('nan')]),
                                               ({1}, [0., 0.]), ({1}, [])])
def test_bad_native_plan_rejected_before_output_creation(tmp_path, indices, pts):
    video = tmp_path/'source.mp4'
    write_test_video(video, n_frames=2, fps=10, size=(80, 60))
    out = tmp_path/'bad'
    with pytest.raises(ValueError, match='native indices and increasing PTS'):
        export_native_frames(video, out, indices, source_pts=pts,
                             expected_sha256=sha256_file(video))
    assert not out.exists()


def test_truncated_decode_and_wrong_source_cleanup(tmp_path):
    video = tmp_path/'source.mp4'
    write_test_video(video, n_frames=2, fps=10, size=(80, 60))
    digest = sha256_file(video)
    out = tmp_path/'truncated'
    with pytest.raises(ValueError, match='ended before'):
        export_native_frames(video, out, {0, 4}, source_pts=[i/10 for i in range(5)],
                             expected_sha256=digest)
    assert not out.exists()
    with pytest.raises(ValueError, match='changed before'):
        export_native_frames(video, out, {0}, source_pts=[0., .1], expected_sha256='0'*64)
    assert not out.exists()
    assert sha256_file(video) == digest
