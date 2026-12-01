import json
import shutil
import subprocess
from dataclasses import FrozenInstanceError

import pytest

from juggletrack.data.parent_source import verify_parent_source
from juggletrack.data.sample_video import sample_video
from juggletrack.pipeline.source_binding import sha256_file

pytestmark = pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'),
                                reason='parent source verification requires ffmpeg and ffprobe')


@pytest.fixture
def pair(tmp_path):
    source = tmp_path / 'source.mp4'
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-f', 'lavfi', '-i',
                    'testsrc2=s=64x48:r=30:d=0.5', '-vf',
                    'settb=1/90000,setpts=180000+N*3000+floor(N/3)*1100',
                    '-fps_mode', 'passthrough', '-enc_time_base', '1/90000',
                    '-c:v', 'libx264', '-qp', '0', str(source)], check=True)
    return source, tmp_path / 'sample'


@pytest.mark.parametrize('phase', [0, 1])
def test_parent_map_preserves_native_epoch_phase_and_skipped_frames(pair, phase):
    source, out = pair
    receipt = sample_video(source, out, stride=2, phase=phase)
    mapping = verify_parent_source(out / 'video.mp4', out / 'frames.json', source)
    assert (mapping.width, mapping.height) == (64, 48)
    assert mapping.source_first_pts_s > 0
    assert mapping.source_session_offset_s == receipt['source_session_offset_s']
    assert len(mapping.frames) == 15
    for frame, row in zip(mapping.sampled_frames, receipt['frames'], strict=True):
        assert frame.source_frame_idx == row['source_frame_idx']
        assert frame.source_pts_s == row['source_pts_s']
        assert frame.sample_frame_idx == row['frame_idx']
        assert frame.sample_t == row['t']
        assert frame.source_t == pytest.approx(frame.sample_t + mapping.source_session_offset_s)
    assert [f.source_frame_idx for f in mapping.frames if f.sample_frame_idx is None] == list(
        range(1-phase, 15, 2))
    assert mapping.frames[0].source_t == 0
    with pytest.raises(FrozenInstanceError):
        mapping.width = 1


@pytest.mark.parametrize(('field', 'value', 'error'), [
    ('source_sha256', '0' * 64, 'SHA256'),
    ('sample_sha256', '0' * 64, 'SHA256'),
    ('source_first_pts_s', 0, 'epoch/offset'),
    ('source_session_offset_s', 99, 'epoch/offset'),
    ('stride', True, 'stride/phase'),
    ('schema_version', True, 'schema'),
    ('frames', [], 'frame count'),
])
def test_rejects_stale_or_corrupt_receipt(pair, field, value, error):
    source, out = pair
    receipt = sample_video(source, out, stride=2)
    receipt[field] = value
    path = out / 'frames.json'
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match=error):
        verify_parent_source(out / 'video.mp4', path, source)


@pytest.mark.parametrize(('field', 'value', 'error'), [
    ('source_frame_idx', 1, 'indices'), ('frame_idx', True, 'indices'),
    ('source_pts_s', 0, 'timestamps'), ('t', .01, 'timestamps'),
    ('t', float('nan'), 'timestamps'),
])
def test_rejects_wrong_frame_indices_and_clocks(pair, field, value, error):
    source, out = pair
    receipt = sample_video(source, out, stride=2)
    receipt['frames'][0][field] = value
    path = out / 'frames.json'
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match=error):
        verify_parent_source(out / 'video.mp4', path, source)


@pytest.mark.parametrize(('filter_', 'error'), [('scale=32:24', 'geometry'),
                                                ('negate', 'pixels')])
def test_rejects_changed_pixels_or_geometry_even_with_updated_hash(pair, filter_, error):
    source, out = pair
    receipt = sample_video(source, out, stride=2)
    replacement = out / 'small.mp4'
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-i', str(out / 'video.mp4'),
                    '-vf', filter_, '-fps_mode', 'passthrough', '-enc_time_base', 'demux',
                    '-c:v', 'libx264',
                    '-qp', '0', str(replacement)], check=True)
    receipt['sample_sha256'] = sha256_file(replacement)
    path = out / 'frames.json'
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match=error):
        verify_parent_source(replacement, path, source)
