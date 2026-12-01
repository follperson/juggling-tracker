"""Source-bound repeatable palette grouping and CLI package creation."""
import hashlib
import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data import color_palette as palette
from juggletrack.detect.registered import BallProfile


@pytest.fixture
def video(tmp_path, monkeypatch):
    path = tmp_path / 'palette.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10., (240, 200))
    for hue in [175, 177, 179, 8, 10, 12]:
        image = np.zeros((200, 240, 3), dtype=np.uint8)
        color = cv2.cvtColor(np.uint8([[[hue, 200, 180]]]), cv2.COLOR_HSV2BGR)[0, 0]
        cv2.circle(image, (100, 100), 18, tuple(int(c) for c in color), -1)
        writer.write(image)
    writer.release()
    monkeypatch.setattr(palette, '_source_frame_pts', lambda _: [5. + i / 10 for i in range(6)])
    return path


def circles():
    return [[i, 100, 100, 18] for i in range(6)]


def test_cli_recreates_profiles_from_original_pixels_with_receipt(video, tmp_path):
    selections = tmp_path / 'circles.json'
    selections.write_text(json.dumps(circles()))
    out = tmp_path / 'package'
    result = CliRunner().invoke(app, ['balls', 'enroll-palette', str(video), '--selections',
        str(selections), '--before', '.6', '--note', 'Six source circles', '--out', str(out)])
    assert result.exit_code == 0, result.output
    receipt = json.loads((out / 'enrollment.json').read_text())
    assert len(receipt['groups']) == 2
    assert receipt['source_sha256'] == hashlib.sha256(video.read_bytes()).hexdigest()
    assert receipt['selections_file_sha256'] == hashlib.sha256(selections.read_bytes()).hexdigest()
    assert receipt['source_pts_offset_s'] == 5.
    assert receipt['declared_before_s'] == .6
    assert receipt['recorded_last_frame_session_t'] == .5
    assert [r['frame_idx'] for r in receipt['selections']] == list(range(6))
    with palette.VideoReader(video) as reader:
        images = {i: im for i, _, im in reader.frames()}
    for row in receipt['selections']:
        assert row['frame_bgr_sha256'] == hashlib.sha256(images[row['frame_idx']].tobytes()).hexdigest()
    for group in receipt['groups']:
        saved = BallProfile.model_validate_json((out / group['profile_file']).read_text())
        assert group['profile'] == saved.model_dump()
        assert len(set(group['source_frames'])) >= 3


@pytest.mark.parametrize('bad', [
    [[0, 100, 100, 18]] * 3,
    [[2, 100, 100, 18], [1, 100, 100, 18], [3, 100, 100, 18]],
    [[0, 100, 100, 18], [1, 100, 100, 18], [8, 100, 100, 18]],
    [[0, 100, 100, 18], [1, 100, 100, 18], [2, 2, 2, 18]],
    [[0, 100, 100, 18], [1, 100, 100, 18], [True, 100, 100, 18]],
])
def test_duplicate_unordered_missing_or_out_of_bounds_circles_fail(video, bad):
    with pytest.raises(ValueError):
        palette.enroll_palette(video, bad, before_s=1., note='Invalid circle test')


def test_strict_native_cutoff_and_no_fps_fallback(video, monkeypatch):
    with pytest.raises(ValueError, match='strictly precede'):
        palette.enroll_palette(video, circles(), before_s=.5, note='At boundary')
    monkeypatch.setattr(palette, '_source_frame_pts', lambda _: [5. + i / 9 for i in range(6)])
    with pytest.raises(ValueError, match='disagrees'):
        palette.enroll_palette(video, circles(), before_s=1., note='Clock disagreement')


def test_source_change_and_existing_output_preserved(video, tmp_path, monkeypatch):
    profiles, receipt = palette.enroll_palette(video, circles(), before_s=1., note='Original')
    out = tmp_path / 'package'
    palette.write_palette(out, profiles, receipt)
    original = (out / 'enrollment.json').read_bytes()
    with pytest.raises(FileExistsError):
        palette.write_palette(out, profiles, {'other': True})
    assert (out / 'enrollment.json').read_bytes() == original
    hashes = iter(['a' * 64, 'b' * 64])
    monkeypatch.setattr(palette, 'sha256_file', lambda _: next(hashes))
    with pytest.raises(ValueError, match='source changed'):
        palette.enroll_palette(video, circles(), before_s=1., note='Mutation')


def test_cli_existing_output_never_overwrites_and_invalid_input_creates_nothing(video, tmp_path):
    selections = tmp_path / 'circles.json'
    selections.write_text(json.dumps(circles()))
    out = tmp_path / 'existing'
    out.mkdir()
    sentinel = out / 'keep.txt'
    sentinel.write_text('preserve')
    args = ['balls', 'enroll-palette', str(video), '--selections', str(selections),
            '--before', '1', '--out', str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code != 0
    assert sentinel.read_text() == 'preserve'
    assert sorted(p.name for p in out.iterdir()) == ['keep.txt']
    selections.write_text('[[0,100,100,18],[0,100,100,18],[1,100,100,18]]')
    args[-1] = str(tmp_path / 'invalid')
    result = CliRunner().invoke(app, args)
    assert result.exit_code != 0
    assert not (tmp_path / 'invalid').exists()
