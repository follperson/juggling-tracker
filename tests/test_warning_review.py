import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.warning_review import export_warning_review
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.video.reader import VideoReader
from tests.helpers import cli_words, write_test_video
from tests.test_source_review import known_pts


@pytest.fixture
def source(tmp_path, monkeypatch):
    video = tmp_path / 'source.mp4'
    write_test_video(video, n_frames=8, fps=10, size=(80, 60))
    known_pts(monkeypatch, [2, 2.04, 2.11, 2.17, 2.23, 2.29, 2.36, 2.48])
    return video


def labels(source):
    return dict(schema_version=1, source_sha256=sha256_file(source), review_method='human',
                source_size=[80, 60], trials=[dict(id='earlier', kind='loss', first_frame=0,
                last_frame=2, onset_first_frame=1, onset_last_frame=2,
                source_marks=[dict(frame_idx=1, x_px=20, y_px=30, radius_px=4)]),
                dict(id='later', kind='no_loss', first_frame=5, last_frame=7)])


def save(tmp_path, value):
    path = tmp_path / 'resume.json'
    path.write_text(json.dumps(value))
    return path


def test_native_export_binding_and_safe_offline_json(source, tmp_path):
    out = tmp_path / 'new'
    original = labels(source)
    original.update(use='holdout', review_method='model_assisted',
                    full_source_pts_s=[2, 2.04, 2.11, 2.17, 2.23, 2.29, 2.36, 2.48],
                    note='</script><script>alert(1)</script>')
    resume = save(tmp_path, original)
    raw = resume.read_bytes()
    manifest = export_warning_review(source, out, frames=(2, 4), resume=resume)
    assert [r['frame_idx'] for r in manifest['frames']] == [2, 3, 4]
    assert manifest['source_frame_count'] == 8
    assert 'full_source_pts_s' not in manifest
    assert [r['source_pts_s'] for r in manifest['frames']] == [2.11, 2.17, 2.23]
    assert manifest['source_size'] == [80, 60]
    assert manifest['source_sha256'] == sha256_file(source)
    with VideoReader(source) as reader:
        native = list(reader.frames())[2][2]
    assert np.array_equal(cv2.imread(str(out / manifest['frames'][0]['image'])), native)
    review = json.loads((out / 'review.json').read_text())
    assert review['trials'] == original['trials']
    assert review['review_method'] == 'model_assisted'
    assert review['use'] == 'holdout'
    assert review['full_source_pts_s'] == original['full_source_pts_s']
    assert resume.read_bytes() == raw
    page = (out / 'index.html').read_text()
    assert original['note'] not in page
    assert r'\u003c/script>' in page
    assert '__WARNING_REVIEW_DATA__' not in page
    for file in ('manifest.json', 'review.json', 'index.html'):
        assert str(source) not in (out / file).read_text()


def test_fresh_has_no_training_use_and_cli_validates(source, tmp_path):
    out = tmp_path / 'fresh'
    result = CliRunner().invoke(app, ['warning-review', str(source), '--frames', '1', '3',
                                     '--out', str(out), '--review-method', 'model_assisted'])
    assert result.exit_code == 0, result.output
    review = json.loads((out / 'review.json').read_text())
    assert review['review_method'] == 'model_assisted'
    assert review['trials'] == []
    assert 'use' not in review
    bad = CliRunner().invoke(app, ['warning-review', str(source), '--out', str(tmp_path/'bad')])
    assert bad.exit_code != 0
    assert 'frames' in cli_words(bad.output)


@pytest.mark.parametrize('change', [
    lambda r: r.update(schema_version=True),
    lambda r: r.update(source_sha256='0'*64),
    lambda r: r.update(source_size=[60, 80]),
    lambda r: r.update(source_frame_count=7),
    lambda r: r.update(review_method='synthetic'),
    lambda r: r['trials'][1].update(last_frame=8),
    lambda r: r['trials'][1].update(first_frame=2),
    lambda r: r['trials'][1].update(id='earlier'),
    lambda r: r['trials'][0]['source_marks'][0].update(frame_idx=8),
    lambda r: r['trials'][0]['source_marks'][0].update(x_px=80),
    lambda r: r['trials'][0]['source_marks'][0].update(radius_px=float('nan')),
])
def test_resume_validates_entire_source_before_creating_output(source, tmp_path, change):
    review = labels(source)
    change(review)
    out = tmp_path / 'bad'
    with pytest.raises(ValueError):
        export_warning_review(source, out, frames=(3, 4), resume=save(tmp_path, review))
    assert not out.exists()


def test_no_subsampling_or_overwriting_and_clean_retry(source, tmp_path, monkeypatch):
    out = tmp_path / 'review'
    with pytest.raises(ValueError, match='max_frames'):
        export_warning_review(source, out, frames=(0, 7), max_frames=7)
    assert not out.exists()
    out.mkdir()
    evidence = out / 'prior.json'
    evidence.write_text('keep')
    with pytest.raises(ValueError, match='new directory'):
        export_warning_review(source, out, frames=(0, 2))
    assert evidence.read_text() == 'keep'
    link = tmp_path / 'link'
    link.symlink_to(out, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        export_warning_review(source, link, frames=(0, 2))
    export_warning_review(source, link / 'child', frames=(0, 2))
    assert (out / 'child' / 'index.html').is_file()
    failed = tmp_path / 'failed'
    original = Path.read_text

    def fail_template(path, *args, **kwargs):
        if path.name == 'warning_review.html':
            raise OSError('template unavailable')
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'read_text', fail_template)
        with pytest.raises(OSError, match='unavailable'):
            export_warning_review(source, failed, frames=(0, 2))
    assert not failed.exists()
    export_warning_review(source, failed, frames=(0, 2))
    assert (failed / 'index.html').is_file()


def test_source_route_hashes_twice_probes_once_and_opens_decoder_once(source, tmp_path, monkeypatch):
    from juggletrack.data import review as native

    counts = dict(hash=0, pts=0, reader=0)
    original_hash, original_pts, original_reader = native._sha256, native._source_frame_pts, native.VideoReader

    def hashed(path):
        if Path(path) == source:
            counts['hash'] += 1
        return original_hash(path)

    def timestamps(path):
        counts['pts'] += 1
        return original_pts(path)

    def reader(path):
        counts['reader'] += 1
        return original_reader(path)

    monkeypatch.setattr(native, '_sha256', hashed)
    monkeypatch.setattr(native, '_source_frame_pts', timestamps)
    monkeypatch.setattr(native, 'VideoReader', reader)
    out = tmp_path / 'efficient'
    export_warning_review(source, out, frames=(3, 4), resume=save(tmp_path, labels(source)))
    assert counts == dict(hash=2, pts=1, reader=1)
    assert 'full_source_pts_s' not in (out / 'manifest.json').read_text()
    assert 'full_source_pts_s' not in (out / 'index.html').read_text()
