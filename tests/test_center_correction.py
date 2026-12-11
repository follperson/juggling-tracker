import errno
import json
import os

import cv2
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.review import FrameDecision, collect_review, correct_reviewed_center_frame
from juggletrack.eval.benchmark import _sha256
from juggletrack.eval.reviewed_centers import ReviewedCenter
from juggletrack.types import Detection
from juggletrack.video.reader import VideoReader
from tests.helpers import write_test_video


@pytest.fixture
def inputs(tmp_path):
    video = tmp_path / 'source.mp4'
    write_test_video(video, n_frames=6, fps=10, size=(80, 60))
    review = tmp_path / 'original.json'
    review.write_text(json.dumps({
        'schema_version': 1, 'review_method': 'synthetic', 'source_sha256': _sha256(video),
        'width': 80, 'height': 60, 'frames': [
            {'frame_idx': 0, 't': 0., 'exhaustive': False, 'centers': [
                {'x': .5, 'y': .5, 'state': 'held', 'visible_box': {
                    'left': .4, 'right': .6, 'top': .4, 'bottom': .6}},
                {'x': .8, 'y': .8, 'state': 'ambiguous', 'visible_box': None},
            ]},
            {'frame_idx': 2, 't': .2004, 'centers': []},
            {'frame_idx': 4, 't': .4, 'exhaustive': True, 'centers': []},
        ],
    }))
    return video, review, tmp_path / 'corrected.json'


def _correct(inputs, reviewer, **kwargs):
    return correct_reviewed_center_frame(
        *inputs, reviewer=reviewer, **({'frame_idx': 2, 'review_method': 'synthetic'} | kwargs))


def _marked():
    return FrameDecision('confirm', [ReviewedCenter(x=.5, y=.5, state='airborne')])


def test_cli_reopens_original_pixels_and_corrected_review_evaluates(inputs, monkeypatch):
    video, review, out = inputs
    plan = review.with_suffix('.json.selection.json')
    plan.write_text('original plan')
    before = review.read_bytes()
    callback = None
    events = iter([ord('a'), 'click', 13])
    captured = []

    def register(title, handler):
        nonlocal callback
        callback = handler

    def next_key(ms):
        value = next(events)
        if value == 'click':
            callback(cv2.EVENT_LBUTTONDOWN, 28, 45, 0, None)
            return 255
        return value

    monkeypatch.setattr(cv2, 'namedWindow', lambda *args: None)
    monkeypatch.setattr(cv2, 'setMouseCallback', register)
    monkeypatch.setattr(cv2, 'imshow', lambda title, image: captured.append(image.copy()))
    monkeypatch.setattr(cv2, 'waitKey', next_key)
    monkeypatch.setattr(cv2, 'getWindowProperty', lambda *args: 1.)
    monkeypatch.setattr(cv2, 'destroyWindow', lambda *args: None)

    runner = CliRunner()
    command = ['correct-centers', str(video), str(review), '--frame', '2', '--out', str(out)]
    rejected = runner.invoke(app, command)
    assert rejected.exit_code == 2 and 'method must match' in rejected.output
    assert not captured and not out.exists()
    result = runner.invoke(app, [*command, '--method', 'synthetic'])
    assert result.exit_code == 0, result.output
    assert 'Corrected frame 2' in result.output
    assert review.read_bytes() == before
    assert plan.read_text() == 'original plan'
    assert not out.with_suffix('.json.selection.json').exists()
    assert not out.with_suffix('.json.lock').exists()

    with VideoReader(video) as reader:
        _, _, target = next(item for item in reader.frames() if item[0] == 2)
    assert (captured[0][:60, :80] == target).all()
    expected = json.loads(before)
    expected['frames'][1]['centers'] = [{'x': .35, 'y': .75, 'state': 'airborne'}]
    assert json.loads(out.read_bytes()) == expected

    detections = out.with_name('detections.jsonl')
    detections.write_text(Detection(frame_idx=2, t=.2, x=.35, y=.75).model_dump_json() + '\n')
    report = out.with_name('report.json')
    evaluated = runner.invoke(app, ['reviewed-detection-eval', str(video), str(detections),
                                    str(out), '--tolerance-px', '3', '--out', str(report)])
    assert evaluated.exit_code == 0, evaluated.output
    scores = json.loads(report.read_bytes())
    assert scores['tp'] == 1 and scores['n_reviewed_frames'] == 3
    refused = runner.invoke(app, [*command, '--method', 'synthetic'])
    assert refused.exit_code == 2 and 'must be a new file' in refused.output
    assert json.loads(out.read_bytes()) == expected


@pytest.mark.parametrize('action', ['empty', 'skip', 'quit'])
def test_cancel_leaves_no_output_and_can_retry(inputs, action):
    _, _, out = inputs
    assert not _correct(inputs, lambda *args: FrameDecision(action))
    assert not out.exists()
    partial = FrameDecision('partial', _marked().centers)
    assert _correct(inputs, lambda *args: partial)
    assert json.loads(out.read_bytes())['frames'][1]['exhaustive'] is False


@pytest.mark.parametrize('frame_idx', [0, 1, 2])
def test_only_an_exhaustive_empty_frame_can_be_reopened(inputs, frame_idx):
    _, review, out = inputs
    if frame_idx == 2:
        document = json.loads(review.read_bytes())
        document['frames'][1]['exhaustive'] = False
        review.write_text(json.dumps(document))
    with pytest.raises(ValueError, match='confirmed complete empty'):
        _correct(inputs, lambda *args: pytest.fail('opened editor'), frame_idx=frame_idx)
    assert not out.exists()


@pytest.mark.parametrize('change', ['source', 'clock', 'dimensions'])
def test_rejects_source_mismatch_before_editor(inputs, change):
    video, review, out = inputs
    document = json.loads(review.read_bytes())
    if change == 'source':
        video.write_bytes(video.read_bytes() + b'changed')
    elif change == 'clock':
        document['frames'][2]['t'] = .41
    else:
        document['height'] += 1
    review.write_text(json.dumps(document))
    with pytest.raises(ValueError, match='differs|differ'):
        _correct(inputs, lambda *args: pytest.fail('opened editor'))
    assert not out.exists()


@pytest.mark.parametrize('changed', ['video', 'review'])
def test_rejects_inputs_changed_in_editor(inputs, changed):
    video, review, out = inputs
    changed_path = video if changed == 'video' else review

    def change_then_confirm(*args):
        changed_path.write_bytes(changed_path.read_bytes() + b' ')
        return _marked()

    with pytest.raises(ValueError, match='changed during correction'):
        _correct(inputs, change_then_confirm)
    assert not out.exists()


@pytest.mark.parametrize('destination', [
    'parent', 'hardlink', 'dangling', 'parent_plan', 'parent_lock', 'stale_plan',
])
def test_rejects_occupied_and_reserved_paths(inputs, destination):
    video, review, out = inputs
    original = review.read_bytes()
    if destination == 'parent':
        out = review
    if destination == 'hardlink':
        os.link(review, out)
    if destination == 'dangling':
        out.symlink_to(out.with_name('missing.json'))
    if destination == 'parent_plan':
        out = review.with_suffix('.json.selection.json')
    if destination == 'parent_lock':
        out = review.with_suffix('.json.lock')
    if destination == 'stale_plan':
        out.with_suffix('.json.selection.json').write_text('stale plan')
    with pytest.raises(ValueError, match='must be a new file|original review sidecars'):
        _correct((video, review, out), lambda *args: pytest.fail('opened editor'))
    assert review.read_bytes() == original


@pytest.mark.parametrize('occupy_destination', [False, True])
def test_failed_publish_cleans_temporary_and_keeps_original(
    inputs, monkeypatch, occupy_destination,
):
    _, review, out = inputs
    original = review.read_bytes()
    link = os.link

    def fail_publish(source, destination):
        if not occupy_destination:
            raise OSError('simulated publication failure')
        destination.write_bytes(b'another writer')
        link(source, destination)

    monkeypatch.setattr('juggletrack.data.review.os.link', fail_publish)
    with pytest.raises(OSError, match='publication failure|File exists'):
        _correct(inputs, lambda *args: _marked())
    assert list(out.parent.glob('.corrected.json.*')) == []
    assert review.read_bytes() == original
    if occupy_destination:
        assert out.read_bytes() == b'another writer'
    else:
        assert not out.exists()


def test_first_collection_checkpoint_cannot_overwrite_concurrent_correction(inputs, monkeypatch):
    video, _, out = inputs
    out = out.resolve()
    link = os.link
    correction = None

    def interleave(source, destination):
        nonlocal correction
        if destination != out:
            link(source, destination)
        elif correction is None:
            # Collection starts after correction checked for its selection sidecar.
            correction = source
            with pytest.raises(FileExistsError):
                collect_review(video, out, start=2, stop=3, review_method='synthetic',
                               reviewer=lambda *args: FrameDecision('empty'))
        else:
            # Both reached their first publication. Give the correction the first link.
            link(correction, destination)
            link(source, destination)

    monkeypatch.setattr('juggletrack.data.review.os.link', interleave)
    assert _correct(inputs, lambda *args: _marked())
    derived = json.loads(out.read_bytes())
    assert derived['frames'][1]['centers'] == [{'x': .5, 'y': .5, 'state': 'airborne'}]
    assert not out.with_suffix('.json.selection.json').exists()


@pytest.mark.parametrize('code', [errno.ENOTSUP, errno.EPERM])
def test_no_hardlinks_allows_collection_and_resume_but_refuses_correction(inputs, monkeypatch, code):
    video, _, out = inputs

    def unsupported(*args):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr('juggletrack.data.review.os.link', unsupported)
    collected = out.with_name('collected.json')
    first = collect_review(
        video, collected, stop=2, stride=1, review_method='synthetic',
        reviewer=lambda image, idx, t: FrameDecision('quit' if idx else 'empty'),
    )
    assert first['confirmed'] == 1
    resumed = collect_review(
        video, collected, stop=2, stride=1, review_method='synthetic',
        reviewer=lambda *args: FrameDecision('empty'),
    )
    assert resumed['confirmed'] == 2
    with pytest.raises(OSError) as failure:
        _correct(inputs, lambda *args: _marked())
    assert failure.value.errno == code
    assert not out.exists()
