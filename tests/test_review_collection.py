import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.review import (
    FrameDecision,
    _atomic_write,
    collect_review,
    opencv_review_frame,
    select_frames,
)
from juggletrack.eval.reviewed_centers import ReviewedCenter, ReviewedCenters
from juggletrack.types import Detection
from tests.helpers import write_test_video


def _clip(tmp_path):
    video = tmp_path / 'source.mp4'
    write_test_video(video, n_frames=6, fps=10, size=(80, 60))
    return video


def _collect(video, out, reviewer, **kwargs):
    return collect_review(video, out, reviewer=reviewer, review_method='synthetic', **kwargs)


def test_predictable_sparse_and_consecutive_selection():
    assert select_frames(frame_count=100, start=3, stop=30, stride=7, max_frames=3) == [3, 10, 17]
    assert select_frames(frame_count=100, start=3, stop=7, stride=1) == [3, 4, 5, 6]
    for kwargs in ({'stride': 0}, {'max_frames': 0}, {'start': 100}, {'stop': 101}):
        with pytest.raises(ValueError):
            select_frames(frame_count=100, **kwargs)


def test_writer_to_unchanged_reviewed_detection_eval(tmp_path):
    video, out = _clip(tmp_path), tmp_path / 'review.json'
    centers = [ReviewedCenter(x=.25, y=.5, state='airborne'),
               ReviewedCenter(x=.75, y=.5, state='ambiguous')]

    def decide(frame, idx, t):
        assert frame.shape == (60, 80, 3)
        return {0: FrameDecision('empty'), 2: FrameDecision('partial', centers),
                4: FrameDecision('skip')}[idx]

    result = _collect(video, out, decide, stride=2)
    review = ReviewedCenters.model_validate_json(out.read_bytes())
    assert result['pending'] == 1
    assert review.review_method == 'synthetic'
    assert [f.frame_idx for f in review.frames] == [0, 2]
    assert [f.exhaustive for f in review.frames] == [True, False]
    assert [f.t for f in review.frames] == pytest.approx([0, .2])
    assert review.frames[0].centers == []
    plan = json.loads(Path(result['plan']).read_bytes())
    assert plan['frame_indices'] == [0, 2, 4]
    dets = tmp_path / 'detections.jsonl'
    dets.write_text(''.join(d.model_dump_json() + '\n' for d in [
        Detection(frame_idx=0, t=0, x=.5, y=.5),
        Detection(frame_idx=2, t=.2, x=.25, y=.5),
        Detection(frame_idx=2, t=.2, x=.75, y=.5),
        Detection(frame_idx=4, t=.4, x=.1, y=.1),
    ]))
    report = tmp_path / 'report.json'
    evaluated = CliRunner().invoke(app, ['reviewed-detection-eval', str(video), str(dets),
                                         str(out), '--tolerance-px', '3', '--out', str(report)])
    assert evaluated.exit_code == 0, evaluated.output
    scored = json.loads(report.read_bytes())
    assert (scored['tp'], scored['fp'], scored['fn']) == (1, None, 0)
    assert scored['n_ignored_predictions'] == 1
    assert scored['n_reviewed_frames'] == 2
    assert scored['review_method'] == 'synthetic'
    assert scored['fp'] is None and scored['n_unjudged_predictions'] == 0
    assert 'Known centers matched 1/1' in evaluated.output
    assert 'Extra predictions: 1 across 1 exhaustively labeled frame(s).' in evaluated.output


def test_failure_checkpoints_only_confirmed_frames_and_resume_preserves_them(tmp_path):
    video, out = _clip(tmp_path), tmp_path / 'review.json'

    def fail_after_first(frame, idx, t):
        if idx == 0:
            return FrameDecision('confirm', [ReviewedCenter(x=.5, y=.5, state='held')])
        raise RuntimeError('review interrupted')

    with pytest.raises(RuntimeError, match='interrupted'):
        _collect(video, out, fail_after_first, stride=1, max_frames=3)
    first = ReviewedCenters.model_validate_json(out.read_bytes()).frames[0]
    seen = []

    def resume(frame, idx, t):
        seen.append(idx)
        return FrameDecision('empty')

    result = _collect(video, out, resume, stride=1, max_frames=3)
    assert seen == [1, 2]
    assert result['confirmed'] == 3
    review = ReviewedCenters.model_validate_json(out.read_bytes())
    assert review.frames[0] == first
    # A completed retry never opens an image or rewrites annotations.
    before = out.read_bytes()
    _collect(video, out, lambda *args: pytest.fail('already confirmed'), stride=1, max_frames=3)
    assert out.read_bytes() == before


def test_partial_marks_checkpoint_and_resume_keeps_completeness(tmp_path):
    video, out = _clip(tmp_path), tmp_path / 'review.json'

    def partial_then_interrupt(frame, idx, t):
        if idx == 0:
            return FrameDecision('partial', [ReviewedCenter(x=.5, y=.5, state='airborne')])
        raise RuntimeError('review interrupted')

    with pytest.raises(RuntimeError, match='interrupted'):
        _collect(video, out, partial_then_interrupt, stride=1, max_frames=2)
    saved = ReviewedCenters.model_validate_json(out.read_bytes())
    assert saved.frames[0].exhaustive is False
    seen = []

    def finish(frame, idx, t):
        seen.append(idx)
        return FrameDecision('empty')

    _collect(video, out, finish, stride=1, max_frames=2)
    resumed = ReviewedCenters.model_validate_json(out.read_bytes())
    assert seen == [1]
    assert [frame.exhaustive for frame in resumed.frames] == [False, True]


def test_quit_and_skip_do_not_create_false_empty_labels(tmp_path):
    video, out = _clip(tmp_path), tmp_path / 'review.json'
    result = _collect(video, out, lambda *args: FrameDecision('quit'), stride=1)
    assert result['quit_early'] and result['confirmed'] == 0
    assert not out.exists()
    result = _collect(video, out, lambda *args: FrameDecision('skip'), stride=1)
    assert result['skipped'] == 6 and result['confirmed'] == 0
    assert not out.exists()


def test_provenance_and_plan_changes_refused_without_overwrite(tmp_path):
    video, out = _clip(tmp_path), tmp_path / 'review.json'
    _collect(video, out, lambda *args: FrameDecision('empty'), stride=2)
    before = out.read_bytes()
    with pytest.raises(ValueError, match='selection differs'):
        _collect(video, out, lambda *args: pytest.fail('should not show'), stride=1)
    with pytest.raises(ValueError, match='review method differs'):
        collect_review(video, out, reviewer=lambda *args: pytest.fail('should not show'), stride=2)
    video.write_bytes(video.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='existing review source'):
        _collect(video, out, lambda *args: pytest.fail('should not show'), stride=2)
    assert out.read_bytes() == before


def test_atomic_save_failure_and_external_change_preserve_existing_review(tmp_path):
    out = tmp_path / 'review.json'
    out.write_bytes(b'original')
    with patch('juggletrack.data.review.os.replace', side_effect=OSError('disk error')):
        with pytest.raises(OSError):
            _atomic_write(out, b'new', b'original')
    assert out.read_bytes() == b'original'
    assert list(tmp_path.iterdir()) == [out]
    with pytest.raises(ValueError, match='changed during collection'):
        _atomic_write(out, b'new', b'stale revision')
    assert out.read_bytes() == b'original'


@pytest.mark.parametrize('decision', [FrameDecision('confirm'),
                                      FrameDecision('empty', [ReviewedCenter(
                                          x=.5, y=.5, state='visible')])])
def test_incomplete_confirmations_refused(tmp_path, decision):
    video, out = _clip(tmp_path), tmp_path / 'review.json'
    with pytest.raises(ValueError, match='confirm requires'):
        _collect(video, out, lambda *args: decision)
    assert not out.exists()


def _edit_frame(monkeypatch, actions, *, width=80):
    callback = None
    events = iter(actions)

    def register(title, handler):
        nonlocal callback
        callback = handler

    def next_key(ms):
        value = next(events)
        if isinstance(value, tuple):
            callback(*value, 0, None)
            return 255
        if value == 'click':
            callback(cv2.EVENT_LBUTTONDOWN, 30, 20, 0, None)
            return 255
        return value

    monkeypatch.setattr(cv2, 'namedWindow', lambda *args: None)
    monkeypatch.setattr(cv2, 'setMouseCallback', register)
    monkeypatch.setattr(cv2, 'imshow', lambda *args: None)
    monkeypatch.setattr(cv2, 'waitKey', next_key)
    monkeypatch.setattr(cv2, 'getWindowProperty', lambda *args: 1.)
    monkeypatch.setattr(cv2, 'destroyWindow', lambda *args: None)
    return opencv_review_frame(np.zeros((60, width, 3), dtype=np.uint8), 2, .2)


def test_opencv_editor_keyboard_mouse_state_and_explicit_empty(monkeypatch):
    decision = _edit_frame(monkeypatch, [ord('h'), 'click', ord('b'), 'click', ord('u'), 13])
    assert decision.action == 'confirm'
    assert len(decision.centers) == 1
    assert decision.centers[0].state == 'held'
    assert decision.centers[0].x == pytest.approx(30/80)
    result = _edit_frame(monkeypatch, ['click', ord('u'), ord('z'), 'click', ord('z'), 'click', 13])
    zoomed, unzoomed = result.centers
    # The 20x15 crop at (20, 13) fills the 80x60 display.
    assert (zoomed.x, zoomed.y) == pytest.approx(((20 + 30/4)/80, (13 + 20/4)/60))
    assert (unzoomed.x, unzoomed.y) == pytest.approx((30/80, 20/60))
    # Enter with no points must not confirm empty.
    assert _edit_frame(monkeypatch, [13, ord('e')]).action == 'empty'


def test_zoomed_empty_requires_return_to_full_frame(monkeypatch):
    # A repeated key must not dismiss the crop and certify the next frame.
    keys = [ord('z'), ord('e'), ord('e')]
    assert _edit_frame(monkeypatch, [*keys, ord('s')]).action == 'skip'
    assert _edit_frame(monkeypatch, [*keys, ord('z'), ord('e')]).action == 'empty'


@pytest.mark.parametrize('enter', [10, 13])
def test_zoomed_confirm_preserves_marks_until_full_frame_check(monkeypatch, enter):
    decision = _edit_frame(monkeypatch, [
        ord('z'), ord('h'), 'click', enter, enter, ord('z'), ord('b'), 'click', enter,
    ])
    assert decision.action == 'confirm'
    assert [c.state for c in decision.centers] == ['held', 'ambiguous']
    assert [c.x for c in decision.centers] == pytest.approx([(30 + 30/4)/80, 30/80])


@pytest.mark.parametrize('prefix', [[], [ord('z')]])
def test_opencv_p_saves_partial_marks(monkeypatch, prefix):
    decision = _edit_frame(monkeypatch, [*prefix, 'click', ord('p')])
    assert decision.action == 'partial'
    assert len(decision.centers) == 1


def test_last_zoom_pixel_stays_visible_on_full_frame(monkeypatch):
    markers = []
    monkeypatch.setattr(cv2, 'drawMarker', lambda img, xy, *args: markers.append(xy))
    result = _edit_frame(monkeypatch, [
        (cv2.EVENT_MOUSEMOVE, 79, 59), ord('z'),
        (cv2.EVENT_LBUTTONDOWN, 79, 59), ord('z'), 13,
    ])
    # One cross in the crop, then one on the full image. Only the display
    # position is clipped to the last pixel, never the saved center.
    assert markers == [(79, 59), (79, 59)]
    point, = result.centers
    assert (point.x, point.y) == pytest.approx((79.75 / 80, 59.75 / 60))


@pytest.mark.parametrize('xy', [(29, 30), (40, 22), (50, 30), (40, 38)])
def test_marks_outside_zoom_crop_are_hidden(monkeypatch, xy):
    markers = []
    monkeypatch.setattr(cv2, 'drawMarker', lambda img, pos, *args: markers.append(pos))
    # Zoom at (40, 30) covers [30, 50) x [23, 38).
    _edit_frame(monkeypatch, [
        (cv2.EVENT_LBUTTONDOWN, *xy), (cv2.EVENT_MOUSEMOVE, 40, 30),
        ord('z'), ord('p'),
    ])
    assert markers == [xy, xy]  # Only the two full-frame redraws.


def test_point_just_outside_next_crop_does_not_round_into_view(monkeypatch):
    markers = []
    monkeypatch.setattr(cv2, 'drawMarker', lambda img, pos, *args: markers.append(pos))
    # The first crop starts at x=29. The click lands at 29 + 4*20/81,
    # just outside the second crop, where it would round to display x=0.
    _edit_frame(monkeypatch, [
        (cv2.EVENT_MOUSEMOVE, 39, 30), ord('z'),
        (cv2.EVENT_LBUTTONDOWN, 4, 30), ord('z'),
        (cv2.EVENT_MOUSEMOVE, 40, 30), ord('z'), ord('p'),
    ], width=81)
    assert markers == [(4, 30), (30, 30), (30, 30)]
