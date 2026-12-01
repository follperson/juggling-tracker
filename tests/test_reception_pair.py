import json

import cv2
import numpy as np
import pytest

from juggletrack.data.reception_pair import (
    ARRIVAL_S,
    FLOOR_Y,
    GRAVITY,
    RELEASE_S,
    RESTITUTION,
    floor_impacts,
    generate_reception_pair,
    reception_state,
)
from juggletrack.eval.synthetic_occlusion import _load_scene


def test_shared_ingress_and_distinct_possession_with_same_lowered_palm():
    for t in np.arange(0, 3, 1/30):
        held = reception_state(t, 'capture')
        miss = reception_state(t, 'miss')
        assert held['palm_xy'] == miss['palm_xy']
        if t < ARRIVAL_S:
            assert held == miss
    start = reception_state(1, 'capture')
    bottom = reception_state(1.6, 'capture')
    assert bottom['ball_xy'][1] - start['ball_xy'][1] > .25
    assert bottom['support']
    assert not reception_state(RELEASE_S, 'capture')['support']
    assert reception_state(1.4, 'miss')['ball_xy'][1] > bottom['ball_xy'][1]


def test_continuous_capture_release_and_ballistic_bounce():
    eps = 1e-6
    for t in (ARRIVAL_S, 1.6, RELEASE_S):
        a = reception_state(t-eps, 'capture')['ball_xy'][1]
        b = reception_state(t, 'capture')['ball_xy'][1]
        c = reception_state(t+eps, 'capture')['ball_xy'][1]
        assert a == pytest.approx(b, abs=1e-6)
        assert c == pytest.approx(b, abs=1e-6)
        assert (b-a)/eps == pytest.approx((c-b)/eps, abs=1e-4)
    impact, outgoing = floor_impacts(2)[0]
    pre = reception_state(impact-eps, 'miss')['ball_xy'][1]
    at = reception_state(impact, 'miss')['ball_xy'][1]
    post = reception_state(impact+eps, 'miss')['ball_xy'][1]
    assert at == pytest.approx(FLOOR_Y)
    assert -(post-at)/eps == pytest.approx(RESTITUTION*(at-pre)/eps, abs=1e-5)
    assert outgoing > 0
    for t in (0.7, 1.3, impact+.1, 2.2):
        y = [reception_state(t+d, 'miss')['ball_xy'][1] for d in (-.001, 0, .001)]
        assert (y[2]-2*y[1]+y[0])/.001**2 == pytest.approx(GRAVITY, abs=1e-7)


def test_encoded_pair_readback_masks_clock_and_events(tmp_path):
    generate_reception_pair(tmp_path)
    decoded = {}
    for outcome in ('capture', 'miss'):
        scene = tmp_path/outcome
        manifest, annotations, pts, masks = _load_scene(scene)
        assert 'variant' not in manifest
        assert len(pts) == 90
        assert pts[30]-pts[0] == pytest.approx(1)
        assert pts[60]-pts[0] == pytest.approx(2)
        assert manifest['events'][0]['first_frame'] == 30
        truth = json.loads((scene/'truth.json').read_text())['frames']
        assert all('props' not in row for row in truth)
        assert all({1, 2, 3} == set(frame) for frame in annotations.values())
        assert all(frame['source_pts_s'] == t for frame, t in zip(truth, pts))
        cap = cv2.VideoCapture(str(scene/'scene.mp4'))
        frames = []
        while True:
            ok, image = cap.read()
            if not ok:
                break
            frames.append(image)
        cap.release()
        assert len(frames) == 90
        # Source pixels, not merely saved labels, contain the target at its center.
        for i in (29, 30, 45, 60, 75):
            x, y = annotations[i][1]['projected_center']
            assert masks[i][round(y), round(x)] == 1
            blue, green, red = frames[i][round(y), round(x)]
            assert int(green) > max(int(blue), int(red)) + 30
        decoded[outcome] = frames
    assert all(np.array_equal(a, b) for a, b in
               zip(decoded['capture'][:30], decoded['miss'][:30]))
    assert not np.array_equal(decoded['capture'][45], decoded['miss'][45])
    with pytest.raises(ValueError, match='empty'):
        generate_reception_pair(tmp_path)


def test_interrupted_render_preserves_empty_output(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError('render failed')

    monkeypatch.setattr('juggletrack.data.reception_pair.render_frame', fail)
    with pytest.raises(OSError, match='render failed'):
        generate_reception_pair(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_two_height_truth_matches_ingress_and_separates_carry_from_slip():
    from juggletrack.data.reception_pair import SLIP_S, slip_impacts, two_height_state

    for t in np.arange(0, 3, 1/30):
        retained = two_height_state(t, 'capture')
        slipped = two_height_state(t, 'miss')
        assert retained[1] == slipped[1]
        assert retained[0]['palm_xy'] == slipped[0]['palm_xy']
        if t < ARRIVAL_S:
            assert retained == slipped
    a, b = two_height_state(1, 'capture')
    assert b['ball_xy'][1] - a['ball_xy'][1] == pytest.approx(.22)
    for ball in (0, 1):
        relative = []
        for t in (1, 1.2, 1.4, 1.6):
            state = two_height_state(t, 'capture')[ball]
            assert state['support']
            relative.append(np.array(state['ball_xy']) - np.array(state['palm_xy']))
        assert np.allclose(relative, relative[0])
    slipped = two_height_state(1.6, 'miss')[0]
    assert not slipped['support']
    assert slipped['ball_xy'][1] - slipped['palm_xy'][1] > .1
    impact = slip_impacts(3)[0][0]
    assert two_height_state(impact, 'miss')[0]['ball_xy'][1] == pytest.approx(FLOOR_Y)
    eps = 1e-6
    y = [two_height_state(SLIP_S+d, 'miss')[0]['ball_xy'][1] for d in (-eps, 0, eps)]
    assert (y[1]-y[0])/eps == pytest.approx((y[2]-y[1])/eps, abs=1e-4)
    for t in (1.3, impact+.1):
        y = [two_height_state(t+d, 'miss')[0]['ball_xy'][1] for d in (-.001, 0, .001)]
        assert (y[2]-2*y[1]+y[0])/.001**2 == pytest.approx(GRAVITY, abs=1e-7)


@pytest.mark.parametrize('fps', [15, 30])
def test_two_height_encoded_truth_and_ball_identity(tmp_path, fps):
    generate_reception_pair(tmp_path, fps=fps, two_height=True)
    pair_frames = {}
    for outcome in ('capture', 'miss'):
        scene = tmp_path/outcome
        manifest, annotations, pts, masks = _load_scene(scene)
        assert len(pts) == 3*fps
        assert manifest['variant'] == 'two_height'
        event_times = [e['t'] for e in manifest['events']]
        assert event_times == sorted(event_times)
        assert sum(e['kind'] == 'catch' for e in manifest['events']) == (
            2 if outcome == 'capture' else 1)
        truth = json.loads((scene/'truth.json').read_text())['frames']
        for i in (fps-1, fps, int(1.6*fps), 2*fps):
            assert pts[i] - pts[0] == pytest.approx(i/fps, abs=1e-6)
            for prop in truth[i]['props']:
                x, y = prop['ball_xy']
                assert masks[i][round(y*480), round(x*640)] == prop['ball_id']
                center = annotations[i][prop['ball_id']]['projected_center']
                assert center == pytest.approx([x*640, y*480], abs=.6)
        pair_frames[outcome] = [cv2.imread(str(scene/'images'/f'frame_{i:06d}.jpg'))
                                for i in range(int(1.2*fps))]
    assert all(np.array_equal(a, b) for a, b in zip(*pair_frames.values()))
