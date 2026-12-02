"""Foreground proposals are stop-only review evidence, never observations."""
import numpy as np
import pytest

from juggletrack.detect import seed_track as track
from juggletrack.types import Detection

cv2 = pytest.importorskip('cv2')


def image():
    result = np.full((200, 200, 3), [35, 45, 200], np.uint8)
    cv2.circle(result, (100, 100), 16, (20, 30, 220), -1)
    return result


def seed():
    return Detection(frame_idx=0, t=0., x=.5, y=.5, w=.2, h=.2)


@pytest.mark.parametrize('adapt', [False, True])
def test_preview_never_extends_or_changes_original_stop(adapt):
    frames = [(i, i/30, image()) for i in range(4)]
    original = track.follow_seed(frames, seed(), adapt_area=adapt)
    preview = track.follow_seed(frames, seed(), adapt_area=adapt, separate_background=True)
    proposals = preview[-1].pop('foreground_preview')
    assert preview == original
    assert len(preview) == 2
    assert preview[-1]['status'] == 'abstained_no_pixel_component'
    assert 'center_px' not in preview[-1]
    assert not preview[-1]['candidates']
    assert proposals['status'] == 'proposals' and proposals['total'] == 1
    candidate = proposals['proposals'][0]
    assert candidate['center_px'] == pytest.approx([100, 100])
    assert candidate['segmentation'] == 'fixed_seed_foreground_annulus'
    left, top, right, bottom = candidate['box_px']
    assert 0 < left < right < 200 and 0 < top < bottom < 200
    assert set(candidate) == {'center_px', 'area_px', 'prediction_distance_px',
                              'segmentation', 'box_px'}


def test_no_option_never_builds_background_model(monkeypatch):
    monkeypatch.setattr(track, '_seed_background', lambda *a: pytest.fail('not opt-in'))
    track.follow_seed([(0, 0., image()), (1, 1/30, image())], seed())


def test_ordinary_and_ambiguous_rows_never_compute_preview(monkeypatch):
    a = np.full((200, 200, 3), 245, np.uint8)
    cv2.circle(a, (100, 100), 16, (20, 30, 220), -1)
    two = np.full_like(a, 245)
    for x in (80, 120):
        cv2.circle(two, (x, 100), 11, (20, 30, 220), -1)
    monkeypatch.setattr(track, '_foreground_mask', lambda *a: pytest.fail('not stopped'))
    for following, status in [(a, 'observed'), (two, 'abstained_ambiguous_components')]:
        frames = [(0, 0., a), (1, 1/30, following)]
        actual = track.follow_seed(frames, seed(), separate_background=True)
        assert actual == track.follow_seed(frames, seed())
        assert actual[-1]['status'] == status


@pytest.mark.parametrize('edge,small', [(True, False), (False, True)])
def test_preview_cannot_bypass_edge_or_use_smaller_area(monkeypatch, edge, small):
    def split(lab, *args):
        result = np.zeros(lab.shape[:2], np.uint8)
        if edge:
            result[90:120, :30] = 1
        elif small:
            result[95:105, 95:105] = 1
        return result
    monkeypatch.setattr(track, '_foreground_mask', split)
    rows = track.follow_seed([(0, 0., image()), (1, 1/30, image())], seed(),
                             adapt_area=True, separate_background=True)
    assert rows[-1]['foreground_preview'] == dict(
        status='no_viable_proposal', total=0, proposals=[])


def test_preview_selection_is_bounded_and_deterministically_ordered(monkeypatch):
    mask = np.zeros((200, 200), np.uint8)
    for x, y in [(40, 40), (100, 40), (160, 40), (40, 160), (100, 160), (160, 160)]:
        mask[y-10:y+10, x-10:x+10] = 1
    monkeypatch.setattr(track, '_foreground_mask', lambda *args: mask)
    preview = track._foreground_preview(np.zeros((200, 200, 3)), mask,
        np.zeros(3), np.zeros((4, 3)), np.array([100, 100]), (30, 40), 100, 1000, 50, 200)
    assert preview['total'] == 6 and len(preview['proposals']) == 3
    assert preview == track._foreground_preview(np.zeros((200, 200, 3)), mask,
        np.zeros(3), np.zeros((4, 3)), np.array([100, 100]), (30, 40), 100, 1000, 50, 200)
    distances = [p['prediction_distance_px'] for p in preview['proposals']]
    assert distances == sorted(distances)


def test_clock_gap_precedes_preview(monkeypatch):
    monkeypatch.setattr(track, '_foreground_mask', lambda *a: pytest.fail('clock stop'))
    frames = [(0, 0., image()), (1, .2, image())]
    assert track.follow_seed(frames, seed(), separate_background=True) == track.follow_seed(frames, seed())


def test_full_frame_and_tiny_surroundings_disable_preview_safely(monkeypatch):
    monkeypatch.setattr(cv2, 'kmeans', lambda *a: pytest.fail('no surroundings'))
    assert track._seed_background(np.zeros((2160, 3840, 3), np.uint8),
                                  np.array([1920, 1080]), 3840, 2160) is None
    assert track._seed_background(np.zeros((1, 3, 3), np.uint8),
                                  np.array([1, 0]), 1, 1) is None
    full = seed().model_copy(update=dict(w=1., h=1.))
    rows = track.follow_seed([(0, 0., image()), (1, 1/30, image())], full,
                             separate_background=True)
    assert rows[-1]['foreground_preview'] == dict(
        status='insufficient_background', total=0, proposals=[])


def test_large_background_sampling_is_bounded(monkeypatch):
    shapes = []
    def kmeans(samples, *args):
        shapes.append(samples.shape)
        return 0, None, np.zeros((4, 3), np.float32)
    monkeypatch.setattr(cv2, 'kmeans', kmeans)
    large = np.zeros((2160, 3840, 3), np.uint8)
    track._seed_background(large, np.array([1920, 1080]), 1000, 1000)
    assert shapes and 4 <= shapes[0][0] <= track._SEED_SAMPLE_CAP


@pytest.mark.parametrize('adapt', [False, True])
def test_source_region_option_threads_without_changing_observations(tmp_path, monkeypatch, adapt):
    from tests.test_source_region_track import fixture
    video, region, _ = fixture(tmp_path, monkeypatch)
    ordinary = track.inspect_seed_track(video, region=region, max_frames=3, adapt_area=adapt)
    preview = track.inspect_seed_track(video, region=region, max_frames=3, adapt_area=adapt,
                                       separate_background=True)
    assert preview.pop('method') == ordinary.pop('method')+'_foreground_preview'
    assert preview == ordinary


def test_small_native_distance_matches_frozen_tensor_formula():
    rng = np.random.default_rng(2026)
    lab = rng.integers(0, 256, (29, 31, 3)).astype(float)
    color = np.array([130., 180., 160.])
    bg = np.array([[110., 170., 150.], [90., 160., 145.],
                   [80., 150., 135.], [200., 180., 160.]])/np.array([40, 5, 5])
    scale = np.array([40., 5., 5.])
    standardized = lab/scale
    foreground = np.sum((standardized-color/scale)**2, axis=2)
    background = np.min(np.sum((standardized[:, :, None, :]-bg)**2, axis=3), axis=2)
    mask = (foreground+.5 < background).astype('uint8')
    expected = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    actual = track._foreground_mask(lab, np.ones(mask.shape, np.uint8), color, bg)
    np.testing.assert_array_equal(actual, expected)


def test_adaptive_smaller_observations_never_compute_preview(monkeypatch):
    from tests.test_seed_track_area_history import image as prop_image, established
    props = established()+[[(100, 10)], [(100, 9)]]
    frames = [(i, i/30, prop_image(*p)) for i, p in enumerate(props)]
    selected = Detection(frame_idx=0, t=0., x=100/300, y=.5, w=40/300, h=.2)
    monkeypatch.setattr(track, '_foreground_mask', lambda *a: pytest.fail('history wins'))
    actual = track.follow_seed(frames, selected, adapt_area=True, separate_background=True)
    assert actual == track.follow_seed(frames, selected, adapt_area=True)
    assert actual[-1]['area_gate'] == 'causal_history_fallback'


def test_empty_search_has_explicit_preview_status():
    # Direct frame iterators can supply a smaller next frame; inspection wrappers
    # reject dimension drift, while this defensive no-search branch stays safe.
    frames = [(0, 0., image()), (1, 1/30, np.zeros((1, 1, 3), np.uint8))]
    rows = track.follow_seed(frames, seed().model_copy(update=dict(x=.75, y=.75)),
                             separate_background=True)
    assert rows[-1]['foreground_preview'] == dict(status='empty_search', total=0, proposals=[])


def test_background_model_is_deterministic():
    im = np.random.default_rng(42).integers(0, 256, (80, 90, 3), dtype=np.uint8)
    first = track._seed_background(im, np.array([45, 40]), 30, 30)
    second = track._seed_background(im, np.array([45, 40]), 30, 30)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize('height,width', [(511, 513), (513, 511),
    (8, 4_500_000), (4_500_000, 8), (1, 10**9), (10**9, 1), (10**18, 1), (1, 10**18), (2000, 2000)])
def test_background_grid_strides_bound_discrete_samples(height, width):
    import math

    row_step, column_step = track._seed_sample_strides(height, width)
    assert row_step >= 1 and column_step >= 1
    assert ((height+row_step-1)//row_step)*((width+column_step-1)//column_step) <= track._SEED_SAMPLE_CAP
    old_step = max(1, math.ceil(math.sqrt(height*width/track._SEED_SAMPLE_CAP)))
    if math.ceil(height/old_step)*math.ceil(width/old_step) <= track._SEED_SAMPLE_CAP:
        assert (row_step, column_step) == (old_step, old_step)


@pytest.mark.parametrize('transpose', [False, True])
def test_extreme_aspect_background_caps_grid_before_conversion_and_kmeans(monkeypatch, transpose):
    # A broadcast view exercises the actual conversion/model path without a
    # 108MB source allocation. The former isotropic grid sent 70313 negatives.
    im = np.broadcast_to(np.array([80, 110, 85], np.uint8), (4_500_000, 8, 3))
    center, bw, bh = np.array([4., 2_250_000.]), 8., 2_250_000.
    if transpose:
        im = im.transpose(1, 0, 2)
        center, bw, bh = center[::-1], bh, bw
    converted, modeled = [], []
    original = cv2.cvtColor

    def convert(sample, code):
        converted.append(sample.shape[0]*sample.shape[1])
        return original(sample, code)

    def kmeans(sample, *args):
        modeled.append(len(sample))
        return 0, None, np.zeros((4, 3), np.float32)

    monkeypatch.setattr(cv2, 'cvtColor', convert)
    monkeypatch.setattr(cv2, 'kmeans', kmeans)
    track._seed_background(im, center, bw, bh)
    assert converted and modeled
    assert max(converted) <= track._SEED_SAMPLE_CAP
    assert max(modeled) <= track._SEED_SAMPLE_CAP
