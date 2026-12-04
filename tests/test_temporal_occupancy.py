"""Occupancy is review evidence, including negative and ambiguous cases."""
import hashlib
import json

import cv2
import numpy as np
import pytest

from juggletrack.detect.temporal import (
    OCCUPANCY_RECIPE,
    RECIPE,
    _occupancy_candidates,
    _rectangle_contrast,
    temporal_frames,
    temporal_report,
)


def scene(value=128):
    return np.full((200, 200), value, dtype=np.uint8)


def test_both_signed_polarities_gray_ceiling_removed_and_context():
    background = scene()
    current = scene()
    current[20:28, 20:28] = 180  # brightening
    current[50:58, 50:58] = 115  # below signed threshold
    current[80:88, 80:88] = 100  # darkening within baseline gray ceiling
    current[110:118, 110:118] = 160
    background[110:118, 110:118] = 210  # darkening above baseline ceiling
    previous, successor = scene(), scene()
    previous[20:28, 20:28] = 150
    successor[20:28, 20:28] = 170
    candidates = _occupancy_candidates(current, background, previous, successor, 200, 200)
    assert len(candidates) == 3
    assert [c['component_index'] for c in candidates] == list(range(3))
    assert sorted(c['evidence_rank'] for c in candidates) == [1, 2, 3]
    bright = next(c for c in candidates if c['polarity'] == 'brightening')
    assert bright['mean_signed_darkening'] == -52
    assert bright['occupancy']['current_contrast'] == pytest.approx(52/255)
    assert bright['occupancy']['previous_contrast'] == pytest.approx(22/255)
    assert bright['occupancy']['next_contrast'] == pytest.approx(42/255)
    assert bright['occupancy']['background_contrast'] == 0
    assert all(c['mean_signed_darkening'] > 0 for c in candidates if c['polarity'] == 'darkening')
    assert any(c['bbox_working_px'] == [110, 110, 8, 8] for c in candidates)



def test_touching_opposite_polarities_are_independent_components():
    current, background = scene(), scene()
    current[40:48, 40:48] = 20
    current[40:48, 48:56] = 220
    candidates = _occupancy_candidates(current, background, scene(), scene(), 191, 143)
    assert len(candidates) == 2
    assert {c['polarity'] for c in candidates} == {'darkening', 'brightening'}
    assert all(c['bbox_working_px'][2:] == [8, 8] for c in candidates)
    for candidate in candidates:
        x, y, w, h = candidate['bbox_working_px']
        assert candidate['bbox_px'] == pytest.approx([x*191/200, y*143/200, w*191/200, h*143/200])

def test_occupied_ranks_before_revealed_and_ambiguous_texture_stays_ambiguous():
    current, background = scene(), scene()
    current[20:28, 20:28] = 20  # newly occupied region
    background[60:68, 60:68] = 20  # revealed flat region
    current[100:108, 100:108] = 176
    background[100:108, 100:108] = 80  # equal contrast but changed texture/appearance
    candidates = _occupancy_candidates(current, background, scene(), scene(), 200, 200)
    by_x = {c['bbox_working_px'][0]: c for c in candidates}
    assert by_x[20]['occupancy']['delta'] == pytest.approx(108/255)
    assert by_x[60]['occupancy']['delta'] == pytest.approx(-108/255)
    assert by_x[100]['occupancy']['delta'] == pytest.approx(0)
    assert [by_x[x]['evidence_rank'] for x in (20, 100, 60)] == [1, 2, 3]
    assert len(candidates) == 3  # no suppression by occupancy or identity claim


def test_contrast_uses_mean_pixel_absolute_difference_not_absolute_mean():
    image = scene()
    image[20:24, 20:28] = 64
    image[24:28, 20:28] = 192
    assert _rectangle_contrast(image, (20, 20, 8, 8)) == pytest.approx(64/255)


def test_ring_clipping_excludes_rectangle_and_empty_ring_is_explicit():
    image = scene(100)
    image[:8, :8] = 20
    assert _rectangle_contrast(image, (0, 0, 8, 8)) == pytest.approx(80/255)
    assert _rectangle_contrast(image, (0, 0, 200, 200)) is None


def test_unavailable_ring_has_nulls_and_ranks_last(monkeypatch):
    monkeypatch.setitem(RECIPE, 'maximum_area_fraction', 1.)
    current, background = scene(20), scene(100)
    candidates = _occupancy_candidates(current, background, current, current, 200, 200)
    assert len(candidates) == 1
    occupancy = candidates[0]['occupancy']
    assert occupancy == dict(previous_contrast=None, current_contrast=None, next_contrast=None,
                             background_contrast=None, delta=None, ring_available=False)
    assert candidates[0]['evidence_rank'] == 1


def test_equal_delta_uses_signed_magnitude_then_geometry_without_reordering_rows():
    current, background = scene(), scene()
    current[20:28, 80:88] = 152
    background[20:28, 80:88] = 104
    current[60:68, 20:28] = 152
    background[60:68, 20:28] = 104
    # All have zero delta, with larger signed difference in the third region.
    current[100:108, 100:108] = 176
    background[100:108, 100:108] = 80
    candidates = _occupancy_candidates(current, background, scene(), scene(), 200, 200)
    by_xy = {tuple(c['bbox_working_px'][:2]): c for c in candidates}
    assert by_xy[100, 100]['evidence_rank'] == 1
    assert by_xy[20, 60]['evidence_rank'] == 2
    assert by_xy[80, 20]['evidence_rank'] == 3
    assert [c['component_index'] for c in candidates] == [0, 1, 2]


def moving_frames(length=17):
    for i in range(length):
        gray = np.full((540, 720), 128, dtype=np.uint8)
        cv2.circle(gray, (40+20*i, 200), 7, 220 if i % 2 else 20, -1)
        yield i, .01*i + .0001*i*i, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def test_native_clocks_and_all_edge_abstentions_unchanged():
    frames = list(moving_frames())
    default = list(temporal_frames(frames))
    opt = list(temporal_frames(frames, occupancy_context=True))
    assert len(opt) == len(frames)
    for i, (old, new) in enumerate(zip(default, opt, strict=True)):
        assert {k: v for k, v in old.items() if k != 'candidates'} == {
            k: v for k, v in new.items() if k != 'candidates'}
        if 5 <= i < len(frames)-5:
            assert new['available_t'] == frames[i+5][1]
        else:
            assert not new['candidates']
    assert any(c['polarity'] == 'brightening' for row in opt for c in row['candidates'])


def test_disabled_flag_keeps_default_whole_stream_and_output_fields():
    frames = list(moving_frames(31))
    default = list(temporal_frames(frames))
    assert list(temporal_frames(frames, occupancy_context=False)) == default
    for row in default:
        for candidate in row['candidates']:
            assert set(candidate) == {'x_px', 'y_px', 'bbox_px', 'area_px', 'fill',
                                      'mean_signed_darkening'}


def test_opt_in_report_binds_recipe_source_and_retains_baseline_recipe(tmp_path):
    path = tmp_path/'source.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 30., (720, 540))
    assert writer.isOpened()
    for _, _, frame in moving_frames():
        writer.write(frame)
    writer.release()
    report = temporal_report(path, occupancy_context=True)
    assert report['recipe'] == dict(OCCUPANCY_RECIPE)
    assert report['recipe_sha256'] == hashlib.sha256(
        json.dumps(report['recipe'], sort_keys=True).encode()).hexdigest()
    assert report['source']['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report['implementation_sha256']
    assert report['source']['frames_decoded'] == 17
    assert temporal_report(path)['recipe'] == RECIPE
    assert 'ball identity' in report['purpose']
    with pytest.raises(TypeError):
        OCCUPANCY_RECIPE['name'] = 'mutated'
