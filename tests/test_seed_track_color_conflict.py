"""Opt-in identity ambiguity uses actual opened labels, never bounding boxes."""
import cv2
import numpy as np
import pytest

from juggletrack.detect.seed_track import _color_conflict, _component_gates, follow_seed
from tests.test_seed_track import frame, seed


def conflict_frame(hole=False):
    image = frame([])
    cv2.circle(image, (100, 100), 30, (80, 110, 85), -1)
    if hole:
        cv2.circle(image, (100, 100), 12, (245, 245, 245), -1)
    cv2.circle(image, (147, 100), 9, (80, 110, 85), -1)
    return image


@pytest.mark.parametrize('adapt', [False, True])
@pytest.mark.parametrize('preview', [False, True])
def test_disconnected_genuine_candidate_is_not_assigned_across_rejected_target(adapt, preview):
    frames = [(0, 0., frame([100])), (1, 1/30, conflict_frame()), (2, 2/30, frame([147]))]
    plain = follow_seed(frames, seed(), adapt_area=adapt, separate_background=preview)
    guarded = follow_seed(frames, seed(), adapt_area=adapt, separate_background=preview,
                          stop_on_color_conflict=True)
    assert plain[1]['status'] == 'observed'
    assert plain[1]['center_px'] == pytest.approx([147, 100])
    assert len(guarded) == 2
    assert guarded[0] == plain[0]
    assert guarded[1]['status'] == 'abstained_ambiguous_components'
    assert guarded[1]['candidates'] == plain[1]['candidates']
    assert 'center_px' not in guarded[1] and 'foreground_preview' not in guarded[1]
    assert guarded[1]['color_conflict'] == dict(
        prediction_pixel_px=[100, 100], rejected_box_px=[71, 71, 130, 130],
        reasons=['area_above_maximum', 'side_above_maximum'])
    assert all('color_conflict' not in r for r in plain)


@pytest.mark.parametrize('adapt', [False, True])
def test_component_box_containment_does_not_replace_actual_background_label(adapt):
    frames = [(0, 0., frame([100])), (1, 1/30, conflict_frame(hole=True))]
    assert follow_seed(frames, seed(), adapt_area=adapt, stop_on_color_conflict=True) == follow_seed(
        frames, seed(), adapt_area=adapt)


def opened_components(mask, predicted, *, radius=100, minimum=10, maximum=400):
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    _, _, _, failed = _component_gates(stats[1:], centers[1:], np.array(predicted),
                                      (0, 0), mask.shape[::-1], minimum, maximum, 60, radius)
    return labels, stats[1:], failed


@pytest.mark.parametrize('predicted', [(-1, 50), (100, 50), (50, -1), (50, 100)])
def test_prediction_outside_valid_search_is_not_clipped(predicted):
    labels, stats, failed = opened_components(np.ones((100, 100), np.uint8), predicted)
    assert _color_conflict(labels, stats, failed, np.array(predicted), (0, 0)) is None


def test_distance_failure_alongside_extent_does_not_trigger():
    mask = np.zeros((100, 150), np.uint8)
    mask[40:50, 40:120] = 1
    cv2.circle(mask, (38, 63), 5, 1, -1)
    labels, stats, failed = opened_components(mask, (41, 41), radius=25)
    rejected = int(labels[41, 41])-1
    winner = int(labels[63, 38])-1
    assert failed[rejected, 2] and failed[rejected, 4]
    assert not failed[winner].any()
    assert _color_conflict(labels, stats, failed, np.array([41, 41]), (0, 0)) is None


def test_selected_label_and_unrejected_different_label_do_not_trigger():
    mask = np.zeros((100, 150), np.uint8)
    cv2.circle(mask, (40, 40), 8, 1, -1)
    cv2.circle(mask, (65, 40), 8, 1, -1)
    labels, stats, failed = opened_components(mask, (40, 40))
    assert not failed.any()
    # Whether either viable component wins, the sampled accepted label cannot conflict.
    assert _color_conflict(labels, stats, failed, np.array([40, 40]), (0, 0)) is None


@pytest.mark.parametrize('edge,minimum', [(True, 10), (False, 20)])
def test_edge_and_small_area_reasons_use_existing_actual_gates(edge, minimum):
    mask = np.zeros((100, 150), np.uint8)
    x = 0 if edge else 40
    mask[40:43, x:x+3] = 1
    cv2.circle(mask, (65, 40), 8, 1, -1)
    predicted = np.array([x+1, 41])
    labels, stats, failed = opened_components(mask, predicted, minimum=minimum)
    diagnostic = _color_conflict(labels, stats, failed, predicted, (0, 0))
    assert diagnostic is not None
    assert ('touches_search_edge' in diagnostic['reasons']) == edge
    assert 'area_below_minimum' in diagnostic['reasons']


def test_source_overlay_conflict_is_bounded_and_stop_only():
    from juggletrack.data.review import _color_conflict_overlay
    good = dict(prediction_pixel_px=[100, 100], rejected_box_px=[71, 71, 130, 130],
                reasons=['area_above_maximum'])
    assert _color_conflict_overlay(good, 300, 200) == good
    for value in [dict(good, prediction_pixel_px=[-1, 100]),
                  dict(good, rejected_box_px=[71, 71, 301, 130]),
                  dict(good, reasons=['prediction_distance_above_maximum'])]:
        with pytest.raises(ValueError):
            _color_conflict_overlay(value, 300, 200)


@pytest.mark.parametrize('adapt', [False, True])
@pytest.mark.parametrize('drawn', [False, True])
def test_public_inspector_threads_both_seed_routes(tmp_path, monkeypatch, adapt, drawn):
    import json
    from juggletrack.detect.seed_track import inspect_seed_track
    from juggletrack.pipeline import source_binding
    from tests.test_source_region_track import fixture
    video, region, _ = fixture(tmp_path, monkeypatch, decoded=[
        (0, -1., frame([])), (1, -1., frame([100])), (2, -1., conflict_frame())])
    if drawn:
        options = dict(region=region)
    else:
        detections = tmp_path / 'detections.jsonl'
        detections.write_text(json.dumps(seed().model_copy(update=dict(frame_idx=1, t=.04)).model_dump())+'\n')
        monkeypatch.setattr(source_binding, 'check_detector_source', lambda *a, **kw: 'verified_detector_source')
        options = dict(detections=detections, seed_row=0)
    report = inspect_seed_track(video, **options, adapt_area=adapt, stop_on_color_conflict=True)
    assert report['method'].endswith('_stop_on_color_conflict')
    assert report['frames'][-1]['status'] == 'abstained_ambiguous_components'
    assert report['frames'][-1]['color_conflict']['prediction_pixel_px'] == [100, 100]
