"""Rejected color components are bounded diagnostics, never observations."""
import json

import numpy as np
import pytest

from juggletrack.detect.seed_track import follow_seed
from tests.test_seed_track import frame, seed


def test_no_color_component_still_records_search_and_threshold_context():
    rows = follow_seed([(0, 0., frame([100])), (1, 1/30, frame([]))], seed())
    diagnostic = rows[-1]['rejected_components']
    assert diagnostic['total'] == 0
    assert diagnostic['examples'] == []
    assert diagnostic['search_box_px'] == [40, 40, 160, 160]
    assert diagnostic['thresholds'] == pytest.approx(dict(
        minimum_area_px=.25*np.pi*24**2/4,
        ordinary_minimum_area_px=.25*np.pi*24**2/4,
        maximum_area_px=2.5*np.pi*24**2/4,
        maximum_side_px=48., maximum_prediction_distance_px=60.))
    assert 'center_px' not in rows[-1]
    assert rows[-1]['candidates'] == []
    json.dumps(rows, allow_nan=False)


def test_merged_color_component_explains_every_failing_size_and_edge_gate():
    image = frame([])
    image[40:160, 40:160] = [80, 110, 85]
    row = follow_seed([(0, 0., frame([100])), (1, 1/30, image)], seed())[-1]
    example = row['rejected_components']['examples'][0]
    assert example['box_px'] == [40, 40, 160, 160]
    assert example['center_px'] == [99.5, 99.5]
    assert example['area_px'] == 120**2
    assert example['touches_search_edges'] == ['left', 'top', 'right', 'bottom']
    assert example['reasons'] == ['touches_search_edge', 'area_above_maximum',
                                  'side_above_maximum']
    assert 'center_px' not in row


def test_distance_and_small_area_rejections_are_independent():
    image = frame([])
    image[43:47, 43:47] = [80, 110, 85]
    row = follow_seed([(0, 0., frame([100])), (1, 1/30, image)], seed())[-1]
    example = row['rejected_components']['examples'][0]
    assert example['box_px'] == [43, 43, 47, 47]
    assert example['area_px'] == 16
    assert example['touches_search_edges'] == []
    assert example['reasons'] == ['area_below_minimum',
                                  'prediction_distance_above_maximum']


def test_diagnostics_are_stop_only_and_preserve_ordinary_rows():
    rows = follow_seed([(0, 0., frame([100])), (1, 1/30, frame([110])),
                        (2, 2/30, frame([140]))], seed())
    assert ['rejected_components' in row for row in rows] == [False, False, True]
    assert rows[1]['center_px'] == pytest.approx([110, 100])
    assert rows[-1]['rejected_components']['examples'][0]['touches_search_edges'] == ['right']
    ambiguous = follow_seed([(0, 0., frame([100])), (1, 1/30, frame([80, 120]))], seed())
    assert 'rejected_components' not in ambiguous[-1]


def test_thousands_of_rejections_keep_nearest_and_largest_deterministically(monkeypatch):
    import cv2

    # Synthetic CC output isolates the retention policy from mask morphology.
    # All components fail the active minimum; largest is deliberately far away.
    stats = np.array([[0, 0, 120, 120, 0]] +
                     [[1+i % 110, 1+i // 110, 3, 3, 9] for i in range(3000)] +
                     [[100, 100, 10, 10, 100]], dtype=np.int32)
    centers = np.column_stack((stats[:, 0]+stats[:, 2]/2,
                               stats[:, 1]+stats[:, 3]/2))

    def run(order):
        monkeypatch.setattr(cv2, 'connectedComponentsWithStats',
                            lambda _: (len(stats), None, stats[order], centers[order]))
        return follow_seed([(0, 0., frame([100])), (1, 1/30, frame([]))], seed())[-1]

    normal = run(np.arange(len(stats)))
    reverse = run(np.r_[0, np.arange(len(stats)-1, 0, -1)])
    assert normal == reverse
    diagnostic = normal['rejected_components']
    assert diagnostic['total'] == 3001
    assert len(diagnostic['examples']) == 3
    nearest = 1+int(np.argmin(np.linalg.norm(centers[1:]+40-[100, 100], axis=1)))
    assert diagnostic['examples'][0]['center_px'] == (centers[nearest]+40).tolist()
    assert diagnostic['examples'][1]['area_px'] == 100
    assert diagnostic['examples'][1]['box_px'] == [140, 140, 150, 150]
    assert len(json.dumps(diagnostic)) < 2000


@pytest.mark.parametrize('adapt_area', [False, True])
def test_rejection_thresholds_use_actual_active_history_floor(adapt_area):
    from tests.test_seed_track_area_history import established, track

    rows = track(established()+[[(100, 7)]], adapt_area=adapt_area)
    threshold = rows[-1]['rejected_components']['thresholds']
    ordinary_minimum = .25*np.pi*40**2/4
    expected = .5*rows[1]['candidates'][0]['area_px'] if adapt_area else ordinary_minimum
    assert threshold['minimum_area_px'] == pytest.approx(expected)
    assert threshold['ordinary_minimum_area_px'] == pytest.approx(ordinary_minimum)
    assert rows[-1]['rejected_components']['examples'][0]['reasons'] == ['area_below_minimum']
    assert 'center_px' not in rows[-1]


def test_exhausted_history_budget_reports_restored_ordinary_floor():
    from tests.test_seed_track_area_history import established, track

    rows = track(established()+[[(100, 9)], [(100, 9)], [(100, 9)]])
    assert rows[-1]['status'] == 'abstained_no_pixel_component'
    threshold = rows[-1]['rejected_components']['thresholds']
    assert threshold['minimum_area_px'] == threshold['ordinary_minimum_area_px']


@pytest.mark.parametrize('x', [60, 140])
def test_search_outside_native_frame_is_null_not_an_inverted_box(x):
    rows = follow_seed([(0, 0., frame([100])), (1, .01, frame([x])),
                        (2, .09, frame([]))], seed())
    assert [row['status'] for row in rows] == ['seed', 'observed',
                                             'abstained_no_pixel_component']
    diagnostic = rows[-1]['rejected_components']
    assert diagnostic['search_box_px'] is None
    assert diagnostic['total'] == 0
    assert diagnostic['examples'] == []
    assert 'center_px' not in rows[-1]
    json.dumps(rows, allow_nan=False)


def test_successful_and_ambiguous_rows_do_not_select_diagnostic_examples(monkeypatch):
    from juggletrack.detect import seed_track

    def unexpected(*args):
        raise AssertionError('diagnostic selection ran before no-candidate stop')

    monkeypatch.setattr(seed_track, '_rejected_examples', unexpected)
    for xs, status in [([110], 'observed'), ([80, 120], 'abstained_ambiguous_components')]:
        rows = follow_seed([(0, 0., frame([100])), (1, 1/30, frame(xs))], seed())
        assert rows[-1]['status'] == status
