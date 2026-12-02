"""Bounded causal size adaptation may rescue pixels, never invent continuation."""
import numpy as np
import pytest

from juggletrack.detect.seed_track import follow_seed
from juggletrack.types import Detection


def image(*props):
    frame = np.full((200, 300, 3), 245, np.uint8)
    yy, xx = np.ogrid[:200, :300]
    for x, radius in props:
        frame[(xx-x)**2+(yy-100)**2 <= radius**2] = [80, 110, 85]
    return frame


def track(prop_frames, *, adapt_area=True):
    seed = Detection(frame_idx=0, t=0., x=100/300, y=.5, w=40/300, h=40/200)
    return follow_seed([(i, i/30, image(*props)) for i, props in enumerate(prop_frames)],
                       seed, adapt_area=adapt_area)


def established():
    return [[(100, 12)]]*4  # Seed plus three measured ordinary observations.


def test_true_shrinking_component_gets_only_two_history_observations():
    rows = track(established()+[[(100, 10)], [(100, 9)], [(100, 9)], [(100, 12)]])
    assert [row['status'] for row in rows] == ['seed']+['observed']*5+[
        'abstained_no_pixel_component']
    for row in rows[4:6]:
        assert row['area_gate'] == 'causal_history_fallback'
        assert row['center_px'] == pytest.approx([100, 100])
        assert row['minimum_area_px'] == pytest.approx(rows[1]['candidates'][0]['area_px']/2)
    assert 'center_px' not in rows[-1]


def test_fixed_area_stops_at_the_first_smaller_component():
    rows = track(established()+[[(100, 9)]], adapt_area=False)
    assert [row['status'] for row in rows] == ['seed']+['observed']*3+['abstained_no_pixel_component']


@pytest.mark.parametrize('ordinary_count', [0, 1, 2])
def test_insufficient_component_history_preserves_original_abstention(ordinary_count):
    rows = track([[(100, 12)]]*(ordinary_count+1)+[[(100, 10)]])
    assert rows[-1]['status'] == 'abstained_no_pixel_component'


def test_disappearing_component_never_reappears_after_established_history():
    rows = track(established()+[[], [(100, 10)]])
    assert len(rows) == 5
    assert rows[-1]['status'] == 'abstained_no_pixel_component'
    assert 'center_px' not in rows[-1]


def test_small_fragment_does_not_ratchet_history_downward():
    rows = track(established()+[[(100, 9)], [(100, 7)], [(100, 12)]])
    assert rows[4]['status'] == 'observed'
    assert rows[-1]['status'] == 'abstained_no_pixel_component'
    assert len(rows) == 6


def test_close_competing_shrunken_components_abstain():
    rows = track(established()+[[(86, 9), (114, 9)]])
    assert len(rows[-1]['candidates']) == 2
    assert rows[-1]['status'] == 'abstained_ambiguous_components'
    assert 'center_px' not in rows[-1]


def test_smaller_component_cannot_replace_original_valid_first_choice():
    rows = track(established()+[[(100, 9), (125, 12)]])
    assert rows[-1]['status'] == 'observed'
    assert rows[-1]['center_px'] == pytest.approx([125, 100])
    assert len(rows[-1]['candidates']) == 1
    assert 'area_gate' not in rows[-1]


def test_original_ambiguity_still_abstains_after_history():
    rows = track(established()+[[(85, 12), (115, 12)]])
    assert rows[-1]['status'] == 'abstained_ambiguous_components'


def test_fallback_budget_does_not_reset_after_ordinary_observation():
    rows = track(established()+[[(100, 9)], [(100, 12)], [(100, 9)],
                                [(100, 12)], [(100, 9)]])
    assert rows[4]['area_gate'] == rows[6]['area_gate'] == 'causal_history_fallback'
    assert rows[-1]['status'] == 'abstained_no_pixel_component'


def test_stable_legacy_observations_keep_default_row_shape_and_values():
    rows = track([[(100, 12)]]*9)
    assert [row['status'] for row in rows] == ['seed']+['observed']*8
    for row in rows[1:]:
        assert 'area_gate' not in row
        assert 'minimum_area_px' not in row
        assert row['center_px'] == pytest.approx([100, 100])
        assert len(row['candidates']) == 1
