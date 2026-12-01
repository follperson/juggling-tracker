"""Cross-profile suppression is opt-in and follows enrolled source-pixel size."""
import pytest

from juggletrack.detect.registered import (
    _Candidate, _confirmed_detections, _merge_profile_candidates as merge_candidates,
    registered_proposals,
)
from juggletrack.types import Detection
from tests.test_registered import enrollment, stream


def _merge_profile_candidates(rows, width, height, fraction):
    return merge_candidates(rows, width, height, fraction, {(0, 1), (1, 0)})


def candidate(x, profile, *, y=.5, w=.04, h=.06, radius=10, confirmed=True):
    return _Candidate(Detection(frame_idx=0, t=0., x=x, y=y, w=w, h=h),
                      radius, True, profile, confirmed)


def test_fragmented_profiles_merge_without_a_high_box_overlap():
    whole = candidate(.5, 0)
    fragment = candidate(.51, 1, w=.01, h=.02)
    rows = [whole, fragment]
    assert len(list(_confirmed_detections(rows))) == 2
    assert _merge_profile_candidates(rows, 640, 480, .75) == [whole.detection]
    assert _merge_profile_candidates(rows[::-1], 640, 480, .75) == [whole.detection]


def test_same_profile_and_separate_props_survive_and_unconfirmed_cannot_suppress():
    rows = [candidate(.3, 0), candidate(.31, 0, w=.01),
            candidate(.6, 1), candidate(.3, 2, w=.2, confirmed=False)]
    assert len(_merge_profile_candidates(rows, 640, 480, .75)) == 3


def test_distance_uses_source_pixels_in_both_axes_and_smaller_radius():
    a = candidate(.5, 0)
    b = candidate(.5, 1, y=.51, h=.01)
    assert len(_merge_profile_candidates([a, b], 1600, 400, .75)) == 1
    assert len(_merge_profile_candidates([a, b], 400, 1600, .75)) == 2
    b.radius = 2
    assert len(_merge_profile_candidates([a, b], 1600, 400, .75)) == 2


def test_default_and_explicit_zero_preserve_original_stream():
    frames = stream([60, 68, 76, 84, 92, 100])
    profile = enrollment()
    assert list(registered_proposals(frames, [profile])) == list(
        registered_proposals(frames, [profile], profile_merge_fraction=0.0))
    assert list(registered_proposals(frames, [profile], profile_merge_fraction=.75)) == list(
        registered_proposals(frames, [profile]))


@pytest.mark.parametrize('bad', [-1, 1.1, float('nan'), float('inf'), True, '0.75'])
def test_invalid_fraction_fails_before_consuming_frames(bad):
    def frames():
        raise AssertionError('must validate before decoding')
        yield
    with pytest.raises(ValueError, match='profile_merge_fraction'):
        list(registered_proposals(frames(), [enrollment()], profile_merge_fraction=bad))


def test_disjoint_hue_profiles_preserve_identical_output():
    profile = enrollment()
    other = profile.model_copy(update={'hue': (profile.hue+60) % 180})
    frames = stream([60, 68, 76, 84, 92, 100])
    baseline = list(registered_proposals(frames, [profile, other]))
    assert baseline == list(registered_proposals(
        frames, [profile, other], profile_merge_fraction=.75))


def test_disjoint_profile_pair_cannot_merge_close_candidates():
    rows = [candidate(.5, 0), candidate(.51, 1, w=.01)]
    assert len(merge_candidates(rows, 640, 480, .75, set())) == 2


def test_unrelated_overlap_configuration_cannot_change_legacy_representatives():
    # Profiles 0 and 1 overlap in enrollment, but profile 2 is disjoint. Its
    # larger rightward duplicate must not replace the legacy leftmost witness.
    left = candidate(.5, 2, w=.04, h=.06)
    larger = candidate(.5005, 2, w=.041, h=.061)
    unrelated = candidate(.2, 0)
    rows = [larger, left, unrelated]
    expected = list(_confirmed_detections(rows))
    assert merge_candidates(rows, 640, 480, .75, {(0, 1), (1, 0)}) == expected
    assert left.detection in expected and larger.detection not in expected
