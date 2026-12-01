"""Pure grouping preserves source-frame quorum and circular hue semantics."""
import pytest

from juggletrack.data import color_palette as palette
from juggletrack.detect.registered import BallProfile


def profile(hue):
    return BallProfile(hue=float(hue), saturation_min=80., value_min=50., radius_fraction=.05)


def test_wraparound_split_matches_supported_distinct_frame_groups():
    profiles, groups = palette.build_palette([(i, profile(h)) for i, h in enumerate([178, 179, 0, 5, 6, 7])])
    assert [p.hue for p in profiles] == pytest.approx([179., 6.])
    assert [p.hue_halfwidth for p in profiles] == [4., 4.]
    assert groups == [[0, 1, 2], [3, 4, 5]]
    assert all(len(g) >= 3 for g in groups)


def test_one_supported_mode_when_split_not_supported():
    profiles, groups = palette.build_palette([(i, profile(h)) for i, h in enumerate([1, 2, 3, 4, 5, 6])])
    assert len(profiles) == 1 and groups == [list(range(6))]
    assert profiles[0].hue == pytest.approx(3.5)
    profiles, groups = palette.build_palette([(i, profile(h)) for i, h in enumerate([178, 179, 0, 4, 5])])
    assert len(profiles) == 1 and len(groups[0]) == 5
    with pytest.raises(ValueError, match='three distinct'):
        palette.build_palette([(0, profile(1)), (1, profile(2))])


def test_unsupported_broad_group_is_rejected_instead_of_clipped():
    with pytest.raises(ValueError, match='sufficiently narrow'):
        palette.build_palette([(i, profile(h)) for i, h in enumerate([0, 40, 80])])



def test_already_sampled_floors_are_not_boosted_again():
    samples = [(i, profile(h)) for i, h in enumerate([175, 178, 179, 4, 5, 9])]
    profiles, groups = palette.build_palette(samples)
    assert len(groups) == 2
    assert [p.saturation_min for p in profiles] == [80., 80.]
    assert [p.radius_fraction for p in profiles] == [.05, .05]


def test_frame_quorum_cannot_be_fabricated_by_duplicate_samples_or_split_sharing():
    with pytest.raises(ValueError, match='three distinct'):
        palette.build_palette([(0, profile(1))] * 6)
    # The same three frames witness both appearances: they cannot support two
    # independently frame-supported exports. A narrow combined mode is allowed.
    samples = [(i, profile(h)) for h in [178, 6] for i in range(3)]
    profiles, groups = palette.build_palette(samples)
    assert len(profiles) == 1 and len(groups[0]) == 6
    for group in groups:
        assert len({samples[i][0] for i in group}) >= 3


def test_antipodal_and_near_antipodal_hues_fail_explicitly():
    for hues in [[0, 0, 0, 90, 90, 90], [0, 1, 179, 89, 90, 91]]:
        with pytest.raises(ValueError, match='near-antipodal'):
            palette.build_palette([(i, profile(h)) for i, h in enumerate(hues)])
