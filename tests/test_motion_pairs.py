import math

import pytest

from juggletrack.detect.motion_pairs import PAIR_RECIPE, ranked_motion_seeds


def component(x, y, *, area=100.0, darkening=80.0, bbox=None):
    return {
        "x_px": float(x),
        "y_px": float(y),
        "bbox_px": bbox or [x - 5.0, y - 5.0, 10.0, 10.0],
        "area_px": float(area),
        "mean_signed_darkening": float(darkening),
    }


def row(frame, candidates, *, observed=None, available=None, status="REVIEW_ONLY"):
    observed = frame / 30.0 if observed is None else observed
    available = observed + 5.0 / 30.0 if available is None else available
    return {
        "frame": frame,
        "observed_t": observed,
        "available_t": available,
        "status": status,
        "candidates": candidates,
    }


def test_recipe_is_explicit_and_output_is_review_seed_only():
    assert PAIR_RECIPE["name"] == "adjacent-shared-motion-fragment-pair-v1"
    assert PAIR_RECIPE["center"] == "area-weighted"
    assert "review" in PAIR_RECIPE["availability"].lower()
    result = ranked_motion_seeds(
        row(4, [component(20, 20)]), row(5, [component(22, 20)])
    )
    assert set(result) == {"fragment_pairs", "moving_singles"}
    assert result["moving_singles"][0]["rank"] == 1


@pytest.mark.parametrize(
    "previous,current",
    [
        (row(4, [component(20, 20)]), row(6, [component(22, 20)])),
        (row(4, [component(20, 20)], status="ABSTAIN_MISSING_PAST_CONTEXT"),
         row(5, [component(22, 20)])),
        (row(4, [component(20, 20)]),
         row(5, [component(22, 20)], status="ABSTAIN_MISSING_FUTURE_CONTEXT")),
        (row(4, [component(20, 20)], available=1.0),
         row(5, [component(22, 20)], available=1.0)),
        (row(4, [component(20, 20)], observed=1.0, available=0.9),
         row(5, [component(22, 20)], observed=1.1, available=1.2)),
        (row(4, [component(20, 20)], observed=1.0),
         row(5, [component(22, 20)], observed=1.0)),
        (row(4, [component(20, 20)]),
         row(5.5, [component(22, 20)])),
        (row(4, [component(20, 20)]),
         row(5, [component(22, 20)], available=math.inf)),
    ],
)
def test_nonadjacent_or_incomplete_rows_abstain(previous, current):
    assert ranked_motion_seeds(previous, current) == {
        "fragment_pairs": [],
        "moving_singles": [],
    }


def test_fragmented_single_is_ranked_as_shared_motion_pair():
    previous = row(10, [
        component(100, 100, area=100, darkening=70),
        component(120, 100, area=100, darkening=90),
    ])
    current = row(11, [
        component(103, 100, area=110, darkening=80, bbox=[98, 93, 10, 14]),
        component(123, 100, area=90, darkening=100, bbox=[118, 93, 10, 14]),
    ])

    result = ranked_motion_seeds(previous, current)
    pair = result["fragment_pairs"][0]
    assert pair["component_indices"] == [0, 1]
    assert pair["previous_component_indices"] == [0, 1]
    assert pair["bbox_px"] == [98.0, 93.0, 30.0, 14.0]
    assert pair["x_px"] == pytest.approx((103 * 110 + 123 * 90) / 200)
    assert pair["weighted_darkening"] == pytest.approx((80 * 110 + 100 * 90) / 200)
    diameter = 2 * math.sqrt(110 / math.pi)
    expected_score = 10 / diameter + abs(math.log(110 / 90)) / 4
    assert pair["score"] == pytest.approx(expected_score)


def test_two_separate_comoving_props_remain_independent_singles():
    # The two props share motion, but their gap is far larger than either
    # component's diameter. Shared velocity alone cannot form a pair seed.
    previous = row(20, [component(100, 100), component(250, 100)])
    current = row(21, [component(102, 100), component(252, 100)])

    result = ranked_motion_seeds(previous, current)
    assert result["fragment_pairs"] == []
    assert [seed["component_indices"] for seed in result["moving_singles"]] == [[0], [1]]
    assert [seed["previous_component_indices"] for seed in result["moving_singles"]] == [[0], [1]]


def test_pair_rejects_shared_motion_when_relative_spacing_changes():
    previous = row(30, [
        component(100, 100, bbox=[90, 95, 20, 10]),
        component(120, 100, bbox=[110, 95, 20, 10]),
    ])
    current = row(31, [
        component(103, 100, bbox=[93, 95, 20, 10]),
        component(129, 100, bbox=[119, 95, 20, 10]),
    ])
    result = ranked_motion_seeds(previous, current)
    assert result["fragment_pairs"] == []
    assert len(result["moving_singles"]) == 2


def test_invalid_component_is_ignored_without_poisoning_other_candidates():
    previous = row(40, [component(100, 100)])
    current = row(41, [
        component(float("nan"), 100),
        component(102, 100),
    ])
    result = ranked_motion_seeds(previous, current)
    assert result["fragment_pairs"] == []
    assert [seed["component_indices"] for seed in result["moving_singles"]] == [[1]]
