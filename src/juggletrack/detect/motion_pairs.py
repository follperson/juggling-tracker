"""Source-blind, review-only pair and single seeds from temporal components."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


PAIR_RECIPE = {
    "name": "adjacent-shared-motion-fragment-pair-v1",
    "gap_diameter_max": 1.0,
    "separation_diameter_max": 2.5,
    "area_ratio_max": 4.0,
    "union_aspect": [0.4, 2.5],
    "motion_diameter_max": 2.0,
    "relative_vector_scale_max": 0.5,
    "shared_motion_scale_min": 0.1,
    "center": "area-weighted",
    "rank": (
        "motion disagreement/scale + relative vector disagreement/scale + "
        "gap/scale + abs(log(area ratio))/4; stronger weighted darkening; geometry"
    ),
    "single_baseline": (
        "eligible nearest previous component; strongest darkening then "
        "smallest normalized displacement then geometry"
    ),
    "availability": "consecutive REVIEW_ONLY rows with finite increasing source clocks",
}


def _point(component: Mapping) -> tuple[float, float]:
    return float(component["x_px"]), float(component["y_px"])


def _subtract(left: tuple[float, float], right: tuple[float, float]) -> tuple[float, float]:
    return left[0] - right[0], left[1] - right[1]


def _distance(vector: tuple[float, float]) -> float:
    return math.hypot(vector[0], vector[1])


def _diameter(component: Mapping) -> float:
    return 2.0 * math.sqrt(float(component["area_px"]) / math.pi)


def _valid(component: Mapping) -> bool:
    try:
        x, y = _point(component)
        bbox = [float(value) for value in component["bbox_px"]]
        area = float(component["area_px"])
        darkening = float(component["mean_signed_darkening"])
        return (
            math.isfinite(x)
            and math.isfinite(y)
            and len(bbox) == 4
            and all(math.isfinite(value) for value in bbox)
            and math.isfinite(area)
            and math.isfinite(darkening)
            and area > 0.0
            and bbox[2] > 0.0
            and bbox[3] > 0.0
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def _union_bbox(left: Mapping, right: Mapping) -> list[float]:
    x, y, width, height = map(float, left["bbox_px"])
    u, v, other_width, other_height = map(float, right["bbox_px"])
    x0, y0 = min(x, u), min(y, v)
    return [
        x0,
        y0,
        max(x + width, u + other_width) - x0,
        max(y + height, v + other_height) - y0,
    ]


def _gap(left: Mapping, right: Mapping) -> float:
    x, y, width, height = map(float, left["bbox_px"])
    u, v, other_width, other_height = map(float, right["bbox_px"])
    dx = max(x - u - other_width, u - x - width, 0.0)
    dy = max(y - v - other_height, v - y - height, 0.0)
    return math.hypot(dx, dy)


def _available_pair(previous: Mapping, current: Mapping) -> bool:
    """Return whether two adjacent rows have complete, increasing clocks."""
    try:
        previous_frame = previous["frame"]
        current_frame = current["frame"]
        if (
            type(previous_frame) is not int
            or type(current_frame) is not int
            or previous_frame < 0
            or current_frame < 0
        ):
            return False
        previous_observed = float(previous["observed_t"])
        current_observed = float(current["observed_t"])
        previous_available = float(previous["available_t"])
        current_available = float(current["available_t"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    clocks = (previous_observed, current_observed, previous_available, current_available)
    return (
        previous.get("status") == "REVIEW_ONLY"
        and current.get("status") == "REVIEW_ONLY"
        and current_frame == previous_frame + 1
        and all(math.isfinite(clock) for clock in clocks)
        and previous_available >= previous_observed
        and current_available >= current_observed
        and current_observed > previous_observed
        and current_available > previous_available
    )


def ranked_motion_seeds(previous: Mapping, row: Mapping) -> dict[str, list[dict]]:
    """Rank plausible moving singles and shared-motion component pairs.

    Inputs are adjacent rows from ``temporal_frames``. Results are proposals
    for source review only; they do not assign object identity or create a
    detector stream. Ineligible rows return two empty lists.
    """
    empty = {"fragment_pairs": [], "moving_singles": []}
    if not _available_pair(previous, row):
        return empty

    current_components = row.get("candidates", [])
    previous_components = previous.get("candidates", [])
    if not isinstance(current_components, Sequence) or not isinstance(previous_components, Sequence):
        return empty

    # Compute eligible previous observations once per current component. Keep
    # only the per-component list; no cartesian product of all prior pairs is
    # materialized, and geometric pair gates run before prior-pair comparison.
    previous_features = []
    for previous_index, prior in enumerate(previous_components):
        if isinstance(prior, Mapping) and _valid(prior):
            previous_features.append((
                previous_index,
                prior,
                _point(prior),
                _diameter(prior),
            ))
    previous_features_by_index = {feature[0]: feature for feature in previous_features}

    matches: dict[int, list[tuple[int, tuple[float, float], float]]] = {}
    current_features: dict[int, tuple[tuple[float, float], float]] = {}
    singles: list[dict] = []
    for current_index, component in enumerate(current_components):
        if not isinstance(component, Mapping) or not _valid(component):
            continue
        current_point = _point(component)
        current_diameter = _diameter(component)
        current_features[current_index] = (current_point, current_diameter)
        eligible: list[tuple[int, tuple[float, float], float]] = []
        for previous_index, _, previous_point, previous_diameter in previous_features:
            scale = max(current_diameter, previous_diameter)
            vector = _subtract(current_point, previous_point)
            displacement = _distance(vector)
            if 0.1 * scale <= displacement <= PAIR_RECIPE["motion_diameter_max"] * scale:
                eligible.append((previous_index, vector, displacement / scale))
        if not eligible:
            continue
        matches[current_index] = eligible
        nearest = min(eligible, key=lambda item: (item[2], item[0]))
        singles.append({
            "x_px": component["x_px"],
            "y_px": component["y_px"],
            "bbox_px": list(component["bbox_px"]),
            "component_indices": [current_index],
            "previous_component_indices": [nearest[0]],
            "score": [-float(component["mean_signed_darkening"]), nearest[2]],
        })

    pairs: list[dict] = []
    # Candidate order matches the frozen rule's combinations(matches, 2).
    matched_indices = sorted(matches)
    for offset, first_index in enumerate(matched_indices):
        first = current_components[first_index]
        for second_index in matched_indices[offset + 1:]:
            second = current_components[second_index]
            first_point, first_diameter = current_features[first_index]
            second_point, second_diameter = current_features[second_index]
            scale = max(first_diameter, second_diameter)
            separation = _distance(_subtract(second_point, first_point))
            gap = _gap(first, second)
            area_first = float(first["area_px"])
            area_second = float(second["area_px"])
            ratio = max(area_first, area_second) / min(area_first, area_second)
            bbox = _union_bbox(first, second)
            if (
                gap > scale * PAIR_RECIPE["gap_diameter_max"]
                or separation > scale * PAIR_RECIPE["separation_diameter_max"]
                or ratio > PAIR_RECIPE["area_ratio_max"]
                or not PAIR_RECIPE["union_aspect"][0] <= bbox[2] / bbox[3] <= PAIR_RECIPE["union_aspect"][1]
            ):
                continue

            best: tuple[float, int, int] | None = None
            current_vector = _subtract(second_point, first_point)
            for first_previous, first_motion, _ in matches[first_index]:
                for second_previous, second_motion, _ in matches[second_index]:
                    if first_previous == second_previous:
                        continue
                    motion_disagreement = _distance(_subtract(first_motion, second_motion))
                    shared_motion = _distance((
                        (first_motion[0] + second_motion[0]) / 2.0,
                        (first_motion[1] + second_motion[1]) / 2.0,
                    ))
                    previous_vector = _subtract(
                        previous_features_by_index[second_previous][2],
                        previous_features_by_index[first_previous][2],
                    )
                    relative_disagreement = _distance(_subtract(current_vector, previous_vector))
                    if (
                        relative_disagreement > PAIR_RECIPE["relative_vector_scale_max"] * scale
                        or shared_motion < PAIR_RECIPE["shared_motion_scale_min"] * scale
                    ):
                        continue
                    score = (
                        motion_disagreement / scale
                        + relative_disagreement / scale
                        + gap / scale
                        + abs(math.log(ratio)) / 4.0
                    )
                    option = (score, first_previous, second_previous)
                    if best is None or option < best:
                        best = option
            if best is None:
                continue

            score, first_previous, second_previous = best
            area = area_first + area_second
            center_x = (
                float(first["x_px"]) * area_first + float(second["x_px"]) * area_second
            ) / area
            center_y = (
                float(first["y_px"]) * area_first + float(second["y_px"]) * area_second
            ) / area
            darkening = (
                float(first["mean_signed_darkening"]) * area_first
                + float(second["mean_signed_darkening"]) * area_second
            ) / area
            pairs.append({
                "x_px": center_x,
                "y_px": center_y,
                "bbox_px": bbox,
                "component_indices": [first_index, second_index],
                "previous_component_indices": [first_previous, second_previous],
                "score": score,
                "weighted_darkening": darkening,
            })

    pairs.sort(key=lambda candidate: (
        candidate["score"],
        -candidate["weighted_darkening"],
        candidate["x_px"],
        candidate["y_px"],
        candidate["component_indices"],
    ))
    singles.sort(key=lambda candidate: (
        candidate["score"],
        candidate["x_px"],
        candidate["y_px"],
        candidate["component_indices"],
    ))
    for rank, candidate in enumerate(pairs, 1):
        candidate["rank"] = rank
    for rank, candidate in enumerate(singles, 1):
        candidate["rank"] = rank
    return {"fragment_pairs": pairs, "moving_singles": singles}
