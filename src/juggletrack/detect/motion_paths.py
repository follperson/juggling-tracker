"""Frozen source-blind five-row motion hypotheses; never object identities.

Positions and errors are native display pixels. Camera estimates describe image
content displacement in working pixels, scaled independently on each axis here.
No frame-index/FPS clock or field labels enter the fit.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

RECIPE = {
    "name": "five-frame-motion-v1", "row_cap": 32, "beam_cap": 256,
    "path_cap": 100, "maximum_speed_diameters_s": 120.,
    "maximum_area_ratio": 4., "maximum_rms_diameters": .75,
    "minimum_fitted_extent_diameters": .5,
    "camera_response_min": .2, "camera_texture_std_min": 3.,
    "camera_shift_short_side_max": .1,
}


def camera_step(previous_working_gray: np.ndarray, current_working_gray: np.ndarray) -> dict:
    """Hanning-window phase correlation; positive dx/dy moves content right/down.

    Inputs are equal-sized uint8 or finite float grayscale images in 0..255
    units, obtained from native frames using temporal.working_gray. Low texture,
    weak response, large displacement and nonfinite results are unreliable.
    """
    import cv2

    a, b = np.asarray(previous_working_gray), np.asarray(current_working_gray)
    if a.ndim != 2 or a.shape != b.shape or min(a.shape) < 2:
        raise ValueError("camera images must be equally sized two-dimensional grayscale")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("camera images must be finite")
    h, w = a.shape
    result = {"method": "opencv-phase-correlate-hanning", "working_width": w,
              "working_height": h, "dx_working_px": 0., "dy_working_px": 0.,
              "response": 0., "reliable": False, "reason": "low_texture"}
    if min(float(a.std()), float(b.std())) < RECIPE["camera_texture_std_min"]:
        return result
    a, b = a.astype(np.float32), b.astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    window = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a, b, window)
    finite = all(math.isfinite(x) for x in (dx, dy, response))
    reliable = (finite and response >= RECIPE["camera_response_min"]
                and math.hypot(dx, dy) <= min(h, w)*RECIPE["camera_shift_short_side_max"])
    result.update(dx_working_px=float(dx) if finite else None,
                  dy_working_px=float(dy) if finite else None,
                  response=float(response) if finite else None,
                  reliable=bool(reliable), reason="ok" if reliable else "weak_or_large_shift")
    return result


def _feature(component: Mapping, index: int) -> dict | None:
    try:
        x, y, area = (float(component[key]) for key in ("x_px", "y_px", "area_px"))
        bbox = tuple(float(v) for v in component["bbox_px"])
        signed = float(component["mean_signed_darkening"])
        delta = component.get("occupancy", {}).get("delta")
        delta = None if delta is None else float(delta)
        if (len(bbox) != 4 or area <= 0 or bbox[2] <= 0 or bbox[3] <= 0
                or not all(math.isfinite(v) for v in (x, y, area, signed, *bbox))
                or (delta is not None and not math.isfinite(delta))):
            return None
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        return None
    return {"index": index, "point": [x, y], "area": area,
            "diameter": 2*math.sqrt(area/math.pi), "delta": delta,
            "sort": (delta is None, -delta if delta is not None else 0.,
                     -abs(signed), *bbox, x, y, index)}


def _fit(path: tuple, features: list, times: np.ndarray, offsets: np.ndarray) -> dict:
    selected = [features[i][j] for i, j in enumerate(path)]
    raw = np.array([f["point"] for f in selected])
    points = raw-offsets[:len(path)]
    t = times[:len(path)]
    # Time scaling improves conditioning without discarding nonuniform PTS.
    u = (t-times[0])/(times[-1]-times[0])
    x_basis = np.vander(u, min(2, len(u)), increasing=True)
    y_basis = np.vander(u, min(3, len(u)), increasing=True)
    cx = np.linalg.lstsq(x_basis, points[:, 0], rcond=None)[0]
    cy = np.linalg.lstsq(y_basis, points[:, 1], rcond=None)[0]
    predicted = np.column_stack((x_basis@cx, y_basis@cy))
    rms = float(np.sqrt(np.mean(np.sum((points-predicted)**2, axis=1))))
    diameter = float(np.median([f["diameter"] for f in selected]))
    area_variation = float(np.std(np.log([f["area"] for f in selected])))
    extent = float(np.max(np.linalg.norm(predicted[:, None]-predicted[None, :], axis=2)))
    occupancy = float(np.mean([np.clip(f["delta"], -1., 1.)
                               if f["delta"] is not None else 0. for f in selected]))
    return {"component_indices": [f["index"] for f in selected],
            "raw_points_px": raw.tolist(), "stabilized_points_px": points.tolist(),
            "fit_rms_px": rms, "fit_rms_diameters": rms/diameter,
            "scale_diameter_px": diameter, "fitted_extent_px": extent,
            "fitted_extent_diameters": extent/diameter,
            "movement_px": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
            "area_log_std": area_variation, "mean_occupancy_delta_clipped": occupancy,
            "x_coefficients_px": cx.tolist(), "y_coefficients_px": cy.tolist(),
            "partial_score": rms/diameter+.15*area_variation}


def rank_paths(rows: Sequence[Mapping], camera_steps: Sequence[Mapping] | None = None,
               *, through: tuple[int, int] | None = None) -> dict:
    """Return bounded, ranked alternatives across exactly five temporal rows.

    ``None`` explicitly assumes fixed camera. Four reliable camera estimates
    enable translation compensation. Unreliable estimates abstain instead of
    silently reverting to fixed camera. Output availability is the final row's
    +5-context source clock, never an extrapolation from nominal FPS.
    """
    if through is not None and (not isinstance(through, (tuple, list)) or len(through) != 2
                                or any(type(v) is not int for v in through)
                                or not 0 <= through[0] < 5 or through[1] < 0):
        raise ValueError("through must be (row offset 0..4, original component index)")
    result = {"anchor": None if through is None else {
        "row_offset": through[0], "component_index": through[1],
        "interpretation": "manual reviewer constraint; not source-blind discovery"},
              "status": "ABSTAIN_INVALID_ROWS", "paths": [], "pruning": {},
              "mode": "fixed_camera" if camera_steps is None else "translation_compensated",
              "camera_steps": [] if camera_steps is None else list(camera_steps)}
    try:
        if len(rows) != 5:
            return result
        frames = [r["frame"] for r in rows]
        times = np.array([float(r["observed_t"]) for r in rows])
        availability = np.array([float(r["available_t"]) for r in rows])
        w, h = float(rows[0]["width"]), float(rows[0]["height"])
        if (any(type(f) is not int or f < 0 for f in frames)
                or frames != list(range(frames[0], frames[0]+5))
                or not np.isfinite(times).all() or not np.isfinite(availability).all()
                or not (np.diff(times) > 0).all() or not (np.diff(availability) > 0).all()
                or not (availability >= times).all() or w <= 0 or h <= 0
                or not math.isfinite(w+h)
                or any(r.get("status") != "REVIEW_ONLY" or (r["width"], r["height"]) != (w, h)
                       or not isinstance(r["candidates"], (list, tuple)) for r in rows)):
            return result
    except (KeyError, TypeError, ValueError, OverflowError):
        return result
    result.update(frames=frames, observed_times=times.tolist(), available_t=float(availability[-1]),
                  coefficient_clock={"origin_t": float(times[0]),
                                     "scale_s": float(times[-1]-times[0])})
    offsets = np.zeros((5, 2))
    if camera_steps is not None:
        try:
            if len(camera_steps) != 4:
                raise ValueError
            shape = None
            for i, step in enumerate(camera_steps, 1):
                sw, sh = float(step["working_width"]), float(step["working_height"])
                dx, dy = float(step["dx_working_px"]), float(step["dy_working_px"])
                if (step.get("reliable") is not True or min(sw, sh) <= 0
                        or not all(math.isfinite(v) for v in (sw, sh, dx, dy))
                        or (shape is not None and shape != (sw, sh))):
                    raise ValueError
                shape = sw, sh
                offsets[i] = offsets[i-1]+[dx*w/sw, dy*h/sh]
        except (KeyError, TypeError, ValueError, OverflowError):
            result["status"] = "ABSTAIN_UNRELIABLE_CAMERA"
            return result
    features = []
    counts, valid_counts = [], []
    for row in rows:
        counts.append(len(row["candidates"]))
        fs = [_feature(c, j) for j, c in enumerate(row["candidates"]) if isinstance(c, Mapping)]
        fs = sorted((f for f in fs if f is not None), key=lambda f: f["sort"])
        valid_counts.append(len(fs))
        features.append(fs)
    anchor_pruned = [0]*5
    if through is not None:
        anchor_row, anchor_index = through
        anchors = [f for f in features[anchor_row] if f["index"] == anchor_index]
        if not anchors:
            result["status"] = "NO_COMPLETE_PATHS"
            result["pruning"] = {"input_counts": counts, "valid_counts": valid_counts,
                                 "reason": "anchor_missing_or_invalid"}
            return result
        anchor = anchors[0]
        anchor_point = np.array(anchor["point"])-offsets[anchor_row]
        maximum_diameter = max(f["diameter"] for fs in features for f in fs)
        for i, fs in enumerate(features):
            def distance(f):
                return float(np.linalg.norm(np.array(f["point"])-offsets[i]-anchor_point))
            if i == anchor_row:
                selected = anchors
            else:
                radius = (RECIPE["maximum_speed_diameters_s"]*maximum_diameter
                          *abs(times[i]-times[anchor_row]))
                selected = sorted((f for f in fs if distance(f) <= radius),
                                  key=lambda f: (distance(f), f["sort"]))
            anchor_pruned[i] = len(fs)-len(selected)
            features[i] = selected
    eligible_counts = list(map(len, features))
    features = [fs[:RECIPE["row_cap"]] for fs in features]
    pruning = {"input_counts": counts, "valid_counts": valid_counts,
               "retained_counts": list(map(len, features)),
               "anchor_prefilter_pruned": anchor_pruned,
               "component_cap_pruned": [max(0, n-RECIPE["row_cap"]) for n in eligible_counts],
               "expanded_counts": [], "beam_pruned_counts": []}
    result["pruning"] = pruning
    if any(not fs for fs in features):
        result["status"] = "NO_COMPLETE_PATHS"
        return result
    beam = [(j,) for j in range(len(features[0]))]
    for i in range(1, 5):
        expanded = []
        for path in beam:
            previous = features[i-1][path[-1]]
            for j, f in enumerate(features[i]):
                ratio = max(previous["area"], f["area"])/min(previous["area"], f["area"])
                displacement = (np.array(f["point"])-offsets[i]
                                -np.array(previous["point"])+offsets[i-1])
                speed = np.linalg.norm(displacement)/(times[i]-times[i-1])
                if (ratio > RECIPE["maximum_area_ratio"]
                        or speed > RECIPE["maximum_speed_diameters_s"]
                        *max(previous["diameter"], f["diameter"])):
                    continue
                new = path+(j,)
                fit = _fit(new, features, times, offsets)
                expanded.append((fit["partial_score"], tuple(fit["component_indices"]), new))
        expanded.sort()
        pruning["expanded_counts"].append(len(expanded))
        pruning["beam_pruned_counts"].append(max(0, len(expanded)-RECIPE["beam_cap"]))
        beam = [item[2] for item in expanded[:RECIPE["beam_cap"]]]
    paths = []
    for path in beam:
        fit = _fit(path, features, times, offsets)
        if (fit["fit_rms_diameters"] > RECIPE["maximum_rms_diameters"]
                or fit["fitted_extent_diameters"] < RECIPE["minimum_fitted_extent_diameters"]):
            continue
        fit["score"] = (fit.pop("partial_score")-.25*fit["mean_occupancy_delta_clipped"]
                        -.1*min(fit["fitted_extent_diameters"], 4.)/4.)
        fit["available_t"] = result["available_t"]
        paths.append(fit)
    paths.sort(key=lambda p: (p["score"], tuple(p["component_indices"])))
    pruning["complete_eligible_count"] = len(paths)
    pruning["output_cap_pruned"] = max(0, len(paths)-RECIPE["path_cap"])
    for rank, path in enumerate(paths[:RECIPE["path_cap"]], 1):
        path["rank"] = rank
        result["paths"].append(path)
    result["camera_cumulative_native_px"] = offsets.tolist()
    result["status"] = "REVIEW_ONLY" if result["paths"] else "NO_COMPLETE_PATHS"
    return result
