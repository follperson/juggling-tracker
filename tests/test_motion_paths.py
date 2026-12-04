import math

import numpy as np
import pytest

from juggletrack.detect.motion_paths import camera_step, rank_paths


def rows(points=None, times=None):
    if points is None:
        points = [[(20+8*i, 30+2*i*i)] for i in range(5)]
    if times is None:
        times = [.0, .04, .08, .12, .16]
    return [dict(frame=10+i, observed_t=t, available_t=t+.23,
                 width=640, height=480, status="REVIEW_ONLY", candidates=[
                     dict(x_px=x, y_px=y, bbox_px=[x-5, y-5, 10, 10],
                          area_px=25*math.pi, mean_signed_darkening=40,
                          occupancy={"delta": .2}) for x, y in ps])
            for i, (t, ps) in enumerate(zip(times, points))]


def steps(dx=0, dy=0, reliable=True):
    return [dict(dx_working_px=dx, dy_working_px=dy, response=1,
                 reliable=reliable, working_width=320, working_height=240)]*4


def test_exact_nonuniform_pts_fit_and_final_source_availability():
    ts = [1., 1.04, 1.13, 1.18, 1.27]
    data = rows([[(20+100*t, 30+30*t+70*t*t)] for t in ts], ts)
    data[-1]["available_t"] = 1.931
    result = rank_paths(data)
    assert result["paths"][0]["component_indices"] == [0]*5
    assert result["paths"][0]["fit_rms_px"] < 1e-10
    assert result["paths"][0]["available_t"] == 1.931


def test_camera_translation_removes_static_scene_motion():
    data = rows([[(30+8*i, 40+4*i)] for i in range(5)])
    assert rank_paths(data)["paths"]
    assert not rank_paths(data, steps(4, 2))["paths"]
    assert rank_paths(data, steps(reliable=False))["status"] == "ABSTAIN_UNRELIABLE_CAMERA"


def test_competing_paths_and_deterministic_ties():
    data = rows([[(20+8*i, 30+2*i*i), (220+8*i, 230+2*i*i)] for i in range(5)])
    first = rank_paths(data)
    assert first == rank_paths(data)
    assert [0]*5 in [p["component_indices"] for p in first["paths"]]
    assert [1]*5 in [p["component_indices"] for p in first["paths"]]
    assert all(p["rank"] == i for i, p in enumerate(first["paths"], 1))


def test_cap_pruning_and_anchor_preserves_original_indices():
    data = rows([[(20+8*i+j*200, 30+2*i*i) for j in range(40)] for i in range(5)])
    free = rank_paths(data)
    assert free["pruning"]["component_cap_pruned"] == [8]*5
    seeded = rank_paths(data, through=(2, 39))
    assert seeded["anchor"]["component_index"] == 39
    assert seeded["pruning"]["retained_counts"][2] == 1
    assert seeded["paths"][0]["component_indices"] == [39]*5
    # Anchor-local shortlist recovers the globally low-ranked alternative.
    assert free["pruning"]["expanded_counts"] == rank_paths(data)["pruning"]["expanded_counts"]


@pytest.mark.parametrize("mutation", ["gap", "clock", "availability", "size", "status"])
def test_invalid_clock_or_geometry_abstains(mutation):
    data = rows()
    if mutation == "gap":
        data[2]["frame"] += 1
    elif mutation == "clock":
        data[2]["observed_t"] = data[1]["observed_t"]
    elif mutation == "availability":
        data[-1]["available_t"] = None
    elif mutation == "size":
        data[2]["width"] += 1
    else:
        data[2]["status"] = "ABSTAIN"
    assert rank_paths(data)["status"] == "ABSTAIN_INVALID_ROWS"


def test_phase_correlation_shift_and_texture_abstention():
    import cv2

    a = np.random.default_rng(42).integers(0, 256, (160, 200), dtype=np.uint8)
    b = cv2.warpAffine(a, np.float32([[1, 0, 4], [0, 1, -3]]), (200, 160))
    step = camera_step(a, b)
    assert step["reliable"]
    assert step["dx_working_px"] == pytest.approx(4, abs=.2)
    assert step["dy_working_px"] == pytest.approx(-3, abs=.2)
    assert not camera_step(np.zeros_like(a), np.zeros_like(a))["reliable"]
