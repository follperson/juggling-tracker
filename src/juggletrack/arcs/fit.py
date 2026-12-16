"""Weighted least-squares parabola fitting for ballistic arcs."""
from __future__ import annotations

from contextvars import ContextVar

import numpy as np

from juggletrack.types import Arc, Detection

record_members = ContextVar("record_members", default=False)


class SupportedArc(Arc):
    """Rolling fit with transient source points, preserved by model_copy."""

    _members: frozenset[tuple[float, float, float]] = frozenset()


def points_array(dets: list[Detection]) -> np.ndarray:
    """(N, 4) array of [t, x, y, confidence], sorted by t."""
    arr = np.array([[d.t, d.x, d.y, d.confidence] for d in dets], dtype=float)
    if arr.size == 0:
        return arr.reshape(0, 4)
    return arr[np.argsort(arr[:, 0])]


def fit_arc(arr: np.ndarray, arc_id: int = -1) -> Arc:
    if len(arr) < 3:
        raise ValueError(f"fit_arc needs >= 3 points, got {len(arr)}")
    arr = arr[np.argsort(arr[:, 0])]
    t0 = arr[0, 0]
    dt = arr[:, 0] - t0
    if dt[-1] <= 0:
        # Every point shares one timestamp (dense real detections can put
        # >=3 candidate boxes in a single frame that all land in the same
        # fit candidate). A parabola isn't identifiable from a single
        # instant: the dt-dependent Vandermonde columns are then exactly
        # zero, which drives numpy.polyfit's internal column-scale
        # normalization to 0/0 and crashes its SVD solver with LinAlgError
        # instead of failing cleanly. Treat it as unfittable input, same
        # contract as the point-count check above.
        raise ValueError(
            f"fit_arc needs points spanning nonzero time, got {len(arr)} "
            f"points all at t={t0!r}"
        )
    w = arr[:, 3]
    # full=True returns the same least-squares coefficients without the
    # RankWarning that duplicate boxes on two frames would raise.
    ay, by, cy = np.polyfit(dt, arr[:, 2], 2, w=w, full=True)[0]
    bx, cx = np.polyfit(dt, arr[:, 1], 1, w=w, full=True)[0]
    resid = (ay * dt * dt + by * dt + cy) - arr[:, 2]
    # polyfit minimizes sum((w*resid)^2), so the consistent diagnostic
    # averages resid^2 with weights w^2 (uniform-confidence data unaffected).
    rmse = float(np.sqrt(np.average(resid**2, weights=w**2)))
    model = SupportedArc if record_members.get() else Arc
    result = model(
        id=arc_id, t_start=float(t0), t_end=float(arr[-1, 0]),
        ay=float(ay), by=float(by), cy=float(cy), bx=float(bx), cx=float(cx),
        n_points=len(arr), rmse=rmse,
    )
    if isinstance(result, SupportedArc):
        result._members = frozenset(zip(arr[:, 0], arr[:, 1], arr[:, 2]))
    return result


def y_residuals(arc: Arc, arr: np.ndarray) -> np.ndarray:
    dt = arr[:, 0] - arc.t_start
    return np.abs(arc.ay * dt * dt + arc.by * dt + arc.cy - arr[:, 2])


def x_residuals(arc: Arc, arr: np.ndarray) -> np.ndarray:
    dt = arr[:, 0] - arc.t_start
    return np.abs(arc.bx * dt + arc.cx - arr[:, 1])
