"""Weighted least-squares parabola fitting for ballistic arcs."""
from __future__ import annotations

from collections.abc import Callable, Hashable
from contextvars import ContextVar
from itertools import chain
from operator import attrgetter
from typing import TypeVar

import numpy as np

from juggletrack.types import Arc, Detection

record_members = ContextVar("record_members", default=False)


_Result = TypeVar("_Result")
UNKNOWN = object()


class StepMemory:
    """Results of the steps that two overlapping windows have in common.

    A live window repeats almost all of the one before it. A step may be
    remembered if its result depends on nothing but its key, down to the last
    bit. What neither this window nor the one before asked for is dropped, so
    the memory does not grow with the length of a session. Results are shared:
    copy one before you hand it to code that may change it or compare identity.
    """

    def __init__(self) -> None:
        self._window: dict[Hashable, object] = {}
        self._previous: dict[Hashable, object] = {}

    def next_window(self) -> None:
        self._previous, self._window = self._window, {}

    def find(self, key: Hashable) -> object:
        """The remembered result, or `UNKNOWN`."""
        result = self._window.get(key, UNKNOWN)
        if result is UNKNOWN:
            result = self._previous.get(key, UNKNOWN)
            if result is not UNKNOWN:
                self._window[key] = result
        return result

    def keep(self, key: Hashable, result: object) -> None:
        self._window[key] = result

    def recall(self, key: Hashable, step: Callable[[], _Result]) -> _Result:
        result = self.find(key)
        if result is UNKNOWN:
            result = step()
            self.keep(key, result)
        return result


step_memory: ContextVar[StepMemory | None] = ContextVar("step_memory", default=None)


class SupportedArc(Arc):
    """Rolling fit with transient source points, preserved by model_copy."""

    _members: frozenset[tuple[float, float, float]] = frozenset()


def values_of(dets: list[Detection], *names: str) -> np.ndarray:
    """One row a detection, one column a name (two or more)."""
    values = chain.from_iterable(map(attrgetter(*names), dets))
    return np.fromiter(values, float, len(dets) * len(names)).reshape(-1, len(names))


def points_array(dets: list[Detection]) -> np.ndarray:
    """(N, 4) array of [t, x, y, confidence], sorted by t."""
    arr = values_of(dets, "t", "x", "y", "confidence")
    return arr[np.argsort(arr[:, 0])]


def fit_arc(arr: np.ndarray, arc_id: int = -1) -> Arc:
    if len(arr) < 3:
        raise ValueError(f"fit_arc needs >= 3 points, got {len(arr)}")
    memory = step_memory.get()
    if memory is None:
        return _fit(arr, arc_id)
    arc = memory.recall(("fit", record_members.get(), arr.tobytes()), lambda: _fit(arr, -1))
    return arc.model_copy(update=None if arc_id == -1 else {"id": arc_id})


def _fit(arr: np.ndarray, arc_id: int) -> Arc:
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
    (ay, by, cy), (bx, cx) = _parabola_and_line(dt, arr[:, 1], arr[:, 2], w)
    resid = (ay * dt * dt + by * dt + cy) - arr[:, 2]
    # polyfit minimizes sum((w*resid)^2), so the consistent diagnostic
    # averages resid^2 with weights w^2 (uniform-confidence data unaffected).
    weight = w**2
    rmse = float(np.sqrt((resid**2 * weight).sum() / weight.sum()))
    model = SupportedArc if record_members.get() else Arc
    result = model(
        id=arc_id, t_start=float(t0), t_end=float(arr[-1, 0]),
        ay=float(ay), by=float(by), cy=float(cy), bx=float(bx), cx=float(cx),
        n_points=len(arr), rmse=rmse,
    )
    if isinstance(result, SupportedArc):
        result._members = frozenset(zip(arr[:, 0], arr[:, 1], arr[:, 2]))
    return result


def _parabola_and_line(
    dt: np.ndarray, x: np.ndarray, y: np.ndarray, w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``np.polyfit(dt, y, 2, w=w)`` and ``np.polyfit(dt, x, 1, w=w)``, to the last bit.

    Both solve with the same columns, so they are weighted and scaled only once.
    """
    columns = np.ones((len(dt), 3))
    columns[:, 1] = dt
    columns[:, 0] = dt * dt
    columns *= w[:, None]
    scale = np.sqrt((columns * columns).sum(axis=0))
    columns /= scale
    rcond = len(dt) * np.finfo(float).eps
    parabola = np.linalg.lstsq(columns, y * w, rcond)[0]
    line = np.linalg.lstsq(columns[:, 1:], x * w, rcond)[0]
    return parabola / scale, line / scale[1:]


def y_residuals(arc: Arc, arr: np.ndarray) -> np.ndarray:
    dt = arr[:, 0] - arc.t_start
    return np.abs(arc.ay * dt * dt + arc.by * dt + arc.cy - arr[:, 2])


def x_residuals(arc: Arc, arr: np.ndarray) -> np.ndarray:
    dt = arr[:, 0] - arc.t_start
    return np.abs(arc.bx * dt + arc.cx - arr[:, 1])
