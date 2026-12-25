"""Results that one live analysis can take over from the one before it."""
from __future__ import annotations

from collections.abc import Callable, Hashable
from contextvars import ContextVar
from typing import TypeVar

_Result = TypeVar("_Result")
UNKNOWN = object()


class StepMemory:
    """Results of steps that two overlapping live windows have in common.

    Live mode analyzes the last seconds again every few frames, so nearly all
    of a window was in the one before. A step may be remembered when its key
    holds everything that its result depends on, to the last bit. What neither
    this window nor the one before asked for is dropped, so the memory does not
    grow with the session.

    Every caller gets the same object back. Copy it before you hand it on to
    code that changes it or compares it by identity.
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
        """The remembered result, or that of ``step``, which is then remembered."""
        result = self.find(key)
        if result is UNKNOWN:
            result = step()
            self.keep(key, result)
        return result


# Set only while a live analysis runs. Without it every step is computed.
step_memory: ContextVar[StepMemory | None] = ContextVar("step_memory", default=None)
