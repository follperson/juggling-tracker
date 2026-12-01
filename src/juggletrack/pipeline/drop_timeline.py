"""Opt-in observations of the live engine's existing confirmation ledger.

This records when a counter became available, without deriving or matching events.
A confirmation is an engine decision, not a source-verified physical drop.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from juggletrack.pipeline.realtime import RealtimeState


class DropTimeline:
    def __init__(self, *, source: int | str, provisional: bool = False):
        self.report: dict[str, Any] = {
            "schema_version": 1,
            "source": source,
            "event_clock": ("relative_monotonic_seconds_zero_at_first_frame"
                            if isinstance(source, int) else "source_seconds_zero_at_first_frame"),
            "qualification": (
                "estimated_event_t is a fitted crossing, not a warning or physical loss label; "
                "state_t is the source clock when the engine surfaced a confirmation; "
                "finalize entries never appeared in the HUD"
            ),
            "confirmations": [],
            "hud_drop_changes": [],
            "clock_segments": [],
        }
        self.provisional = provisional
        self._lifecycle = None
        if provisional:
            from juggletrack.pipeline.provisional_drop import ProvisionalDrops
            self._lifecycle = ProvisionalDrops()
            self.report["provisional"] = self._lifecycle.report
        self._seen = 0
        self._hud_total = 0
        self._clock: str | None = None

    def observe(
        self, times: tuple[float, ...], state: RealtimeState, *,
        frame_idx: int | None, clock_mode: str, phase: str,
        source_pts_s: float | None, candidate_snapshot: dict | None = None,
    ) -> None:
        position = dict(frame_idx=frame_idx, state_t=state.t,
                        clock_mode=clock_mode, source_pts_s=source_pts_s)
        if clock_mode != self._clock:
            self.report["clock_segments"].append(position)
            self._clock = clock_mode
        if self._lifecycle is not None:
            self._lifecycle.observe(candidate_snapshot, times, position=position, phase=phase)
        for event_t in times[self._seen:]:
            self.report["confirmations"].append(dict(
                estimated_event_t=event_t, phase=phase, finalized_only=phase == "finalize",
                hud_updated=phase == "feed", **position,
            ))
        self._seen = len(times)
        if phase == "feed" and state.drops_total != self._hud_total:
            self.report["hud_drop_changes"].append(dict(
                previous_total=self._hud_total, drops_total=state.drops_total, **position,
            ))
            self._hud_total = state.drops_total

    def finish(self, state: RealtimeState, *, stop_reason: str, frames_processed: int) -> None:
        self.report.update(
            stop_reason=stop_reason, frames_processed=frames_processed,
            last_hud_drops_total=self._hud_total, final_drops_total=state.drops_total,
            final_state_t=state.t,
        )
