"""Realtime event engine: sliding-window re-analysis with freeze-horizon
confirmation.

CONSCIOUS SPEC DEVIATION (documented in the plan header): spec §3 called for
a bespoke online two-mode Kalman tracker; measured re-analysis cost
(scripts/event_core_parity.py --realtime reports it per session) makes
re-running the proven offline core affordable at frame rate. This buys
MEASURED, not by-construction, offline parity: the sliding window
re-derives events/runs/drops from scratch every cadence tick, and
that windowed re-derivation is a real, quantified source of divergence from
a single whole-video offline pass (see docs/superpowers/plans/
2026-07-19-plan4-bench-findings.md §7-8 for the measured envelope: agreement
is close on short/typical clips and degrades as a run's own length
approaches window_s). The Kalman design remains the contingency if that
gap, rather than raw compute cost, forces the issue.

This module must stay cv2-free: it consumes Detections, not frames.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from itertools import pairwise
from math import hypot
from statistics import median
from typing import Literal, NamedTuple

import numpy as np
from pydantic import BaseModel, Field, model_validator

from juggletrack.analyze import AnalyzeConfig, _events_from_arcs, analyze_detections
from juggletrack.arcs.extract import _GRAVITY_BAND
from juggletrack.arcs.fit import SupportedArc, fit_arc, points_array, record_members
from juggletrack.detect.cluster import cluster_detections
from juggletrack.events import EVENT_RULES, FLOOR_MARGIN
from juggletrack.events.carry import held_after_loss
from juggletrack.events.catches import derive_events, hand_line_crossings
from juggletrack.events.missed import mark_missed_flights
from juggletrack.pipeline.crossed_descent import (
    finish_short_descent,
    opening_descent,
    refit_crossed_descent,
    relink_crossing_gap,
)
from juggletrack.practice.motion import MotionCue, recent_motion
from juggletrack.step_memory import StepMemory, step_memory
from juggletrack.types import (
    Arc,
    CatchEvent,
    Detection,
    DropEvent,
    Run,
    SessionResult,
    ThrowEvent,
)

# window_s, window_s - edge_pad, freeze_s and RUN_CLOSE_DEBOUNCE_S are whole
# numbers of frames at common frame rates, so a time lands exactly on a cut
# every frame. Comparing with this margin, far below a frame interval and far
# above float noise in the clock, keeps each tie rule stable: a detection on
# the cut stays, an arc on the edge is not flagged, an arc ending on the
# liveness horizon is not recent, and a run is not closed at exactly 0.5 s.
_CLOCK_EPS_S = 1e-6


# Two landings closer than event_match_tol in time but further apart than this
# share of the frame width are different balls, such as one in each hand.
_SAME_PLACE = 0.1
# Two fits belong to one flight when their apex times agree to this share of the
# shorter half flight. In a seven-ball cascade seen from the side, the next
# ball's apex can come within a quarter of a half flight at the same place.
_SAME_APEX_TIME = 0.125


def _fit_key(arc: Arc) -> tuple[float, ...]:
    """An unchanged fitted path across windows, independent of local ID and verdict."""
    return (arc.t_start, arc.t_end, arc.ay, arc.by, arc.cy,
            arc.bx, arc.cx, arc.n_points, arc.rmse)


class _CatchObservation(NamedTuple):
    event: CatchEvent | ThrowEvent | DropEvent
    arc: Arc
    hand_line: float
    last_frame: int
    last_seen: float
    witnesses: int = 1
    contradicted: bool = False


class RealtimeConfig(BaseModel):
    model_config = {"extra": "forbid", "allow_inf_nan": False}

    window_s: float = 8.0
    cadence_frames: int = 3
    freeze_s: float = 1.5
    drop_freeze_s: float = 2.5
    event_match_tol: float = 0.15
    # How a landing that a later window fits again is recognized. "flight" calls
    # two landings one when they agree in time and place, or when their flights
    # have the same apex and put the ball in the same place as it lands. It
    # treats throws alike. "time" compares times only.
    # Persistent matching compares fitted flight geometry across analysis windows
    # and can retain a repeated observation during a continuing regular cascade.
    # "carry" adds an experimental check for a spurious flight stitched from
    # another ball's launch and motion in the hand after a catch.
    # "paired" starts with carry and checks short falls like persistent.
    # In live video a fall can continue past the hand and out of frame.
    # At run close the camera can also witness a separate reception.
    catch_matching: Literal["flight", "time", "persistent", "shared", "carry", "paired"] = "flight"
    # Left-edge guard (symmetric with the freeze horizon's right-edge guard):
    # an arc whose t_start falls within `edge_pad` of the window's trailing
    # cut (`now - window_s`) had its early history trimmed by the sliding
    # buffer before this analysis cycle ever ran -- its fitted coefficients
    # (and anything derived from it: crossing times, "first missed catch",
    # floor-descent signals) reflect a tail-only fit, not the ball's real
    # trajectory. See _analyze's left-edge guard for the mechanism this
    # fixes (docs/superpowers/plans/2026-07-19-plan4-bench-findings.md §3,
    # §9 evidence appendix).
    edge_pad: float = 0.5
    # Hand-line EMA smoothing factor. MEASURED (not assumed) before adding:
    # a raw per-cycle hand-line re-estimate can swing >0.1 in normalized y
    # between consecutive 0.1s cadence ticks on real, arc-sparse footage
    # (trace evidence in the findings doc's §9 evidence appendix), which
    # shifts every hand-line-relative computation (crossings, catch/drop
    # witnessing) enough to manufacture duplicate event confirmations.
    # Smoothing alone measured a ~14% reduction in duplicate catches on the
    # ss3_id_016 field-gate replay -- real but partial; see the findings
    # doc's §8/§9 for the remaining, larger, out-of-scope mechanism
    # (local-window vs whole-video arc-segmentation instability) this does
    # not reach.
    hand_line_ema_alpha: float = 0.2
    analyze: AnalyzeConfig = Field(default_factory=AnalyzeConfig)

    # E4: nothing above enforced the invariant the left-edge guard's own
    # soundness argument depends on (see _analyze's comment) -- that a real
    # event is always confirmable (t <= now - freeze) while its arc is still
    # non-truncated (t_start >= now - window_s + edge_pad). Violate it (e.g.
    # window_s too small for freeze_s/drop_freeze_s) and every event's arc is
    # truncated before its confirmation horizon ever arrives: events are
    # silently discarded every cycle, with no error or warning -- reviewer's
    # repro P2 measured RealtimeConfig(window_s=2.5) on a 20-throw/1-drop
    # fixture silently dropping 90% of catches and the drop entirely.
    # 1.5s is a stated, not derived, flight-time allowance: comfortably above
    # a real arc's flight+freeze lag (~2.6s measured in _analyze's left-edge
    # comment includes freeze already, so this is the remaining slack on top
    # of freeze/drop_freeze) and below window_s's own default margin (8.0 -
    # 0.5 - 2.5 = 5.0 >> 1.5).
    @model_validator(mode="after")
    def _validate_envelope(self) -> "RealtimeConfig":
        if self.window_s <= 0:
            raise ValueError(f"window_s must be > 0 (got {self.window_s})")
        if self.cadence_frames < 1:
            raise ValueError(f"cadence_frames must be >= 1 (got {self.cadence_frames})")
        if self.freeze_s < 0:
            raise ValueError(f"freeze_s must be >= 0 (got {self.freeze_s})")
        if self.drop_freeze_s < 0:
            raise ValueError(f"drop_freeze_s must be >= 0 (got {self.drop_freeze_s})")
        if self.edge_pad < 0:
            raise ValueError(
                f"edge_pad must be >= 0 (got {self.edge_pad}) -- a negative value silently "
                "shrinks or empties truncated_ids in _analyze, disabling the left-edge guard"
            )
        if self.event_match_tol < 0:
            raise ValueError(
                f"event_match_tol must be >= 0 (got {self.event_match_tol}) -- a negative "
                "value makes _confirm's `abs(et - k) <= tol` check unsatisfiable, silently "
                "disabling cross-cycle dedup"
            )
        if not (0.0 < self.hand_line_ema_alpha <= 1.0):
            raise ValueError(
                f"hand_line_ema_alpha must be in (0, 1] (got {self.hand_line_ema_alpha})"
            )
        flight_allowance = 1.5
        required = max(self.freeze_s, self.drop_freeze_s) + flight_allowance
        if self.window_s - self.edge_pad <= required:
            raise ValueError(
                f"window_s - edge_pad ({self.window_s - self.edge_pad:.2f}) must exceed "
                f"max(freeze_s, drop_freeze_s) + {flight_allowance} ({required:.2f}) -- "
                "otherwise every event's arc is truncated by the left-edge guard before "
                "its own confirmation horizon arrives, silently discarding events every "
                "cycle (see RealtimeConfig's model_validator docstring / finding E4)"
            )
        return self


class RunRecord(BaseModel, frozen=True):
    """Confirmed events of one primary streak, including those confirmed after it closed.

    start_t is the first throw, or the first sight of its ball if the fit places
    the throw earlier. end_t is the decision clock, including debounce, about two
    seconds after the last flight. last_catch_t is None without a catch.
    """

    start_t: float
    end_t: float
    catches: int
    throws: int
    drops: int
    end_reason: Literal["close", "finalize"]
    last_catch_t: float | None = None


class RealtimeState(BaseModel):
    t: float
    catches_total: int = 0
    throws_total: int = 0
    drops_total: int = 0
    runs_completed: int = 0
    run_active: bool = False
    catches_current_run: int = 0
    hand_line_y: float = 0.0
    window_arcs: list[Arc] = Field(default_factory=list)
    last_analysis_ms: float = 0.0


class RealtimeAnalyzer:
    # Run-close debounce: how long a run must look "not live" (see _analyze)
    # before the close is actually committed to runs_completed. Re-running
    # analyze_detections on a shifting, noisy window can momentarily lose the
    # tail arc's link (a dropout run, a re-extraction gap right at the
    # freeze horizon) and make a genuinely ongoing run look finished for one
    # or two analysis cycles before the next window relinks it -- without a
    # debounce this flaps runs_completed +1 too high (measured: ~6% of
    # noisy/dropout streams; matches the brief's predicted failure mode).
    # 0.5s: comparable to segment_runs's own same-run merge gap
    # (gap_factor * period ~= 1.3 * 0.45 = 0.585s for the sim's default
    # cascade), so a real second run (a genuine pause) still counts as new.
    # Deliberately does not increment-then-decrement runs_completed to undo a
    # false close: RealtimeState.runs_completed is exposed every frame and
    # must stay monotonic (test_counters_are_monotonic), so the close itself
    # is deferred rather than committed-and-rolled-back.
    #
    # THE TRADE, STATED PLAINLY: this fixes the flicker-overshoot direction
    # (test_counters_are_monotonic and the parity tests would otherwise
    # occasionally see runs_completed tick up one extra) but it KNOWINGLY
    # merges two REAL runs when the silence between them is inside roughly
    # freeze_s's own horizon (~0.6-1.5s band, empirically) -- see
    # test_debounce_merges_narrow_gap_runs_known_tradeoff, which pins that
    # exact under-count as current behavior, and
    # test_two_runs_with_wide_gap_counted_separately, which pins the
    # (correct) count once the gap is comfortably outside that band. This
    # happens because `freeze_s` is doing double duty here: it is both the
    # event-confirmation lag (how long before a throw/catch is trusted) and
    # the run-liveness horizon (`live = ... r.end_t > self._now - freeze` in
    # _analyze) that this debounce is measured against. A short real gap and
    # a same-run dropout look identical to the debounce because both drain
    # from the same clock. Revisit this constant (and likely split it in
    # two) once run-liveness has its own horizon decoupled from
    # event-confirmation lag -- until then, flipping either pinning test's
    # assertion is a deliberate, visible decision, not a drive-by fix.
    RUN_CLOSE_DEBOUNCE_S = 0.5

    def __init__(self, config: RealtimeConfig | None = None):
        self.cfg = config or RealtimeConfig()
        self._buffer: list[Detection] = []
        self._frames_since_analysis = 0
        self._now = 0.0
        self._confirmed: dict[str, list[float]] = {"throw": [], "catch": [], "drop": []}
        self._source_frame = 0
        self._confirmed_catch_fits: set[tuple[float, ...]] = set()
        self._issued_arcs: list[Arc] = []
        self._issued_flights: dict[str, list[_CatchObservation]] = {"throw": [], "catch": []}
        self._issued_drops: list[tuple[DropEvent, _CatchObservation | None]] = []
        self._slipped_fits: set[tuple[float, ...]] = set()
        self._pending_catches: list[_CatchObservation] = []
        self._persistent_known: list[_CatchObservation] = []
        self._persistent_recent: list[_CatchObservation] = []
        self._run_records: list[RunRecord] = []
        # Confirmed, not in a saved streak yet. `_unsaved` keeps throws and catches up to date.
        self._unsaved_flights: dict[str, list[float]] = {"throw": [], "catch": []}
        self._collected = {"throw": 0, "catch": 0}
        self._unsaved_drops: list[float] = []
        self._run_start: float | None = None
        self._throw_seen: dict[float, float] = {}  # this window's fitted throws, no earlier than seen
        self._pending_close_t: float | None = None
        self._finalized = False
        self._last_state = RealtimeState(t=0.0)
        self._hand_line_ema: float | None = None
        # Recomputed for each HUD refresh. These estimates can disappear and
        # must never reach the streak, callbacks or serialized state.
        self.preview_catches = False
        self.preview_motion = False
        self.motion_cue: MotionCue | None = None
        self.pending_catch_times: tuple[float, ...] = ()
        self._preview_previous: tuple[float, ...] = ()
        self.capture_drop_candidates = False
        self._paired_decisions: list[Arc] = []
        self._paired_approaches: list[SupportedArc] = []
        self._saved_lifts: dict[frozenset[tuple[float, float, float]], float] = {}
        self.check_lift: Callable[[SupportedArc, float, list[Detection]], bool] | None = None
        self.check_slip: Callable[
            [SupportedArc, list[_CatchObservation], list[Detection]], DropEvent | None
        ] | None = None
        self.check_fall: Callable[[Arc, float], bool] | None = None
        self.check_parallel: Callable[[SessionResult, Arc], Arc | None] | None = None
        self.on_catch_confirmed: Callable[[CatchEvent, Arc, float], None] | None = None
        self.drop_candidate_snapshot: dict | None = None
        self._analysis_sequence = 0
        self._memory = StepMemory()

    @property
    def confirmed_drop_times(self) -> tuple[float, ...]:
        """Read-only confirmation ledger; event estimates are not emission times."""
        return tuple(self._confirmed["drop"])

    def feed(self, dets: list[Detection], t: float) -> RealtimeState:
        # E5: feed() after finalize() used to silently resume analysis with
        # no way to ever flush the resumed tail again (finalize() is
        # idempotent -- a second call is a no-op once _finalized is set),
        # permanently losing events inside the final freeze window and any
        # run re-opened after the "final" state. Make the contract explicit
        # rather than leaving it an undefined, silently-lossy resume.
        if self._finalized:
            raise RuntimeError(
                "feed() called after finalize(): RealtimeAnalyzer cannot resume "
                "a finalized session (construct a new RealtimeAnalyzer instead)"
            )
        self._source_frame += 1
        self._now = t
        self._buffer.extend(dets)
        cut = t - self.cfg.window_s
        # E7: filter unconditionally. The old `if buffer[0].t < cut` early
        # exit assumed the buffer stays t-sorted (true for well-behaved
        # frame-by-frame feeding, but not guaranteed -- a single
        # out-of-order/anomalous detection at index 0 with a large t
        # defeats the proxy and defers eviction of everything behind it
        # indefinitely, growing the buffer -- and therefore every window's
        # re-analysis cost -- unboundedly).
        self._buffer = [d for d in self._buffer if d.t >= cut - _CLOCK_EPS_S]
        self._frames_since_analysis += 1
        if self._frames_since_analysis >= self.cfg.cadence_frames:
            self._frames_since_analysis = 0
            self._analyze(freeze=self.cfg.freeze_s, drop_freeze=self.cfg.drop_freeze_s)
        return self._state()

    @property
    def run_records(self) -> tuple[RunRecord, ...]:
        """Snapshot completed primary streaks without exposing mutable analyzer state.

        A later snapshot can hold more events for the same streak.
        """
        return tuple(self._run_records)

    def _unsaved(self, kind: Literal["throw", "catch", "drop"]) -> list[float]:
        """Confirmed events that no saved streak holds."""
        if kind == "drop":
            return self._unsaved_drops
        waiting = self._unsaved_flights[kind]
        new = self._confirmed[kind][self._collected[kind]:]
        waiting.extend(self._throw_seen.get(t, t) if kind == "throw" else t for t in new)
        self._collected[kind] = len(self._confirmed[kind])
        return waiting

    def _open_events(self, kind: Literal["throw", "catch", "drop"]) -> list[float]:
        """Events of the open streak. Each confirmation belongs to at most one.

        Count through the decision clock, including a final fit landing beyond
        the video.
        """
        if self._run_start is None:
            return []
        return [t for t in self._unsaved(kind) if t >= self._run_start]

    @property
    def current_streak(self) -> int:
        """HUD count using the same attribution as completed records."""
        return len(self._open_events("catch"))

    def _close_run(self, reason: Literal["close", "finalize"]) -> None:
        assert self._run_start is not None
        catches = self._open_events("catch")
        self._run_records.append(RunRecord(
            start_t=self._run_start, end_t=self._now, catches=len(catches),
            throws=len(self._open_events("throw")), drops=len(self._open_events("drop")),
            end_reason=reason, last_catch_t=max(catches, default=None),
        ))
        for waiting in (*self._unsaved_flights.values(), self._unsaved_drops):
            waiting.clear()
        self._paired_approaches.clear()
        self._run_start = None
        self._pending_close_t = None

    @property
    def _silence_s(self) -> float:
        """How long a streak goes without a flight before it closes."""
        return self.cfg.freeze_s + self.RUN_CLOSE_DEBOUNCE_S

    def _closed_owner(self, kind: Literal["throw", "catch", "drop"], t: float) -> int | None:
        """The closed streak that an event confirmed after its close belongs to.

        The next streak can already be open. An event before a streak's
        silence goes to that streak. A catch or drop during the silence goes
        to the open streak if that one had started, else to the closed one. A
        throw during the silence can start a streak that is not open yet. An
        event outside every streak counts in the session total only.
        """
        spans = [i for i, r in enumerate(self._run_records) if r.start_t <= t <= r.end_t]
        flying = [i for i in spans if t <= self._run_records[i].end_t - self._silence_s]
        if flying:
            return flying[0]
        if kind != "throw" and spans and (self._run_start is None or t < self._run_start):
            return spans[-1]
        return None

    def _save_late_events(self) -> None:
        """Move each event that belongs to a closed streak into its record.

        drop_freeze_s outlasts the close of a streak whose last ball fell. A
        catch or throw is late when only a later window finds its flight, or
        finds enough flights around it to call them a run.
        """
        for kind, field in (("throw", "throws"), ("catch", "catches"), ("drop", "drops")):
            waiting = self._unsaved(kind)
            for t in tuple(waiting):
                owner = self._closed_owner(kind, t)
                if owner is None:
                    continue
                record = self._run_records[owner]
                update = {field: getattr(record, field) + 1}
                if kind == "catch":
                    update["last_catch_t"] = t if record.last_catch_t is None else max(t, record.last_catch_t)
                self._run_records[owner] = record.model_copy(update=update)
                waiting.remove(t)

    def finalize(self) -> RealtimeState:
        if not self._finalized:
            self._analyze(freeze=-1.0, drop_freeze=-1.0)  # horizon past the end
            if self._run_start is not None:
                # Force-close bypasses the debounce in _analyze (finalize
                # confirms everything pending, unconditionally) -- so it must
                # also patch _last_state itself: _analyze already built this
                # frame's snapshot with the run still open (the debounce
                # hadn't committed yet), and _state() below only refreshes
                # `t`, not the fields this closing actually changes.
                self._close_run("finalize")
                self._last_state = self._last_state.model_copy(update={
                    "runs_completed": len(self._run_records),
                    "run_active": False,
                    "catches_current_run": 0,
                })
            self._pending_catches.clear()
            self._finalized = True
        return self._state()

    def _analyze(self, *, freeze: float, drop_freeze: float) -> None:
        t0 = time.perf_counter()
        use_members = self.cfg.catch_matching in ("shared", "carry", "paired")
        token = record_members.set(use_members or self.check_lift is not None)
        self._memory.next_window()
        remembered = step_memory.set(self._memory)
        try:
            rejected: list[Arc] = []
            options = {}
            if self.check_parallel:
                options["rejected_parallel"] = rejected
            if self.cfg.catch_matching in ("persistent", "paired"):
                options["join_short_falls"] = True
            session = analyze_detections(
                list(self._buffer), self.cfg.analyze, whole_recording=False, **options,
            )
        finally:
            step_memory.reset(remembered)
            record_members.reset(token)

        # Left-edge guard: any arc whose t_start is within edge_pad of the
        # window's trailing cut (`left_edge = now - window_s`, matching
        # feed()'s own eviction rule -- NOT `buffer[0].t`, which stays
        # pinned at the stream's own start for the whole first window_s
        # seconds and would falsely flag every early-session arc as
        # "truncated" before feed() has ever evicted anything) had its early
        # history trimmed by the sliding buffer before this cycle's
        # extraction ever ran. Its fitted coefficients (and anything derived
        # from it: crossing times, floor-descent signals) reflect a
        # tail-only fit, not the ball's real trajectory. window_s (8s) is
        # far longer than a real arc's flight+freeze lag (~2.6s), so a
        # genuine event is always confirmed from a still-full,
        # non-truncated fit several cycles before its arc could ever reach
        # this edge -- discarding events/drops sourced from a truncated arc
        # therefore never loses a real confirmation, only a corrupted
        # re-derivation of one that already landed.
        #
        # Deliberately NOT implemented as "drop the arc and re-run
        # segment_runs/detect_drops on what's left": measured (see the
        # findings doc's §9 evidence appendix) that this footage can have as
        # few as 2-5 arcs in a full 8s window (a slow real cascade, not this
        # module's fast synthetic-test cadence), so removing even one arc
        # routinely drops the group below segment_runs' min_arcs=3 gate and
        # wipes out run recognition entirely -- worse than the bug it was
        # meant to fix. Filtering the DERIVED events/drops list is enough:
        # it can only ever remove a confirmation, never fabricate one.
        left_edge = self._now - self.cfg.window_s
        truncated_ids = {
            a.id for a in session.arcs
            if a.t_start < left_edge + self.cfg.edge_pad - _CLOCK_EPS_S
        }

        # Hand-line EMA (see RealtimeConfig.hand_line_ema_alpha's docstring
        # for the measured jitter this smooths).
        if session.arcs:
            raw_hand = session.hand_line_y
            self._hand_line_ema = (
                raw_hand if self._hand_line_ema is None
                else self.cfg.hand_line_ema_alpha * raw_hand
                + (1.0 - self.cfg.hand_line_ema_alpha) * self._hand_line_ema
            )
        hand_line = self._hand_line_ema if self._hand_line_ema is not None else session.hand_line_y

        # E2: ONE hand line drives EVERY derivation this cycle, not just
        # derive_events. Before this fix, session.runs/session.drops came
        # from analyze_detections' RAW per-window estimate (analyze.py's
        # _events_from_arcs, called with no override) while throws/catches
        # below used the EMA line -- so an arc landing in the straddle band
        # between the two lines could be a witnessed catch per one line AND
        # an independent drop candidate per the other, an invariant offline
        # can never violate (it only ever has one line). Re-running the
        # post-extraction tail on the EMA line is cheap (no re-extraction;
        # see _events_from_arcs's docstring for why this is the one shared
        # code path rather than a realtime-only reimplementation) -- the
        # mild cost of computing it twice per cycle (once raw inside
        # analyze_detections above, once more here on the EMA line) is
        # deliberately accepted to keep arc extraction single-sourced.
        ema_session = (
            _events_from_arcs(session.arcs, session.meta["t_last"], self.cfg.analyze,
                               hand_line_override=hand_line)
            if session.arcs else session
        )

        throws, catches = derive_events(session.arcs, hand_line)
        # E1: gate the sticky-open liveness signal (below) to arcs that
        # actually produced a derived throw -- i.e. apex cleared the hand
        # line -- computed BEFORE the truncation filter so it reflects
        # every event-bearing arc in the window, truncated or not.
        seen_from = {a.id: a.t_start for a in session.arcs}
        landings = {e.arc_id: e.t for e in catches}
        launches = {
            e.arc_id: min(max(e.t, seen_from[e.arc_id]), landings.get(e.arc_id, float("inf")))
            for e in throws
        }
        self._throw_seen = {e.t: launches[e.arc_id] for e in throws}
        run_arc_ids = {aid for run in ema_session.runs for aid in run.arc_ids}

        throws = [e for e in throws if e.arc_id not in truncated_ids]
        # E3: live must only confirm catches offline would also count.
        # Offline's parity reference (sum of Run.catches, runs.py:96) counts
        # only catches whose arc belongs to a segmented, min_arcs-gated run
        # -- but live used to confirm EVERY derived catch regardless of run
        # membership. Sub-min_arcs activity (warm-up tosses, an isolated
        # throw-catch between runs) is real detector output that
        # contributes nothing offline, so confirming it live silently
        # inflated catches_total relative to the parity contract (measured:
        # a clean 2-throw stream gives offline 0 run-catches vs live's old
        # catches_total=2). `run_arc_ids` reflects the CURRENT window's
        # segment_runs groups (any run recognized in this window, live or
        # not), matching offline's inclusion of every surviving run's
        # catches, not just the currently-open one.
        catches = [
            e for e in catches
            if e.arc_id not in truncated_ids and e.arc_id in run_arc_ids
        ]
        # A drop with arc_id=None is never emitted by detect_drops today,
        # but the type allows it (DropEvent.arc_id: int | None) -- treat
        # "no arc to check" as "not truncated" rather than crashing.
        drops = [
            d for d in ema_session.drops
            if d.arc_id is None or d.arc_id not in truncated_ids
        ]

        # A ball that comes to rest in the hand before slipping can
        # leave a separate low fit outside the segmented run.
        if self.check_slip and not drops:
            possible = []
            for arc in session.arcs:
                if (isinstance(arc, SupportedArc) and arc.id not in run_arc_ids
                        and arc.id not in truncated_ids):
                    slip = self.check_slip(arc, self._issued_flights["catch"], self._buffer)
                    if slip is not None and not any(
                        arc.t_start - self.cfg.event_match_tol <= old.t <= arc.t_end
                        and abs(slip.x - old.x) <= self.cfg.analyze.link_max_dist
                        for old, _ in self._issued_drops
                    ):
                        possible.append(slip)
            if len(possible) == 1:
                drops.extend(possible)

        if self.capture_drop_candidates:
            self._analysis_sequence += 1
            by_id = {a.id: a for a in session.arcs}
            self.drop_candidate_snapshot = dict(
                sequence=self._analysis_sequence,
                candidates=[dict(
                    estimated_event_t=d.t, x=d.x, local_arc_id=d.arc_id,
                    signals=list(d.signals),
                    identity="window_local_arc_not_physical_ball",
                    fit_member_lineage="unavailable",
                    sparse_support=(by_id[d.arc_id].n_points < 10
                                    if d.arc_id in by_id else None),
                    support=(dict(t_start=by_id[d.arc_id].t_start,
                                  t_end=by_id[d.arc_id].t_end,
                                  n_points=by_id[d.arc_id].n_points,
                                  ay=by_id[d.arc_id].ay, by=by_id[d.arc_id].by,
                                  cy=by_id[d.arc_id].cy, bx=by_id[d.arc_id].bx,
                                  cx=by_id[d.arc_id].cx, rmse=by_id[d.arc_id].rmse)
                             if d.arc_id in by_id else None),
                ) for d in drops],
            )

        self.pending_catch_times = ()
        if self.cfg.catch_matching in ("flight", "carry", "paired"):
            by_id = {a.id: a for a in session.arcs}
            thrown, caught = ([_CatchObservation(e, by_id[e.arc_id], hand_line, self._source_frame,
                                                 self._now) for e in events]
                              for events in (throws, catches))
            if self.cfg.catch_matching in ("carry", "paired"):
                # IDs identify fits only inside this window. Exclude their
                # pending events and previews. Earlier confirmations stand.
                carries = self._carry_ids(thrown, caught)
                thrown = [o for o in thrown if o.arc.id not in carries]
                caught = [o for o in caught if o.arc.id not in carries]
            if self._paired_decisions:
                # A video decision (extra landing or visible escape) survives
                # a refit even after the frames age out. Only match the same
                # flight's samples, never another reception in the same hand.
                self._paired_decisions = [
                    a for a in self._paired_decisions if a.t_end >= left_edge - _CLOCK_EPS_S
                ]
                caught = [o for o in caught if not any(
                    self._same_members(a, o.arc) for a in self._paired_decisions
                )]
            self._confirm_flights("throw", thrown, self._now - freeze)
            accepted = self._confirm_flights(
                "catch", caught, self._now - freeze, current_throws=thrown,
            )
            if drops:
                self._paired_approaches.clear()
            elif self.cfg.catch_matching == "paired":
                horizon = self._now - freeze
                if freeze < 0:
                    extra = self._finish_crossing_gap(ema_session, horizon)
                else:
                    extra = self._relink_run_gap(ema_session, caught, accepted, horizon)
                    self._remember_approaches(caught, horizon)
                if extra:
                    accepted.extend(range(len(caught), len(caught) + len(extra)))
                    caught.extend(extra)
                    accepted.sort(key=lambda i: caught[i].event.t)
                    # A longer descent replaces its own short fit. A
                    # previously missing flight has a new window ID.
                    by_id.update((o.arc.id, o.arc) for o in extra)
                    session.arcs = list(by_id.values())
            if self.preview_catches:
                pending = [
                    o for o in caught if o.event.t > self._now - freeze + _CLOCK_EPS_S
                    and not any(self._same_event(o, k) for k in self._issued_flights["catch"])
                ]
                if self.cfg.catch_matching == "paired":
                    pending = [
                        pending[i] for i in self._paired_indices(
                            pending, range(len(pending)), thrown, preview=True,
                        )
                    ]
                self._update_preview([(o.event.t, o.arc.t_end) for o in pending])
            if self.on_catch_confirmed is not None:
                for index in accepted:
                    self.on_catch_confirmed(caught[index].event, caught[index].arc, hand_line)
        elif self.cfg.catch_matching == "persistent":
            self._confirm("throw", [e.t for e in throws], self._now - freeze)
            observations = self._confirm_persistent_catches(
                catches, session.arcs, hand_line, self._now - freeze, drops=drops,
            )
            if self.on_catch_confirmed is not None:
                for observation in observations:
                    self.on_catch_confirmed(
                        observation.event, observation.arc, observation.hand_line,
                    )
        else:
            self._confirm("throw", [e.t for e in throws], self._now - freeze)
            # A moving hand line can shift the crossing of an unchanged fit
            # beyond the time tolerance. Arc IDs are local to each window.
            arc_by_id = {a.id: a for a in session.arcs}
            if use_members:
                self._issued_arcs = [a for a in self._issued_arcs
                                     if a.t_end >= self._now - self.cfg.window_s]
            candidates = []
            for event in catches:
                arc = arc_by_id[event.arc_id]
                fit = (arc.t_start, arc.t_end, arc.ay, arc.by, arc.cy, arc.bx, arc.cx)
                if fit in self._confirmed_catch_fits:
                    continue
                if use_members and any(self._same_members(old, arc) for old in self._issued_arcs):
                    continue
                candidates.append((event, arc, fit))
            times = [event.t for event, _, _ in candidates]
            accepted = self._confirm("catch", times, self._now - freeze)
            # Only prior cycles suppress matches. Preserve same-cycle pairs.
            if use_members:
                # Callbacks and returned state may expose mutable fits.
                self._issued_arcs.extend(candidates[i][1].model_copy() for i in accepted)
            self._confirmed_catch_fits.update(candidates[i][2] for i in accepted)
            if self.preview_catches:
                self._update_preview([
                    (event.t, arc.t_end) for event, arc, _ in candidates
                    if event.t > self._now - freeze + _CLOCK_EPS_S
                    and not any(abs(event.t - c) <= self.cfg.event_match_tol
                                for c in self._confirmed["catch"])
                ])
            if self.on_catch_confirmed is not None:
                for index in accepted:
                    event, arc, _ = candidates[index]
                    self.on_catch_confirmed(event, arc, hand_line)
        if drops:
            self._confirm_drops(drops, session.arcs, self._now - drop_freeze)

        # Run liveness: the naive `end_t > now - freeze` check is exactly
        # right for deciding whether to OPEN a new tracked run (it's
        # segment_runs' own, min_arcs-gated notion of "a real run exists").
        # But measured evidence (findings doc §9 evidence appendix) shows
        # this same check can flap false on an ALREADY-open run purely from re-extraction
        # noise at low arc density -- segment_runs re-derives the whole
        # arc/run graph from scratch every cadence tick, and at 2-5 arcs per
        # window (slow real cascades), losing or regrouping even one arc
        # between consecutive ticks can swing "one clearly live run" to "no
        # runs at all", with no left-edge truncation involved. Once a run is
        # already open, treat recent EVENT-BEARING arc activity (E1: an arc
        # that produced a derived throw -- apex cleared the hand line --
        # NOT any arc in the window at all) as proof the pattern is still
        # going, so a single from-scratch-re-extraction blip can't force a
        # false close -- only genuine silence (no throw-bearing arc
        # activity anywhere near `now`) still ends it. Before E1, ANY arc
        # counted, including sub-hand-line junk (a dropped ball bouncing on
        # the floor) that can never become a throw/catch/run -- a
        # domain-native source of continuous "activity" that bridged
        # arbitrarily long inter-run silences and merged two real runs into
        # one (reviewer's repro: a bounce chain filling a 3.0s gap between
        # two runs collapsed live's count from 2 to 1; offline unaffected).
        #
        # E6: liveness always uses cfg.freeze_s, a config-derived constant,
        # NOT the `freeze` parameter this call received -- finalize() passes
        # freeze=-1.0 for IMMEDIATE event confirmation (see _confirm's
        # horizon use just above), but reusing that same -1 here would make
        # `now - freeze == now + 1.0`, an unsatisfiable bound, for BOTH
        # `strict_live` and `recent_activity`. That silently prevented a run
        # from ever opening if its completing arcs only ever appeared in the
        # analyzer's very last window (never seen live during an earlier
        # periodic feed() cycle) -- the whole run would vanish from
        # runs_completed instead of being recognized and immediately
        # force-closed by finalize()'s own explicit close logic below.
        liveness_freeze = self.cfg.freeze_s
        live_horizon = self._now - liveness_freeze + _CLOCK_EPS_S
        strict_live = any(r.end_t > live_horizon for r in ema_session.runs)
        if self._run_start is None:
            live = strict_live
        else:
            recent_activity = any(
                a.t_end > live_horizon
                for a in session.arcs if a.id in launches
            )
            live = strict_live or recent_activity

        if live:
            # Live again: cancel any pending close outright. run_start is
            # left untouched when one was already open (the debounce below
            # never cleared it), so a flap-and-recover never mints a second
            # run identity or resets catches_current_run. A later window that
            # joins an earlier toss does not move the start either.
            self._pending_close_t = None
            if self._run_start is None:
                self._run_start = self._first_throw(
                    [r for r in ema_session.runs if r.end_t > live_horizon], seen_from, launches,
                )
        self._save_late_events()
        if not live and self._run_start is not None:
            if self._pending_close_t is None:
                self._pending_close_t = self._now
            elif self._now - self._pending_close_t > self.RUN_CLOSE_DEBOUNCE_S + _CLOCK_EPS_S:
                if (self.check_parallel and len(rejected) == 1 and not truncated_ids
                        and not self._unsaved_drops and self.cfg.catch_matching == "paired"):
                    self._check_last_landing(self.check_parallel(ema_session, rejected[0]), hand_line)
                self._close_run("close")

        if self.preview_motion:
            self.motion_cue = (
                recent_motion(ema_session, self._buffer, self.cfg.analyze, self._now)
                if self._run_start is not None else None
            )

        self._last_state = RealtimeState(
            t=self._now,
            catches_total=len(self._confirmed["catch"]),
            throws_total=len(self._confirmed["throw"]),
            drops_total=len(self._confirmed["drop"]),
            runs_completed=len(self._run_records),
            run_active=self._run_start is not None,
            catches_current_run=sum(
                1 for ct in self._confirmed["catch"]
                if self._run_start is not None and ct >= self._run_start
            ),
            hand_line_y=hand_line,
            window_arcs=session.arcs,
            last_analysis_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _ends_at_hand(self, arc: Arc, hand: float) -> bool:
        if not isinstance(arc, SupportedArc):
            return False
        # A single sample past contact can be the last glimpse of a slip.
        # Require the first arrival at hand height to end the descent.
        apex = arc.apex_t()
        arrivals = [t for t, _, y in arc._members if t > apex and y >= hand]
        if arrivals != [arc.t_end]:
            return False
        # A deflection may leave the fit entirely. Check the raw frame
        # history before letting a spare ball's launch witness the catch.
        return not any(arc.t_end < p.t <= arc.t_end + self.cfg.analyze.link_max_dt
                       and p.y >= hand for p in self._buffer)

    def _remember_approaches(self, caught: list[_CatchObservation], horizon: float) -> None:
        """Keep observed approaches for matching only, independent of the HUD."""
        self._paired_approaches = [
            a for a in self._paired_approaches if a.t_start >= self._now - self.cfg.window_s
        ]
        for obs in caught:
            arc = obs.arc
            if (horizon < obs.event.t <= self._now and isinstance(arc, SupportedArc)
                    and self._ends_at_hand(arc, obs.hand_line)
                    and len({t for t, _, _ in arc._members}) == arc.n_points
                    and not any(old.t_end == arc.t_end and self._same_members(arc, old)
                                for old in self._paired_approaches)):
                self._paired_approaches.append(arc)

    def _relink_run_gap(
        self, session: SessionResult, caught: list[_CatchObservation], accepted: list[int],
        horizon: float,
    ) -> list[_CatchObservation]:
        """Relink a gap bracketed by confirmed catches in one rolling run."""
        if len(session.runs) != 1 or len(accepted) != 1 or self._run_start is None:
            return []
        run = session.runs[0]
        following = caught[accepted[0]]
        # Only the newest ordinary confirmation can close a gap. An old
        # catch found late must not reopen the history of a later streak.
        history = sorted(
            (o for o in self._issued_flights["catch"][:-1] if o.event.t >= self._run_start),
            key=lambda o: o.event.t,
        )
        if len(history) < 6 or run.period_s is None or run.period_s <= 0:
            return []
        previous = history[-1]
        start, end = previous.event.t, following.event.t
        beats = round((end - start) / run.period_s)
        if beats < 2 or any(start <= t <= end for t in self._confirmed["drop"]):
            return []

        # A gap in the rhythm alone is not a reason to count anything.
        if following.arc.id not in run.arc_ids or not any(
            o.arc.id in run.arc_ids and self._same_members(previous.arc, o.arc) for o in caught
        ):
            return []
        if any(
            start < o.event.t < end and not self._same_event(previous, o)
            and not self._same_event(following, o) for o in caught
        ):
            return []
        hand = session.hand_line_y
        lost = [a for a in self._paired_approaches if start < a.t_end < end]
        if lost:
            token = record_members.set(True)
            try:
                additions = relink_crossing_gap(session, self._buffer, start, end, self.cfg.analyze, run=run)
            finally:
                record_members.reset(token)
            if len(additions) != beats - 1 or not all(self._ends_at_hand(a, hand) for a in additions):
                return []
            # An issued throw can still get its ordinary landing in a later
            # window. Do not replace that fit or move its confirmation earlier.
            if any(self._same_members(a, o.arc) for a in additions for o in self._issued_flights["throw"]):
                return []
            first = min(additions, key=lambda a: a.t_end)
            if not any(self._same_members(first, old) and first.t_end == old.t_end for old in lost):
                return []
        else:
            # With no earlier sighting at the hand, require an issued
            # launch whose own fit broke off well before the landing.
            if beats != 2:
                return []
            short = [
                a for a in session.arcs
                if isinstance(a, SupportedArc) and a.id in run.arc_ids and a.missed_fall_t is None
                and a.t_start < a.apex_t() < a.t_end
                and (roots := hand_line_crossings(a, hand)) and start < roots[1] < end
                and roots[1] - a.t_end > self.cfg.analyze.link_max_dt
                and any(o.arc.t_end == a.t_end and self._same_members(a, o.arc)
                        for o in self._issued_flights["throw"])
            ]
            if len(short) != 1:
                return []
            token = record_members.set(True)
            try:
                extended = finish_short_descent(session, self._buffer, short[0], self.cfg.analyze)
            finally:
                record_members.reset(token)
            if extended is None:
                return []
            additions = [extended]
        extra = self._confirm_gap_receptions(
            additions, hand, start, end, following, history, horizon, confirm_launches=False,
        )
        if extra:
            # Put this batch in callback order without touching earlier reports.
            batch = len(extra) + 1
            times = self._confirmed["catch"]
            times[-batch:] = sorted(times[-batch:])
            flights = self._issued_flights["catch"]
            flights[-batch:] = sorted(flights[-batch:], key=lambda o: o.event.t)
        return extra

    def _finish_crossing_gap(
        self, session: SessionResult, horizon: float,
    ) -> list[_CatchObservation]:
        """After ordinary confirmations, fill only a complete gap in one open cascade."""
        if len(session.runs) != 2 or session.drops or self._run_start is None:
            return []
        before, after = session.runs
        if not before.period_s or not after.period_s or before.end_t < self._run_start:
            return []
        hand = session.hand_line_y
        _, catches = derive_events(session.arcs, hand)
        first = next((e for e in catches if e.arc_id in after.arc_ids), None)
        if first is None or any(before.end_t <= t <= after.end_t for t in self._confirmed["drop"]):
            return []

        # Both sides must already have survived normal confirmation. A restart
        # cannot supply the missing beats of a different streak.
        prior = sorted(self._issued_flights["catch"], key=lambda o: o.event.t)
        following = next((o for o in prior if abs(o.event.t - first.t) <= self.cfg.event_match_tol
                          and abs(o.event.x - first.x) <= _SAME_PLACE), None)
        if following is None:
            return []
        history = [o for o in prior if self._run_start <= o.event.t < following.event.t]
        # Waiting to stop the camera can evict complete throws without
        # adding observations. For the stability check only, retain confirmed
        # catches from this run that left the window during that idle time.
        start = session.meta["t_last"] - self.cfg.window_s
        cutoff = self._now - self.cfg.window_s - _CLOCK_EPS_S
        # Matching remembers the original fit even after a crossing
        # correction. Exclude fits that splice two balls on one frame.
        earlier = tuple(
            o.arc for o in history
            if start <= o.event.t < cutoff and o.arc.t_end < cutoff
            and isinstance(o.arc, SupportedArc)
            and len({t for t, _, _ in o.arc._members}) == o.arc.n_points
        )
        joined = before.model_copy(update={
            "end_t": after.end_t, "arc_ids": before.arc_ids + after.arc_ids,
        })
        token = record_members.set(True)
        try:
            additions = relink_crossing_gap(
                session, self._buffer, before.end_t, first.t, self.cfg.analyze, run=joined, earlier=earlier,
            )
        finally:
            record_members.reset(token)
        return self._confirm_gap_receptions(
            additions, hand, before.end_t, first.t, following, history, horizon,
        )

    def _confirm_gap_receptions(
        self, additions: list[Arc], hand: float, start: float, end: float,
        following: _CatchObservation, history: list[_CatchObservation], horizon: float,
        *, confirm_launches: bool = True,
    ) -> list[_CatchObservation]:
        edge = self._now - self.cfg.window_s + self.cfg.edge_pad
        if not additions or any(a.t_start < edge or any(
                self._same_members(d, a) for d in self._paired_decisions) for a in additions):
            return []
        by_id = {a.id: a for a in additions}
        thrown, caught = ([_CatchObservation(e, by_id[e.arc_id], hand, self._source_frame,
                                             self._now) for e in events]
                          for events in derive_events(additions, hand))
        if (len(caught) != len(additions) or len(thrown) != len(additions)
                or not all(start < o.event.t < end for o in caught)
                or self._carry_ids(thrown, caught)):
            return []
        for obs in [*caught, following]:
            if not self._regular_cascade_support(obs, history):
                return []
            history.append(obs)

        # Earlier callbacks and the ordinary final pass stand. Keep the
        # additions together even if one landing fails a video check.
        accepted = self._confirm_flights(
            "catch", caught, horizon, current_throws=thrown, require_all=True,
        )
        if not accepted:
            return []
        if confirm_launches:
            self._confirm_flights("throw", thrown, horizon)
        return caught

    def _first_throw(self, runs: list[Run], seen_from: dict[int, float],
                     launches: dict[int, float]) -> float:
        """When the streak that these live runs belong to began.

        The window can still hold flights of the last streak, so only those
        that began after its last catch and after it went quiet count. A fit
        that saw only the fall can place the launch seconds before the ball was
        in view.
        """
        after = float("-inf")
        if self._run_records:
            last = self._run_records[-1]
            taken = last.start_t if last.last_catch_t is None else last.last_catch_t
            after = max(taken, last.end_t - self._silence_s)
        new = [launches[i] for r in runs for i in r.arc_ids if seen_from[i] > after]
        return min(new or [r.start_t for r in runs])

    def _check_last_landing(self, flight: Arc | None, hand: float) -> None:
        # Only after the decision to close. Keep this separate from time
        # and place matching, carry suppression, throw timing and liveness.
        if flight is None or self._run_start is None or flight.t_start < self._run_start:
            return
        _, catches = derive_events([flight], hand)
        if not catches:
            return
        event = catches[0]
        observation = _CatchObservation(event, flight, hand, self._source_frame, self._now)
        if (not self._confirmed["catch"] or event.t <= max(self._confirmed["catch"])
                or any(self._same_members(a, flight) for a in self._paired_decisions)
                or any(self._same_event(observation, prior) for prior in self._issued_flights["catch"])):
            return
        self._paired_decisions.append(flight.model_copy())
        self._confirmed["catch"].append(event.t)
        if self.on_catch_confirmed is not None:
            self.on_catch_confirmed(event, flight, hand)

    def _same_members(self, old: Arc, new: Arc) -> bool:
        """Use the points that built each fit, including both sides of the apex."""
        if not isinstance(old, SupportedArc) or not isinstance(new, SupportedArc):
            return False
        shared = old._members & new._members
        if 2 * len(shared) <= max(len(old._members), len(new._members)):
            return False
        times = {t for t, _, _ in shared}
        if len(times) < self.cfg.analyze.min_points:
            return False
        first, last = min(times), max(times)
        return (first < old.apex_t() < last and first < new.apex_t() < last
                and last - first >= self.cfg.analyze.min_duration)

    def _confirm(self, kind: str, times: list[float], horizon: float) -> list[int]:
        known = self._confirmed[kind]
        # E8: dedup only against events confirmed in PRIOR cycles (`prior`,
        # snapshotted before this call's loop starts) -- NOT against entries
        # this same call appends as it goes. `times` is the FULL set of
        # currently-derived event times for this window (re-derived from
        # scratch every cycle, so it naturally re-includes already-known
        # events alongside any new ones). Checking against `known` as it
        # mutated in-place used to treat the second of two real,
        # closely-spaced events as a "duplicate" of the first (added moments
        # earlier in the same call) and silently drop it -- snapshotting
        # `prior` fixes that specific same-call ordering bug regardless of
        # how same-cycle event times relate to each other.
        #
        # NOT asserted "by construction" that a single derive_events()/
        # detect_drops() pass never emits two synthetic times for the same
        # physical event: the findings doc's §9 evidence appendix measured
        # the opposite on real footage -- 2-5 mutually time-overlapping arc
        # candidates extracted per cycle for what offline recognizes as ONE
        # physical flight, each with a distinct arc id, so a single pass CAN
        # emit near-duplicate times for one physical event. What this fix
        # (and the measurement in tests/test_realtime.py's
        # test_confirm_does_not_dedup_within_same_cycle docstring, plan step
        # 4(c)) actually supports is the measured, narrower claim: no
        # same-cycle duplicate INFLATION has been observed attributable to
        # this ordering bug on the field replays this branch re-measures
        # (ss3_id_016 catches 209 -> 207 across this wave, not up) --
        # closely-spaced real catches/throws sit well clear of
        # event_match_tol on every fixture measured. The residual
        # cross-cycle over-count from overlapping arc candidates (§9) is a
        # separate, out-of-scope mechanism this snapshot fix does not reach.
        prior = list(known)
        accepted = []
        for index in sorted(range(len(times)), key=times.__getitem__):
            et = times[index]
            if et > horizon + _CLOCK_EPS_S:
                continue
            if any(abs(et - k) <= self.cfg.event_match_tol for k in prior):
                continue
            known.append(et)
            accepted.append(index)
        return accepted

    def _confirm_drops(self, drops: list[DropEvent], arcs: list[Arc], horizon: float) -> None:
        """Confirm each loss once, however its fit and hand crossing move."""
        # Keep simultaneous losses distinct. Only confirmations from
        # earlier cycles participate in duplicate detection.
        if self._saved_lifts:
            self._saved_lifts = {key: t for key, t in self._saved_lifts.items()
                                 if t >= self._now - self.cfg.window_s}
        prior = [(d, k) for d, k in self._issued_drops if d.t >= self._now - 2 * self.cfg.window_s]

        def reported(drop: DropEvent, fall: _CatchObservation | None) -> bool:
            # A moving hand line or a refit can shift the miss of one flight
            # beyond event_match_tol. Arc IDs are local to this window.
            return any(
                abs(drop.t - d.t) <= self.cfg.event_match_tol and abs(drop.x - d.x) <= _SAME_PLACE
                or fall is not None and k is not None and self._same_flight(fall, k)
                for d, k in prior)

        by_id = {a.id: a for a in arcs}
        accepted: list[tuple[DropEvent, _CatchObservation | None]] = []
        for drop in drops:
            arc = by_id.get(drop.arc_id) if drop.arc_id is not None else None
            fall = None if arc is None else _CatchObservation(
                drop, arc, arc.y_at(drop.t), self._source_frame, self._now)
            if drop.t <= horizon + _CLOCK_EPS_S and not reported(drop, fall):
                if (self.check_lift is not None and isinstance(arc, SupportedArc)
                        and drop.signals == ["floor_descent", "periodicity_collapse"]):
                    # Once settled, a later throw or occlusion must not
                    # resurrect the same loss. Only reuse exact fit support.
                    if arc._members in self._saved_lifts:
                        continue
                    if self.check_lift(arc, drop.t, self._buffer):
                        self._saved_lifts[arc._members] = arc.t_end
                        continue
                if (self.cfg.catch_matching == "paired" and isinstance(arc, SupportedArc)
                        and drop.signals == ["floor_descent", "periodicity_collapse"]):
                    losses = [k.arc for d, k in prior if k is not None
                              and arc.t_start < d.t < drop.t and k.arc.t_end < arc.t_end]
                    # Only finalize() advances the horizon past now. Two
                    # losses can then be flushed together in miss-time order.
                    # A deeper fall may witness a save, never a duplicate.
                    pending = [
                        k.arc for d, k in accepted
                        if k is not None and isinstance(k.arc, SupportedArc)
                        and arc.t_start < d.t < drop.t and k.arc.t_end < arc.t_end
                        and k.arc._members.isdisjoint(arc._members)
                    ] if horizon > self._now else []
                    cfg = self.cfg.analyze
                    if (losses or pending) and held_after_loss(
                        cluster_detections(self._buffer, merge_dist=cfg.cluster_merge_dist),
                        arcs, arc, losses, pending=pending, now=self._now, clock_eps_s=_CLOCK_EPS_S,
                        tol=cfg.resid_tol, max_dt=cfg.link_max_dt,
                    ):
                        continue
                accepted.append((drop, fall))
        self._issued_drops = prior + [
            (drop.model_copy(), None if fall is None else fall._replace(arc=fall.arc.model_copy()))
            for drop, fall in accepted]
        for drop, fall in sorted(accepted, key=lambda a: a[0].t):
            self._confirmed["drop"].append(drop.t)
            # A streak can start with the first sight of a ball that had
            # already passed the hands. Its miss belongs to that streak.
            self._unsaved_drops.append(drop.t if fall is None else max(drop.t, fall.arc.t_start))

    def _carry_ids(self, thrown: list[_CatchObservation], caught: list[_CatchObservation]) -> set[int]:
        """Find a weak rise joined across an unwitnessed apex to a slowing hand."""
        carries: set[int] = set()
        # Extraction can lose a supporting flight for one cycle. A previously
        # confirmed observation still witnesses its original samples, even
        # when the current window reuses its ID for another fit.
        launches = thrown + self._issued_flights["throw"]
        landings = list(self._issued_flights["catch"])
        for obs in sorted(caught, key=lambda o: o.event.t):
            if self._is_carry(obs, launches, landings):
                carries.add(obs.arc.id)
            else:
                landings.append(obs)
        return carries

    def _is_carry(self, obs: _CatchObservation, launches: list[_CatchObservation],
                  landings: list[_CatchObservation]) -> bool:
        cfg = self.cfg.analyze
        arc = obs.arc
        if not isinstance(arc, SupportedArc):
            return False
        top = arc.apex_t()
        up = [p for p in arc._members if p[0] <= top]
        fall: dict[float, list[float]] = {}
        for t, _, y in arc._members:
            if t > top:
                fall.setdefault(t, []).append(y)
        if not up or len(fall) < max(3, cfg.min_points):
            return False
        first = min(fall)
        if first - max(t for t, _, _ in up) <= cfg.link_max_dt or max(fall) - first < cfg.min_duration:
            return False
        # A landing at the start of the descent can explain later hand
        # motion. Don't use a fit already rejected in this window.
        if not any(o.arc.apex_t() < arc.t_start
                   and top < o.event.t < obs.event.t
                   and abs(o.event.t - first) <= self.cfg.event_match_tol
                   and abs(o.event.x - arc.x_at(o.event.t)) <= _SAME_PLACE for o in landings):
            return False
        # Multiple boxes at one instant don't establish upward motion.
        # Keep a rise witnessed in two frames outside the apex tolerance,
        # even where two paths cross. Never extrapolate the other flight.
        rise = [(t, x, y) for t, x, y in up if y > arc.apex_y() + cfg.resid_tol]
        if len({t for t, _, _ in rise}) != 1:
            return False
        if not any(self._explains_rise(o.arc, arc, rise) for o in launches):
            return False
        # A free ball accelerates downwards. Give each source timestamp
        # one vote, regardless of the number of overlapping detector boxes.
        times = sorted(fall)
        coeff, _, rank, *_ = np.polyfit(np.asarray(times) - first, [median(fall[t]) for t in times],
                                         2, full=True)
        # Require a measurable shortfall from the initial constant-velocity
        # projection. Small errors in box centers can flip the sign alone.
        return rank == 3 and -coeff[0] * (times[-1] - first)**2 > cfg.resid_tol

    def _explains_rise(self, other: Arc, arc: Arc, rise: list[tuple[float, float, float]]) -> bool:
        """A higher, overlapping flight was observed at the same instant."""
        t = rise[0][0]
        if not (isinstance(other, SupportedArc) and other.t_start < t
                and arc.apex_t() < other.apex_t() <= other.t_end and other.apex_y() < arc.apex_y()):
            return False
        if not any(s == t for s, _, _ in other._members):
            return False
        return all(max(abs(x - other.x_at(t)), abs(y - other.y_at(t))) <= self.cfg.analyze.resid_tol
                   for _, x, y in rise)

    def _interleaved_descent(self, whole: SupportedArc, tail: SupportedArc) -> bool:
        """Can the two sets of observations describe a single noisy ball?"""
        whole_times = {t for t, _, _ in whole._members}
        tail_times = {t for t, _, _ in tail._members}
        if whole_times & tail_times:
            return False
        # Allow one close pair of boxes within each fit at a crossing.
        # Repeated pairs or well-separated centers suggest two balls.
        spread = 0.
        for arc, times in ((whole, whole_times), (tail, tail_times)):
            points = sorted(arc._members)
            if len(points) - len(times) > 1:
                return False
            if any(hypot(x - u, y - v) > self.cfg.analyze.cluster_merge_dist
                   for (t, x, y), (s, u, v) in pairwise(points) if t == s):
                return False
            spread += max(hypot(x - arc.x_at(t), y - arc.y_at(t)) for t, x, y in points)
        # Even nearby paths can be distinct if both fits are precise.
        return all(hypot(whole.x_at(t) - tail.x_at(t), whole.y_at(t) - tail.y_at(t)) <= spread
                   for t in whole_times | tail_times if tail.t_start <= t <= whole.t_end)

    def _split_descent(
        self, obs: _CatchObservation, caught: list[_CatchObservation],
        *, crossing: Detection | None = None, pending: list[_CatchObservation] | None = None,
    ) -> bool:
        """An apex-spanning fit and a falling fragment can share one landing."""
        tail = obs.arc
        if not isinstance(tail, SupportedArc) or not tail._members or tail.apex_t() >= tail.t_start:
            return False
        cfg = self.cfg.analyze
        for other in caught:
            whole = other.arc
            if not (isinstance(whole, SupportedArc)
                    and whole.t_start < whole.apex_t() < tail.t_start < whole.t_end < tail.t_end
                    and abs(obs.event.t - other.event.t) <= self.cfg.event_match_tol
                    and abs(obs.event.x - other.event.x) <= cfg.resid_tol):
                continue
            if len({t for t, _, _ in whole._members if t > tail.t_start}) < 2:
                continue
            points = sorted(whole._members | tail._members)
            if len(points) < 3 or any(b[0] - a[0] > cfg.link_max_dt for a, b in pairwise(points)):
                continue
            early = obs.event.t < other.event.t
            if early:
                # A short fit can predict an earlier landing. Discard it
                # only on the next beat of an established cascade.
                history = self._issued_flights["catch"]
                if pending:
                    history = [*history, *(o for o in pending if o.event.t < obs.event.t)]
                if not self._regular_cascade_support(other, history):
                    continue
                if not self._interleaved_descent(whole, tail):
                    continue
            else:
                if not self._same_apex(obs, other, _SAME_APEX_TIME):
                    continue
                if any(a[0] == b[0] for a, b in pairwise(points)):
                    continue
                if any(max(abs(whole.x_at(t) - tail.x_at(t)), abs(whole.y_at(t) - tail.y_at(t)))
                       > cfg.resid_tol for t, _, _ in points if tail.t_start <= t <= whole.t_end):
                    continue
            # Only test the joint fit. The apex-spanning report keeps its
            # trajectory, contact time and confirmation clock.
            joint = fit_arc(np.array([(*p, 1.) for p in points]))

            def on_path(t: float, x: float, y: float) -> bool:
                return max(abs(joint.x_at(t) - x), abs(joint.y_at(t) - y)) <= cfg.resid_tol

            if not all(on_path(*p) for p in points):
                continue
            if early:
                # Compare the extrapolated apex with the observed joint path.
                # Both original fits must follow it throughout their support.
                if joint.ay <= 0 or not whole.t_start < joint.apex_t() < tail.t_start:
                    continue
                combined = other._replace(arc=joint)
                if not all(self._same_apex(o, combined, _SAME_APEX_TIME) for o in (obs, other)):
                    continue
                if not all(on_path(t, a.x_at(t), a.y_at(t))
                           for a in (whole, tail) for t, _, _ in a._members):
                    continue
            # For an early landing, the only extra center allowed on the
            # joint path is a witnessed crossing with a known rising ball.
            if crossing is not None and not on_path(crossing.t, crossing.x, crossing.y):
                continue
            extra = {d.t for d in self._buffer if d is not crossing and tail.t_start <= d.t <= tail.t_end
                     and d.confidence > 0 and on_path(d.t, d.x, d.y)
                     and (d.t, d.x, d.y) not in whole._members
                     and (d.t, d.x, d.y) not in tail._members}
            if not extra or (not early and len(extra) == 1):
                return True
        return False

    def _shared_approach(
        self, whole: SupportedArc, tail: SupportedArc, start: float, end: float,
        *, lookahead: float = 0.,
    ) -> list[Detection]:
        """One observed center per frame on both paths, falling toward the hand."""
        cfg = self.cfg.analyze
        approach: list[Detection] = []
        for d in self._buffer:
            if not (start <= d.t <= end + lookahead and d.confidence > 0):
                continue
            close = [max(abs(d.x - a.x_at(d.t)), abs(d.y - a.y_at(d.t))) <= cfg.resid_tol
                     for a in (whole, tail)]
            if not any(close):
                continue
            # A continuation past the crossing can be a second arrival.
            key = (d.t, d.x, d.y)
            if (d.t > end or not all(close)
                    or (key not in whole._members and key not in tail._members)):
                return []
            if approach:
                prev = approach[-1]
                if (d.frame_idx != prev.frame_idx + 1 or not 0 < d.t - prev.t <= cfg.link_max_dt
                        or d.y <= prev.y):
                    return []
            approach.append(d)
        return approach

    def _observed_crossing(self, obs: _CatchObservation, other: _CatchObservation) -> bool:
        """A second fit may see a crossing the first can only extrapolate."""
        whole, tail = obs.arc, other.arc
        if not (isinstance(whole, SupportedArc) and isinstance(tail, SupportedArc)
                and whole.t_start < whole.apex_t() < tail.t_start < whole.t_end
                and tail.apex_t() < tail.t_start and whole.t_end < obs.event.t
                and abs(obs.event.x - other.event.x) <= self.cfg.analyze.resid_tol
                and self._regular_cascade_support(obs, self._issued_flights["catch"])):
            return False
        overlap = {t for t, _, _ in whole._members if t > tail.t_start}
        if len(tail._members) < 2 or len(overlap) < 2:
            return False
        # A short descent has an unreliable extrapolated apex. Instead
        # require both crossings between the same two observed positions.
        (before, _, y0), (after, _, y1) = sorted(tail._members)[-2:]
        if not (y0 < obs.hand_line <= y1 and whole.t_end < before
                and before < obs.event.t <= after and before < other.event.t <= after):
            return False
        if not self._interleaved_descent(whole, tail):
            return False

        # Account for the entire approach. Every sample must agree with
        # both fits, with no second position or missing frame at the hand.
        support = {p for p in whole._members if p[0] >= tail.t_start} | tail._members
        approach = self._shared_approach(whole, tail, tail.t_start, after)
        return len(approach) == len(support)

    def _one_landing_after_overlap(
        self, fragment: _CatchObservation, full: _CatchObservation,
    ) -> bool:
        """Two fits switch between samples of the same ball as another rises away."""
        tail, whole = fragment.arc, full.arc
        cfg = self.cfg.analyze
        if not (isinstance(whole, SupportedArc) and isinstance(tail, SupportedArc)
                and whole.t_start < whole.apex_t() < tail.t_start < whole.t_end
                and tail.apex_t() < tail.t_start and len(tail._members) >= 2
                and abs(fragment.event.x - full.event.x) <= cfg.resid_tol
                and self._same_apex(fragment, full, _SAME_APEX_TIME)
                and self._regular_cascade_support(full, self._issued_flights["catch"])):
            return False
        # The fragment reaches the hand. The full fit is still just above it.
        (before, _, y0), (end, _, y1) = sorted(tail._members)[-2:]
        if not (whole.t_end < before < fragment.event.t <= end < full.event.t
                and y0 < fragment.hand_line <= y1 and full.event.t - end <= cfg.link_max_dt
                and 0 <= full.hand_line - whole.y_at(end) <= cfg.resid_tol):
            return False

        # Start where the fits last picked up two different positions at once.
        points = sorted(whole._members | tail._members)
        start = max((a[0] for a, b in pairwise(points) if a[0] == b[0]), default=None)
        if start is None or start < tail.t_start or end - start < cfg.min_duration:
            return False
        approach = self._shared_approach(whole, tail, start, end, lookahead=cfg.link_max_dt)
        if len(approach) < cfg.min_points or approach[0].t != start or approach[-1].t != end:
            return False
        # The full fit must pick up the same falling ball again after the
        # fragment has followed it. A handoff alone could be two arrivals.
        keys = [(d.t, d.x, d.y) for d in approach]
        if any(k in whole._members and k in tail._members for k in keys):
            return False
        on_full = [k in whole._members for k in keys]
        if not on_full[0] or not any(not a and b for a, b in pairwise(on_full)):
            return False

        return bool(self._crossing_rise(approach, points))

    def _crossing_rise(
        self, approach: list[Detection], points: list[tuple[float, float, float]],
    ) -> list[Detection]:
        cfg = self.cfg.analyze
        start, end = approach[0].t, approach[-1].t
        # Follow the higher ball separately through the crossing. If it
        # vanishes or another center could explain its motion, keep both.
        rows: dict[float, list[Detection]] = {}
        for d in self._buffer:
            if start <= d.t <= end and d.confidence > 0:
                rows.setdefault(d.t, []).append(d)
        rising: list[Detection] = []
        for ball in approach:
            above = [p for p in rows[ball.t] if p.y < ball.y]
            if rising:
                prev = rising[-1]
                above = [p for p in above if hypot(p.x - prev.x, p.y - prev.y) <= cfg.link_max_dist]
            else:
                above = [p for p in above if (p.t, p.x, p.y) in points]
            if len(above) != 1:
                return []
            rising.append(above[0])
        return rising if rising[0].y - rising[-1].y > cfg.resid_tol else []

    def _one_terminal_descent(
        self, fragment: _CatchObservation, full: _CatchObservation,
        throws: list[_CatchObservation] | None, pending: list[_CatchObservation], *, preview: bool,
    ) -> bool:
        """A crossing splits the final descent into two interleaved fits."""
        tail, whole = fragment.arc, full.arc
        cfg = self.cfg.analyze
        if not (isinstance(whole, SupportedArc) and isinstance(tail, SupportedArc)
                and whole.t_start < whole.apex_t() < tail.t_start < whole.t_end < tail.t_end
                and tail.apex_t() < tail.t_start and whole.bx * tail.bx > 0
                and whole.t_end < full.event.t < fragment.event.t
                and abs(fragment.event.x - full.event.x) <= cfg.resid_tol
                and self._now >= tail.t_end + cfg.link_max_dt):
            return False

        # The fits can take both centers on several frames, or the
        # short fit can borrow one point from a rising ball.
        points = sorted(p for p in whole._members | tail._members if p[0] >= tail.t_start)
        times = [a[0] for a, b in pairwise(points) if a[0] == b[0]]
        if not times or times[-1] >= whole.t_end:
            return False
        rising = set()
        if len(times) == 1:
            if not throws:
                return False
            history = self._issued_flights["catch"]
            launches = self._issued_flights["throw"]
            if preview:
                # A second beat can still be pending when the crossing
                # first appears. Use it for the hint only if its throw
                # was confirmed and the fit ended near the hand in rhythm.
                prior = sorted((o for o in pending if o.event.t < full.event.t),
                               key=lambda o: o.event.t)
                if len(prior) == 2:
                    first = prior[0]
                    if not (self._regular_cascade_support(first, history)
                            and any(self._same_members(o.arc, first.arc) for o in launches)
                            and abs(first.arc.y_at(first.arc.t_end) - first.hand_line) <= cfg.resid_tol):
                        return False
                    history = [*history, first]
            if not self._regular_cascade_support(full, history) and not self._pending_landing(
                full, launches, pending, history,
            ):
                return False
            rising = self._borrowed_rise(whole, tail, times[0], throws)
            if not rising:
                return False
        crossing: dict[float, list[Detection]] = {t: [] for t in times}
        approach: list[Detection] = []
        apex = whole.apex_t()
        for d in self._buffer:
            if not (apex <= d.t <= tail.t_end + cfg.link_max_dt and d.confidence > 0):
                continue
            key = d.t, d.x, d.y
            if key in rising:
                continue
            if d.t < tail.t_start:
                # A separate path visible before the short fit began.
                if (key not in whole._members
                        and hypot(d.x - tail.x_at(d.t), d.y - tail.y_at(d.t)) <= cfg.resid_tol):
                    return False
                continue
            # The two fits may each be off by one fitting tolerance.
            near = [max(abs(d.x - a.x_at(d.t)), abs(d.y - a.y_at(d.t))) <= 2 * cfg.resid_tol
                    for a in (whole, tail)]
            if not any(near):
                continue
            if d.t > tail.t_end or key not in points:
                return False
            if not rising and d.t in crossing:
                crossing[d.t].append(d)
            elif rising or d.t > times[-1]:
                if not all(near):
                    return False
                approach.append(d)
        if len(approach) < max(2, cfg.min_points) or approach[-1].t != tail.t_end:
            return False

        # One falling center through the approach, switching repeatedly
        # between fits. A single handoff could be two separate arrivals.
        owners = [(d.t, d.x, d.y) in whole._members for d in approach]
        if sum(a and not b for a, b in pairwise(owners)) < 2:
            return False

        if any(a.y >= b.y or not self._linked_centers(a, b) for a, b in pairwise(approach)):
            return False
        before, last = approach[-2:]
        if not (before.t < full.event.t and fragment.event.t - last.t <= last.t - before.t
                and abs(last.y - full.hand_line) <= cfg.resid_tol
                and all(abs(last.x - o.event.x) <= cfg.resid_tol for o in (full, fragment))):
            return False

        if any(last.t < d.t <= last.t + cfg.link_max_dt and d.confidence > 0
               and hypot(d.x - last.x, d.y - last.y) <= cfg.link_max_dist for d in self._buffer):
            return False

        if rising:
            return (len(approach) == len(points) - 1 and whole.t_end < before.t
                    and before.y < full.hand_line and fragment.event.t <= last.t)
        return self._same_rising_flight(whole, crossing, approach, points)

    def _borrowed_rise(
        self, whole: SupportedArc, tail: SupportedArc, t: float, throws: list[_CatchObservation],
    ) -> set[tuple[float, float, float]]:
        """Trace the opposing throw through a center claimed by the short fit."""
        cfg = self.cfg.analyze
        borrowed = [p for p in tail._members if p[0] == t]
        if len(borrowed) != 1 or not whole._members.isdisjoint(tail._members):
            return set()
        crossing = borrowed[0]
        incoming = whole._members | tail._members
        rises = [o.arc for o in throws if isinstance(o.arc, SupportedArc)
                 and o.arc.bx * whole.bx < 0
                 and o.arc.t_start < tail.t_start < t < o.arc.apex_t() < o.arc.t_end
                 and o.arc._members.isdisjoint(incoming)]
        if len(rises) != 1:
            return set()
        rise = rises[0]
        _, x, y = crossing
        if max(abs(x - rise.x_at(t)), abs(y - rise.y_at(t))) > cfg.resid_tol:
            return set()

        # Follow the descent continuously from the peak. A second
        # approach may already have been absorbed into the long fit.
        down = [d for d in self._buffer if d.confidence > 0 and d.t > whole.apex_t()
                and (d.t, d.x, d.y) in incoming and (d.t, d.x, d.y) != crossing]
        i = next((i for i, d in enumerate(down) if d.t == t), -1)
        if (not 2 <= i < len(down) - 2 or down[0].t >= tail.t_start
                or any(not self._linked_centers(a, b) for a, b in pairwise(down))):
            return set()

        # Require the opposing ball to rise for two steps on each
        # side of the borrowed point and pass above the falling ball.
        window = down[i - 2:i + 3]
        observed = rise._members | {crossing}
        up = [d for d in self._buffer if d.confidence > 0
              and window[0].t <= d.t <= window[-1].t and (d.t, d.x, d.y) in observed]
        if not (len(up) == len(window) and all(d.t == u.t for d, u in zip(window, up))
                and all(d.y < u.y for d, u in zip(window[:2], up[:2]))
                and all(d.y > u.y for d, u in zip(window[2:], up[2:]))
                and all(self._linked_centers(a, b) and a.y > b.y for a, b in pairwise(up))
                and hypot(down[i].x - x, down[i].y - y) <= cfg.resid_tol):
            return set()
        return {(d.t, d.x, d.y) for d in up}

    def _linked_centers(self, a: Detection, b: Detection) -> bool:
        cfg = self.cfg.analyze
        return (b.frame_idx == a.frame_idx + 1 and 0 < b.t - a.t <= cfg.link_max_dt
                and hypot(a.x - b.x, a.y - b.y) <= cfg.link_max_dist)

    def _same_rising_flight(
        self, whole: SupportedArc, crossing: dict[float, list[Detection]],
        approach: list[Detection], points: list[tuple[float, float, float]],
    ) -> bool:
        cfg = self.cfg.analyze
        # The other center must pass from below the descent to above
        # it. Two parallel descents can be followed by an unrelated rise.
        if any(len(pair) != 2 for pair in crossing.values()):
            return False
        pairs = [sorted(pair, key=lambda d: d.y) for pair in crossing.values()]
        if any(not self._linked_centers(a, b)
               for left, right in pairwise(pairs) for a in left for b in right):
            return False
        first = pairs[0][1]
        upper, lower = pairs[-1]
        if not (first.y > whole.y_at(first.t) + cfg.resid_tol
                and upper.y < whole.y_at(upper.t) and first.y > upper.y
                and self._linked_centers(lower, approach[0])):
            return False
        rising = self._crossing_rise([lower, *approach], points)
        if not rising:
            return False

        # A new throw can appear above two falling balls. Trace the
        # lower ball back before the crossing and require the same
        # rising flight on both sides.
        prefix = [first]
        for _ in range(cfg.min_points - 1):
            prev = prefix[-1]
            below = [d for d in self._buffer if self._linked_centers(d, prev)
                     and d.confidence > 0 and d.y > whole.y_at(d.t) + cfg.resid_tol]
            if len(below) != 1:
                return False
            prefix.append(below[0])
        path = [*reversed(prefix), *rising]
        arc = fit_arc(points_array(path))

        def follows(d: Detection) -> bool:
            return max(abs(d.x - arc.x_at(d.t)), abs(d.y - arc.y_at(d.t))) <= cfg.resid_tol

        return (arc.ay > 0 and arc.vy_at(upper.t) < 0 and arc.bx * whole.bx < 0
                and all(follows(d) for d in path)
                and all(any(follows(d) for d in pair) for pair in pairs[1:-1]))

    def _crossing_centers(
        self, others: list[SupportedArc], whole: SupportedArc, tail: SupportedArc,
        descent: dict[float, tuple[float, float]], history: list[_CatchObservation] | None,
        following: SupportedArc | None,
    ) -> set[tuple[float, float, float]]:
        """Follow one opposing flight from below the descent to above it."""
        opposing = [a for a in others if a.bx * whole.bx < 0
                    and a.t_start < tail.t_start < a.apex_t() < tail.t_end < a.t_end
                    and a._members.isdisjoint(whole._members | tail._members)]
        if len(opposing) != 1:
            return set()
        # Require a distinct observation at every step, including where
        # the balls pass close together. A projection could hide a second catch.
        samples = {p for p in opposing[0]._members if p[0] in descent}
        if len(samples) != len(descent) or {t for t, _, _ in samples} != descent.keys():
            return set()
        if tail.t_start not in descent or tail.t_end not in descent:
            return set()
        if min(samples)[2] <= descent[tail.t_start][1] or max(samples)[2] >= descent[tail.t_end][1]:
            return set()
        if history is not None:
            if not self._shared_peak(whole, tail, opposing[0], descent, samples, history, following):
                return set()
        elif not any(hypot(x - descent[t][0], y - descent[t][1]) <= self.cfg.analyze.resid_tol
                     for t, x, y in samples):
            return set()
        return samples

    def _shared_peak(
        self, whole: SupportedArc, tail: SupportedArc, rise: SupportedArc,
        path: dict[float, tuple[float, float]], samples: set[tuple[float, float, float]],
        history: list[_CatchObservation], following: SupportedArc | None,
    ) -> bool:
        """Trace a split near the peak through a crossing with the other ball."""
        cfg = self.cfg.analyze
        # Check from the preceding launch. A second ball can approach
        # outside the short fit or before either fit has a first sample.
        recent = [o.arc for o in sorted(history, key=lambda o: o.event.t)[-3:]]
        if len(recent) < 3 or not all(isinstance(a, SupportedArc) for a in recent):
            return False
        previous = recent[-1]
        if previous.t_start >= whole.t_start or previous.bx * whole.bx >= 0:
            return False
        known = (whole._members | rise._members).union(*(a._members for a in recent))
        if any((d.t, d.x, d.y) not in known for d in self._buffer
               if previous.t_start <= d.t < tail.t_start and d.confidence > 0):
            return False

        if following is not None:
            # With no reliable long-fit endpoint, account for every center
            # through the last frame, even outside the linking radius.
            incoming = whole._members | tail._members
            path_dets = [d for d in self._buffer if d.confidence > 0 and (d.t, d.x, d.y) in incoming]
            if (len(path_dets) != len(incoming)
                    or any(not self._linked_centers(a, b) for a, b in pairwise(path_dets))):
                return False
            known = known | tail._members | following._members
            if any((d.t, d.x, d.y) not in known for d in self._buffer
                   if tail.t_start <= d.t <= tail.t_end and d.confidence > 0):
                return False

        # A pair on the way up must fill a gap in the previous descent.
        paired = set()
        earlier = sorted(p for p in whole._members if p[0] < tail.t_start)
        for (t, x, y), (s, u, v) in pairwise(earlier):
            if t != s:
                continue
            if (t in paired or not previous.apex_t() < t < previous.t_end
                    or any(p[0] == t for p in previous._members)
                    or not any(hypot(a - previous.x_at(t), b - previous.y_at(t)) <= cfg.resid_tol
                               for a, b in ((x, y), (u, v)))):
                return False
            paired.add(t)

        # The fits must agree through the overlap. The other ball can
        # cross between frames, but its own path must stay continuous.
        down = sorted((t, x, y) for t, (x, y) in path.items())
        if (len(down) < max(3, cfg.min_points) or whole.apex_t() > down[1][0]
                or any(max(abs(whole.x_at(t) - tail.x_at(t)), abs(whole.y_at(t) - tail.y_at(t)))
                       > cfg.resid_tol for t in path if t <= whole.t_end)):
            return False
        up = [d for d in self._buffer if d.confidence > 0 and (d.t, d.x, d.y) in samples]
        if ([(d.t, d.x, d.y) for d in up] != sorted(samples)
                or any(not self._linked_centers(a, b) for a, b in pairwise(up))):
            return False
        for points in (down, sorted(samples)):
            fit = fit_arc(np.array([(*p, 1.) for p in points]))
            if fit.ay <= 0 or any(max(abs(fit.x_at(t) - x), abs(fit.y_at(t) - y)) > cfg.resid_tol
                                 for t, x, y in points):
                return False
        # At the instant the balls are level, they must be close in x
        # too. A throw across the room can also pass the same height.
        offsets = [d.y - path[d.t][1] for d in up]
        swaps = [i for i, (a, b) in enumerate(pairwise(offsets)) if a > 0 > b]
        if len(swaps) != 1 or not all(offsets):
            return False
        i = swaps[0]
        a, b = up[i:i + 2]
        fraction = offsets[i] / (offsets[i] - offsets[i + 1])
        dx = (1 - fraction) * (a.x - path[a.t][0]) + fraction * (b.x - path[b.t][0])
        return (tail.apex_t() < a.t < b.t < rise.apex_t() and abs(dx) <= cfg.resid_tol
                and a.y > b.y and path[a.t][1] < path[b.t][1])

    def _one_landing_before_return(
        self, fragment: _CatchObservation, full: _CatchObservation,
        flights: list[_CatchObservation], throws: list[_CatchObservation] | None = None,
        *, pending: list[_CatchObservation],
    ) -> bool:
        """Two fits straddle one last sample before a throw from the same hand."""
        tail, whole = fragment.arc, full.arc
        cfg = self.cfg.analyze
        history = self._issued_flights["catch"]
        crossed = whole.t_end < fragment.event.t <= tail.t_end < full.event.t
        if not (isinstance(whole, SupportedArc) and isinstance(tail, SupportedArc)
                and whole.bx * tail.bx > 0
                and (crossed or whole.t_end < full.event.t < tail.t_end < fragment.event.t)
                and abs(fragment.event.x - full.event.x) <= cfg.resid_tol):
            return False
        peak = whole.t_start < tail.t_start <= whole.apex_t() < tail.apex_t() < whole.t_end
        if peak:
            # The short fit has points on both sides of the peak.
            # Require a second, traceable flight through the crossing.
            if (crossed or not throws or not self._same_apex(full, fragment, _SAME_APEX_TIME)
                    or not whole._members.isdisjoint(tail._members)):
                return False
        elif not (whole.t_start < whole.apex_t() < tail.t_start < whole.t_end
                  and tail.apex_t() < tail.t_start and self._interleaved_descent(whole, tail)):
            return False

        # Require a single observed center, with each fit picking up
        # the path again after the other.
        path = sorted(tail._members | {p for p in whole._members if p[0] >= tail.t_start})
        owners = [p in whole._members for p in path]
        if sum(not a and b for a, b in pairwise(owners)) < 2:
            return False
        end, x, y = path[-1]
        before, _, y0 = path[-2]
        if crossed:
            # The fragment reaches the hand while the long fit is still
            # above it. Account for the other ball throughout the crossing.
            if not (whole.t_end < before < fragment.event.t and y0 < full.hand_line <= y
                    and 0 <= full.hand_line - whole.y_at(end) <= cfg.resid_tol
                    and full.event.t - end <= end - before):
                return False
        elif not (before < full.event.t and fragment.event.t - end <= end - before
                  and 0 < full.hand_line - y <= cfg.resid_tol):
            return False
        if (any(abs(x - o.event.x) > cfg.resid_tol for o in (full, fragment))
                or abs(y - tail.y_at(end)) > cfg.resid_tol):
            return False

        # A long fit can project below the hand while the observed ball
        # is still above it. Require a continuous, jointly fitted descent
        # from the peak, the opposing ball and a release back across the line.
        overshoot = abs(y - whole.y_at(end)) > cfg.resid_tol
        if overshoot and (crossed or peak or not throws or whole.y_at(end) <= full.hand_line
                          or not self._same_apex(full, fragment, _SAME_APEX_TIME)):
            return False
        # The preceding beat may still be pending when the session
        # stops. Count it as evidence only if we saw the throw land.
        pending_beat = not self._regular_cascade_support(full, history)
        if pending_beat:
            landing = self._pending_landing(full, self._issued_flights["throw"], pending, history)
            if landing is None:
                return False
            history = [*history, landing]

        # The short fit could have come from a second ball hidden
        # during the descent. Check its earlier path for a separate center.
        # For the observed crossing, keep even a diagonal offset within
        # the per-axis fitting tolerance.
        distance = max if crossed else hypot
        if any(whole.t_start <= d.t < tail.t_start and d.confidence > 0
               and (d.t, d.x, d.y) not in whole._members
               and distance(abs(d.x - tail.x_at(d.t)), abs(d.y - tail.y_at(d.t))) <= cfg.resid_tol
               for d in self._buffer):
            return False

        # An unrelated crossing must be accounted for by an observed
        # flight to the other hand, never just a projected position.
        centers = {t: (u, v) for t, u, v in path}
        others = [o.arc for o in flights if isinstance(o.arc, SupportedArc)
                  and o.arc.t_start < o.arc.apex_t() < o.arc.t_end
                  and abs(o.event.x - x) > cfg.link_max_dist]
        # A hand can dip between the last observation of the descent and
        # the first point of the next throw. Only retry a release that
        # fails the ordinary point-to-point check in _single_return.
        beat = full.event.t - max(o.event.t for o in history)
        dip = False
        if throws and not (crossed or peak or overshoot):
            first = next((d for d in self._buffer if end < d.t < end + beat and d.confidence > 0
                          and hypot(d.x - x, d.y - y) <= cfg.link_max_dist), None)
            dip = (first is not None and first.y > full.hand_line
                   and hypot(first.x - x, first.y - y) > cfg.resid_tol)
        # Only these two cases also trace the following flight all
        # the way to its own landing.
        if pending_beat and not (overshoot or dip):
            return False
        following = None
        if overshoot or dip:
            # The next throw toward this hand is already rising. Wait for
            # its own landing so its first samples cannot hide a second ball.
            behind = [o.arc for o in flights if isinstance(o.arc, SupportedArc) and o.arc._members
                      and o.arc.bx * whole.bx > 0 and tail.t_start < o.arc.t_start < end
                      and end < o.arc.apex_t() < o.arc.t_end and end < o.event.t <= self._now
                      and abs(max(o.arc._members)[2] - full.hand_line) <= cfg.resid_tol]
            if len(behind) != 1:
                return False
            following = behind[0]
        trace = peak or overshoot or dip
        if crossed or trace:
            other = self._crossing_centers(
                others, whole, tail, centers, history if trace else None, following,
            )
            if not other:
                return False
        else:
            other = {p for a in others for p in a._members if p[0] in centers}
        approach = []
        for d in self._buffer:
            if d.t not in centers or d.confidence <= 0:
                continue
            u, v = centers[d.t]
            if hypot(d.x - u, d.y - v) <= cfg.link_max_dist and (d.t, d.x, d.y) not in other:
                approach.append(d)
        if [(d.t, d.x, d.y) for d in approach] != path:
            return False
        if any(not self._linked_centers(a, b) for a, b in pairwise(approach)):
            return False
        if peak:
            approach = [d for d in approach if d.t >= tail.apex_t()]
        if any(a.y - b.y > cfg.resid_tol for a, b in pairwise(approach)):
            return False
        # Allow a noisy step only if the ball keeps falling over two frames.
        if any(b.y <= a.y for a, b in zip(approach, approach[2:])):
            return False

        # Before the next beat, see a single launch from this hand.
        # Preserve both reports if another ball could have arrived there.
        if trace and throws:
            # The release check only considers centers within linking
            # distance. A fall can reappear below the hand beyond it.
            if any(end < d.t < end + beat and d.confidence > 0 and d.y >= full.hand_line
                   and hypot(d.x - x, d.y - y) > cfg.link_max_dist
                   for d in self._buffer):
                return False
            return self._single_return(
                fragment, full, throws, path[-1], beat, crossed=True,
                landing_x=full.event.x if dip else None,
            )
        return self._single_return(fragment, full, flights, path[-1], beat, crossed)

    def _single_return(
        self, fragment: _CatchObservation, full: _CatchObservation,
        flights: list[_CatchObservation], last: tuple[float, float, float],
        beat: float, crossed: bool, throws: list[_CatchObservation] | None = None,
        landing_x: float | None = None, *, allow_near_line: bool = False,
    ) -> bool:
        cfg = self.cfg.analyze
        whole = full.arc
        end, x, y = last
        nearby = [d for d in self._buffer if end < d.t < end + beat and d.confidence > 0
                  and hypot(d.x - x, d.y - y) <= cfg.link_max_dist]
        if (self._now < end + beat or len(nearby) < 3
                or nearby[0].t <= max(fragment.event.t, full.event.t)
                or not nearby[-1].y < full.hand_line
                or nearby[0].y < full.hand_line - (cfg.resid_tol if allow_near_line else 0.)):
            return False
        if any(b.frame_idx != a.frame_idx + 1 or not 0 < b.t - a.t <= cfg.link_max_dt
               or b.y >= a.y for a, b in pairwise(nearby)):
            return False
        release = None
        if crossed:
            # The hand may dip after a catch. Compare the release where
            # it crosses the line again on the way up.
            a, b = nearby[:2]
            # A sampled return can begin just above the line. In that
            # case use its first measured point without extrapolating.
            hand = min(a.y, full.hand_line)
            if b.y >= hand:
                return False
            release_x = a.x + (b.x - a.x) * (a.y - hand) / (a.y - b.y)
            if (abs(release_x - x) > cfg.resid_tol
                    or (landing_x is not None and abs(release_x - landing_x) > cfg.resid_tol)):
                return False
            t = a.t + (b.t - a.t) * (a.y - hand) / (a.y - b.y)
            release = (t, release_x)
        elif hypot(nearby[0].x - x, nearby[0].y - y) > cfg.resid_tol:
            return False
        rise = {(d.t, d.x, d.y) for d in nearby}
        returns = [o for o in flights if isinstance(o.arc, SupportedArc)
                   and o.arc.bx * whole.bx < 0
                   and o.arc.t_start == nearby[0].t < o.arc.apex_t() < o.arc.t_end
                   and rise <= o.arc._members]
        if len(returns) != 1:
            return False
        if throws is None:
            return True
        # A change of pattern can leave a second ball in the catching hand.
        # Require the observed release to continue the same cascade.
        if release is None:
            return False
        event = ThrowEvent(t=release[0], x=release[1], arc_id=returns[0].arc.id)
        return self._regular_cascade_support(returns[0]._replace(event=event), throws)

    def _one_landing_past_throw(
        self, fragment: _CatchObservation, full: _CatchObservation,
        flights: list[_CatchObservation], current_throws: list[_CatchObservation] | None,
        *, mode: Literal["confirm", "preview", "preview_with_pending"],
    ) -> bool:
        """Two fits keep exchanging a descent after it crosses a known throw."""
        use_pending = mode == "preview_with_pending"
        tail, whole = fragment.arc, full.arc
        cfg = self.cfg.analyze
        if not (isinstance(whole, SupportedArc) and isinstance(tail, SupportedArc)
                and whole.t_start < whole.apex_t() < tail.t_start < whole.t_end < tail.t_end
                and tail.apex_t() < tail.t_start and whole.bx * tail.bx > 0
                and whole.t_end < min(fragment.event.t, full.event.t)
                and abs(fragment.event.x - full.event.x) <= cfg.resid_tol
                and self._now >= tail.t_end):
            return False
        shared_frame = len({t for t, _, _ in tail._members}) < len(tail._members)
        if (not use_pending or shared_frame) and self._now < tail.t_end + cfg.link_max_dt:
            return False
        if (not use_pending and current_throws
                and full.event.t < fragment.event.t <= tail.t_end
                and abs(whole.y_at(whole.t_start) - full.hand_line) <= cfg.resid_tol
                and self._same_apex(full, fragment, _SAME_APEX_TIME)
                and self._one_landing_with_current_throws(
                    fragment, full, current_throws, flights if mode == "preview" else None,
                )):
            return True
        # A single rethrow cannot rule out another ball held in the hand.
        # Require three consecutive, alternating launches in an established
        # cascade. A descent-only extrapolation is not a witnessed launch.
        launches = [o for o in self._issued_flights["throw"]
                    if isinstance(o.arc, SupportedArc)
                    and o.arc.t_start < o.arc.apex_t() < o.arc.t_end]
        if use_pending and launches and current_throws:
            # The confirmation delay can leave recent beats out of the
            # history. A new supporting throw must already be visible
            # before the long fit ends and have samples across its apex.
            last_launch = max(o.event.t for o in launches)
            launches.extend(o for o in current_throws
                            if o.event.t > last_launch and isinstance(o.arc, SupportedArc)
                            and o.arc.t_start <= whole.t_end
                            and o.arc.t_start < o.arc.apex_t() < o.arc.t_end
                            and not any(self._same_members(k.arc, o.arc)
                                        for k in self._issued_flights["throw"]))
        throws = sorted((o for o in launches if o.event.t < whole.t_end), key=lambda o: o.event.t)
        if use_pending and not shared_frame:
            # Before the next throw spans its apex, the falling ball and
            # the opposing throw can already be traced across each other.
            prior = [o for o in throws if o.event.t < tail.t_start]
            if len(prior) < 8:
                return False
            older, previous, launch, rise = prior[-4:]
            if not (self._same_members(launch.arc, whole) and rise.arc.bx * whole.bx < 0
                    and rise.arc.t_start < whole.apex_t() < tail.t_start < rise.arc.apex_t() < tail.t_end
                    and all(self._regular_cascade_support(prior[i], prior[:i]) for i in (-2, -1))):
                return False
            return bool(self._crossing_between_frames(
                fragment, full, rise.arc, (older.arc, previous.arc), pending=flights,
            ))
        # A following throw can already be visible in the last frame
        # of the long fit, even if its predicted release is later.
        if shared_frame and len(throws) >= 2 and self._same_members(throws[-2].arc, whole):
            boundary = [o for o in launches if o.arc.t_start == whole.t_end <= o.event.t]
            if len(boundary) == 1:
                throws.extend(boundary)
        if len(throws) < 9:
            return False
        older, previous, launch, rise, following = throws[-5:]
        if not (self._same_members(launch.arc, whole)
                and previous.arc.bx * whole.bx < 0 and rise.arc.bx * whole.bx < 0
                and following.arc.bx * whole.bx > 0
                and rise.arc.t_start < whole.apex_t() < tail.t_start < rise.arc.apex_t()
                and rise.arc.apex_t() < tail.t_end <= rise.arc.t_end
                and all(self._regular_cascade_support(throws[i], throws[:i])
                        for i in (-2, -1))):
            return False
        beat = following.event.t - rise.event.t
        traced = self._descent_past_throw(
            whole, tail, rise.arc, older.arc, previous.arc, following.arc,
        )
        if traced is None:
            # Confirmation has already applied this cycle's horizon. At
            # finalize that includes the last catches still in the preview.
            # Keep requiring confirmed launches and a witnessed return.
            if mode != "confirm":
                return False
            path = self._crossing_between_frames(
                fragment, full, rise.arc, (older.arc, previous.arc, following.arc),
            )
            if not path:
                return False
            late_split = both_in_fragment = False
        else:
            path, late_split, both_in_fragment = traced
        # Additional preview evidence is only for the overlap where the
        # short fit includes both centers at the crossing.
        if use_pending and not both_in_fragment:
            return False
        if following.event.t >= whole.t_end and not both_in_fragment:
            return False
        if both_in_fragment:
            catches = self._issued_flights["catch"]
            if not self._regular_cascade_support(full, catches):
                if not use_pending or not self._pending_landing(full, [previous], flights, catches):
                    return False
        if not self._regular_cascade_support(launch, throws[:-3]):
            # An earlier launch can be observed only on its rise. Allow
            # that interrupted observation to restore a missing beat when
            # the incoming catch also agrees with the confirmed catch rhythm.
            if not (late_split and not both_in_fragment
                    and self._regular_cascade_support(full, self._issued_flights["catch"])
                    and any(self._regular_cascade_support(launch, [*throws[:-3], old])
                            for old in self._issued_flights["throw"]
                            if isinstance(old.arc, SupportedArc) and old.event.t < launch.event.t
                            and old.arc.t_start < old.arc.t_end <= old.arc.apex_t())):
                return False

        # Both estimates must fall within one frame of the last center.
        before, last = path[-2:]
        first_t, last_t = sorted((fragment.event.t, full.event.t))
        straddled = first_t <= last.t < last_t
        if not (whole.t_end < before.t < first_t and last_t <= 2 * last.t - before.t + _CLOCK_EPS_S
                and (late_split or not straddled)
                and all(abs(last.x - o.event.x) <= cfg.resid_tol for o in (full, fragment))):
            return False
        # Compare the next release with the measured center when the fits
        # straddle the last sample, or with the measured hand crossing
        # when consecutive centers bracket it.
        landing_x = last.x if straddled else None
        if first_t <= last.t and before.y < full.hand_line <= last.y:
            fraction = (full.hand_line - before.y) / (last.y - before.y)
            landing_x = before.x + fraction * (last.x - before.x)
            if any(abs(landing_x - o.event.x) > cfg.resid_tol for o in (full, fragment)):
                return False
        elif abs(last.y - full.hand_line) > cfg.resid_tol:
            return False
        if any(last.t < d.t <= last.t + cfg.link_max_dt and d.confidence > 0
               and hypot(d.x - last.x, d.y - last.y) <= cfg.link_max_dist for d in self._buffer):
            return False

        contact = (last.t, full.event.x, full.hand_line)
        if both_in_fragment and current_throws:
            # A witnessed release can belong to a fit with no catch
            # estimate in the current window.
            catch_ids = {o.arc.id for o in flights}
            return_throws = [o for o in current_throws if o.arc.id not in catch_ids]
            flights = flights + return_throws
        return self._single_return(
            fragment, full, flights, contact, beat, crossed=True, throws=throws, landing_x=landing_x,
        )

    def _pending_landing(
        self, full: _CatchObservation, launches: list[_CatchObservation],
        flights: list[_CatchObservation], history: list[_CatchObservation],
    ) -> _CatchObservation | None:
        """Bridge one unconfirmed beat with the preceding throw's observed landing."""
        if not history:
            return None
        last_landing = max(o.event.t for o in history)
        before = [o for o in flights if last_landing < o.event.t < full.event.t]
        if len(before) != 1:
            return None
        landing = before[0]
        arc = landing.arc
        if not (isinstance(arc, SupportedArc) and any(self._same_members(o.arc, arc) for o in launches)
                and self._regular_cascade_support(landing, history)
                and self._regular_cascade_support(full, [*history, landing])):
            return None
        descent = sorted(p for p in arc._members if arc.apex_t() < p[0])
        if len(descent) < 2:
            return None
        earlier, later = descent[-2:]
        if (earlier[0] <= landing.event.t <= later[0]
                and 0 < later[0] - earlier[0] <= self.cfg.analyze.link_max_dt
                and earlier[2] < landing.hand_line <= later[2]):
            return landing
        return None

    def _crossing_between_frames(
        self, fragment: _CatchObservation, full: _CatchObservation, rise: SupportedArc,
        neighbors: tuple[SupportedArc, ...], *, pending: list[_CatchObservation] | None = None,
    ) -> list[Detection]:
        """One falling ball and a known throw pass without exchanging centers."""
        whole, tail = full.arc, fragment.arc
        cfg = self.cfg.analyze
        if not tail.t_end < fragment.event.t < full.event.t:
            return []
        # Account for every center, including any second approach before
        # the short fit starts. No neighboring fit can absorb a spare ball.
        incoming = whole._members | tail._members
        known = set()
        for arc in (*neighbors, rise):
            samples = [p for p in arc._members if whole.t_start <= p[0] <= tail.t_end]
            if known.intersection(samples) or len(samples) != len({t for t, _, _ in samples}):
                return []
            known.update(samples)
        if not incoming.isdisjoint(known):
            return []
        path: list[Detection] = []
        up: dict[int, Detection] = {}
        next_rise: list[Detection] = []
        for d in self._buffer:
            if not (whole.t_start <= d.t <= tail.t_end and d.confidence > 0):
                continue
            key = d.t, d.x, d.y
            if key in incoming:
                path.append(d)
            elif key not in known:
                if pending is None:
                    return []
                next_rise.append(d)
            elif key in rise._members:
                if d.frame_idx in up:
                    return []
                up[d.frame_idx] = d
        if (len(path) < 3 or len(path) != len(incoming)
                or any(not self._linked_centers(a, b) for a, b in pairwise(path))):
            return []
        owners = [(d.t, d.x, d.y) in whole._members for d in path]
        if sum(not a and b for a, b in pairwise(owners)) < 2:
            return []

        crossing = self._opposing_center(path, up)
        if (crossing is None or not tail.t_start < crossing.t < rise.apex_t()
                or not self._split_descent(fragment, [full], crossing=crossing, pending=pending)):
            return []
        if pending is not None:
            # The only remaining centers must trace a new throw from the
            # opposite hand. A second descent or a hold breaks this trace.
            if (len(next_rise) < 3 or not crossing.t < next_rise[0].t <= whole.t_end
                    or next_rise[-1].t != tail.t_end
                    or abs(next_rise[0].x - whole.x_at(whole.t_start)) > cfg.resid_tol
                    or abs(next_rise[0].y - full.hand_line) > cfg.link_max_dist
                    or any(not self._linked_centers(a, b) or a.y <= b.y for a, b in pairwise(next_rise))):
                return []
        last = path[-1]
        if (abs(last.y - full.hand_line) > cfg.resid_tol
                or full.event.t > 2 * last.t - path[-2].t + _CLOCK_EPS_S
                or any(abs(last.x - o.event.x) > cfg.resid_tol for o in (fragment, full))):
            return []
        return path

    def _opposing_center(
        self, path: list[Detection], up: dict[int, Detection],
    ) -> Detection | None:
        """Return the first rising center above the descent at a single crossing."""
        pairs = [(d, up[d.frame_idx]) for d in path if d.frame_idx in up]
        if any(d.t != u.t for d, u in pairs):
            return None
        i = next((i for i, (d, u) in enumerate(pairs) if d.y > u.y), 0)
        if not i or i + 1 >= len(pairs):
            return None
        if any(d.y >= u.y for d, u in pairs[:i]) or any(d.y <= u.y for d, u in pairs[i:]):
            return None
        for (a, u), (b, v) in pairwise(pairs[i - 1:i + 2]):
            if not self._linked_centers(u, v) or u.y <= v.y or a.y >= b.y:
                return None
        crossing = pairs[i][1]
        if any(a.y >= b.y for a, b in pairwise(path) if a.t >= crossing.t):
            return None
        return crossing

    def _one_landing_with_current_throws(
        self, fragment: _CatchObservation, full: _CatchObservation,
        current_throws: list[_CatchObservation], pending: list[_CatchObservation] | None,
    ) -> bool:
        """The issued throw can be the fragment. Trace the current flights instead."""
        whole, tail = full.arc, fragment.arc
        cfg = self.cfg.analyze
        throws = sorted((o for o in current_throws if isinstance(o.arc, SupportedArc)
                         and o.arc.t_start < o.arc.apex_t() < o.arc.t_end),
                        key=lambda o: o.arc.t_start)
        nearby = [i for i, o in enumerate(throws) if self._same_members(o.arc, whole)]
        if len(nearby) != 1 or not 3 <= nearby[0] < len(throws) - 3:
            return False
        i = nearby[0]
        older, previous, _, rise, following, rethrow = throws[i - 2:i + 4]
        if not (previous.arc.bx * whole.bx < 0 and rise.arc.bx * whole.bx < 0
                and following.arc.bx * whole.bx > 0 and rethrow.arc.bx * whole.bx < 0
                and rise.arc.t_start < whole.apex_t() < tail.t_start < rise.arc.apex_t()
                and rise.arc.apex_t() < tail.t_end <= rise.arc.t_end
                and following.arc.t_start <= whole.t_end < tail.t_end < rethrow.arc.t_start
                and self._regular_cascade_support(following, throws[:i + 2])
                and self._regular_cascade_support(rethrow, throws[:i + 3])):
            return False

        if pending is not None:
            # Wait for the next throw after the crossing to earn its own
            # catch hint before replacing the extra hint on this approach.
            visible = self._visible_preview_times([(o.event.t, o.arc.t_end) for o in pending])
            if not any(o.event.t in visible and self._same_members(o.arc, following.arc)
                       for o in pending):
                return False

        # The neighboring fits can include points from each other. Check
        # the number of observed centers from the preceding launch through
        # the return so a fit cannot hide a second arrival or a fall.
        beat = following.event.t - rise.event.t
        neighbors = [o.arc for o in throws[i - 3:i] + throws[i + 1:i + 4]]
        spans = [(a.t_start, a.t_end) for a in neighbors]
        spans.append((whole.t_start, tail.t_end))
        known = whole._members.union(tail._members, *(a._members for a in neighbors))
        counts: dict[float, int] = {}
        for d in self._buffer:
            if previous.arc.t_start <= d.t < tail.t_end + beat and d.confidence > 0:
                if (d.t, d.x, d.y) not in known:
                    return False
                counts[d.t] = counts.get(d.t, 0) + 1
        if any(n != sum(start <= t <= end for start, end in spans) for t, n in counts.items()):
            return False
        traced = self._descent_past_throw(
            whole, tail, rise.arc, older.arc, previous.arc, following.arc, borrowed=True,
        )
        if traced is None:
            return False
        path, _, _ = traced
        before, last = path[-2:]
        if not (whole.t_end < before.t < full.event.t <= fragment.event.t <= last.t
                and before.y < full.hand_line and abs(last.y - full.hand_line) <= cfg.resid_tol
                and all(abs(last.x - o.event.x) <= cfg.resid_tol for o in (full, fragment))):
            return False
        # The other ball can reach the opposite hand within this beat.
        # A small change in hand height must not turn that landing into a
        # fall. Keep both reports for any other motion below the hands.
        for d in self._buffer:
            if not (last.t < d.t < last.t + beat and d.confidence > 0
                    and d.y >= full.hand_line
                    and hypot(d.x - last.x, d.y - last.y) > cfg.link_max_dist):
                continue
            if not (d.t == rise.arc.t_end and (d.t, d.x, d.y) in rise.arc._members
                    and hypot(d.x - whole.x_at(whole.t_start), d.y - full.hand_line) <= cfg.resid_tol):
                return False
        return self._single_return(
            fragment, full, [rethrow], (last.t, last.x, last.y), beat,
            crossed=True, throws=throws[:i + 3], allow_near_line=True,
        )

    def _descent_past_throw(
        self, whole: SupportedArc, tail: SupportedArc, rise: SupportedArc,
        older: SupportedArc, previous: SupportedArc, following: SupportedArc, *, borrowed: bool = False,
    ) -> tuple[list[Detection], bool, bool] | None:
        """Trace two separate centers and mark a split within the shorter fit."""
        cfg = self.cfg.analyze
        incoming = whole._members | tail._members
        if not incoming.isdisjoint(rise._members):
            return None
        # Count every visible center, even far from the two extrapolated
        # paths. A second incoming ball can have a different early velocity.
        others = older._members | previous._members | following._members
        if borrowed:
            # An older fit may also claim one of the two crossing balls.
            others -= incoming | rise._members
        rows: dict[int, list[Detection]] = {}
        last_previous = None
        for d in self._buffer:
            if not (whole.t_start <= d.t <= tail.t_end and d.confidence > 0):
                continue
            key = d.t, d.x, d.y
            if key in others:
                if key in previous._members and d.t == previous.t_end:
                    last_previous = d
                continue
            if key not in rise._members and key not in incoming:
                # A previous throw's fit can stop early. Only its uninterrupted
                # continuation toward the other hand can explain another center.
                if (last_previous is None or not self._linked_centers(last_previous, d)
                        or d.t >= tail.t_start or d.y < last_previous.y - cfg.resid_tol
                        or hypot(d.x - previous.x_at(d.t), d.y - previous.y_at(d.t)) > cfg.link_max_dist
                        or hypot(d.x - whole.x_at(d.t), d.y - whole.y_at(d.t)) <= cfg.resid_tol
                        or hypot(d.x - tail.x_at(d.t), d.y - tail.y_at(d.t)) <= cfg.resid_tol):
                    return None
                last_previous = d
                continue
            rows.setdefault(d.frame_idx, []).append(d)

        # The long fit can itself absorb an early second ball. Two
        # centers on its ascent must be a crossing with the previous
        # flight, with no separate observation of that flight there.
        for centers in rows.values():
            t = centers[0].t
            if t >= rise.t_start or len(centers) == 1:
                continue
            if (len(centers) != 2 or not previous.apex_t() < t < previous.t_end
                    or any(p[0] == t for p in previous._members)
                    or not any(hypot(d.x - previous.x_at(t), d.y - previous.y_at(t))
                               <= cfg.resid_tol for d in centers)):
                return None

        # A single frame can lose the distinction between the rising and
        # falling balls. Trace both centers on either side of that frame.
        pairs: dict[int, tuple[Detection, Detection]] = {}
        crossing = None
        split = False
        both_in_fragment = False
        for i, centers in rows.items():
            if centers[0].t < rise.t_start:
                continue
            if len(centers) != 2 or centers[0].t != centers[1].t:
                return None
            a, b = centers
            keys = {(d.t, d.x, d.y) for d in centers}
            if len(keys) != 2:
                return None
            if keys <= rise._members or keys <= incoming:
                if (crossing is not None or a.t >= whole.t_end or a.t <= whole.apex_t()
                        or any(max(abs(d.x - rise.x_at(d.t)), abs(d.y - rise.y_at(d.t)))
                               > cfg.resid_tol for d in centers)):
                    return None
                # The incoming fits may take one center each, or one
                # fit may take both. A point borrowed from the rising
                # flight needs independent support on either side.
                split = not keys.isdisjoint(whole._members)
                if a.t > tail.t_start:
                    shared = keys & whole._members & tail._members
                    split_between_fits = len(keys & whole._members) == len(keys & tail._members) == 1
                    both_in_fragment = keys <= tail._members
                    if shared or not (split_between_fits or both_in_fragment
                                      or (borrowed and keys <= whole._members)):
                        return None
                    split = True
                if borrowed:
                    if not (keys <= incoming and a.t > tail.t_start):
                        return None
                elif split and (keys.isdisjoint(tail._members)
                                or any(hypot(d.x - arc.x_at(d.t), d.y - arc.y_at(d.t))
                                       > cfg.resid_tol for d in centers for arc in (whole, tail))):
                    return None
                crossing = i
            elif len(keys & rise._members) == 1 and len(keys & incoming) == 1:
                pairs[i] = (a, b) if (a.t, a.x, a.y) in incoming else (b, a)

        if crossing is None:
            return None
        end = max(rows)
        support = max(3, cfg.min_points)
        if end - crossing < support or rows[end][0].t != tail.t_end:
            return None
        start = crossing - support
        if any(i not in pairs for i in range(start, end + 1) if i != crossing):
            return None
        if any(pairs[i][0].y >= pairs[i][1].y for i in range(start, crossing)):
            return None

        def vertical_progress(
            centers: list[Detection], direction: int, *, allow_pause: bool,
        ) -> bool:
            if any(not self._linked_centers(a, b) for a, b in pairwise(centers)):
                return False
            steps = [direction * (b.y - a.y) for a, b in pairwise(centers)]
            pauses = [step for step in steps if step <= 0]
            return not pauses or (allow_pause and len(pauses) == 1 and pauses[0] >= -cfg.resid_tol
                                  and all(a + b > 0 for a, b in pairwise(steps)))

        # A split inside the shorter fit can obscure one noisy step of
        # the opposing rise. Require progress over each two-frame span.
        up = [pairs[i][1] for i in range(start, crossing)]
        late_split = split and rows[crossing][0].t > tail.t_start
        if not vertical_progress(up, -1, allow_pause=late_split):
            return None
        if (pairs[crossing + 1][1].y >= up[-1].y
                or any(not self._linked_centers(a, d) or not self._linked_centers(d, b)
                       for a, b in zip(pairs[crossing - 1], pairs[crossing + 1])
                       for d in rows[crossing])):
            return None
        if borrowed:
            # At least one assignment of these two measured centers must
            # link the falling and rising paths through the sampled crossing.
            pair = rows[crossing]
            before, after_crossing = pairs[crossing - 1], pairs[crossing + 1]
            weight = (pair[0].t - before[0].t) / (after_crossing[0].t - before[0].t)
            expected = [(a.x + weight * (b.x - a.x), a.y + weight * (b.y - a.y))
                        for a, b in zip(before, after_crossing)]
            if not any(all(max(abs(d.x - x), abs(d.y - y)) <= cfg.resid_tol
                           for d, (x, y) in zip(order, expected))
                       for order in (pair, pair[::-1])):
                return None
        after = [pairs[i] for i in range(crossing + 1, end + 1)]
        if any(a.y <= b.y for a, b in after):
            return None
        if any(not self._linked_centers(a[1], b[1]) for a, b in pairwise(after)):
            return None
        path = [d for d, _ in after]
        rising_pause = any(a.y <= b.y for a, b in pairwise(up))
        if not vertical_progress(path, 1, allow_pause=split and not rising_pause):
            return None
        ownership_path = path
        if both_in_fragment:
            # A fragment already follows the descent before the crossing.
            # Count that preceding ownership only when the opposite
            # directions are witnessed through the ambiguous frame.
            before_down, before_up = pairs[crossing - 1]
            after_down, after_up = pairs[crossing + 1]
            if any(not (before_down.y < d.y < after_down.y and after_up.y < d.y < before_up.y)
                   for d in rows[crossing]):
                return None
            ownership_path = [before_down, *path]
        owners = [(d.t, d.x, d.y) in whole._members for d in ownership_path]
        if sum(not a and b for a, b in pairwise(owners)) < 2:
            return None
        return path, late_split, both_in_fragment

    def _paired_indices(self, observations: list[_CatchObservation],
                        candidates: list[int] | range,
                        current_throws: list[_CatchObservation] | None = None, *,
                        preview: bool = False) -> list[int]:
        caught = [observations[i] for i in candidates]
        keep = [i for i in candidates if not self._split_descent(observations[i], caught)]
        # The preview may include several more beats. Pair only isolated
        # neighbors, without letting a rejected fit suppress a survivor.
        times = {i: observations[i].event.t for i in keep}
        nearby = {
            i: [j for j in keep if j != i and abs(times[j] - times[i]) <= self.cfg.event_match_tol]
            for i in keep
        }
        for i, others in nearby.items():
            if len(others) != 1:
                continue
            j = others[0]
            if nearby[j] == [i] and (
                self._observed_crossing(observations[i], observations[j])
                or self._one_landing_after_overlap(observations[i], observations[j])
                or self._one_terminal_descent(
                    observations[i], observations[j], current_throws, caught, preview=preview,
                )
                or self._one_landing_before_return(
                    observations[i], observations[j], observations, current_throws, pending=caught,
                )
                or self._one_landing_past_throw(
                    observations[i], observations[j], observations, current_throws,
                    mode="preview" if preview else "confirm",
                )
                or (preview and self._one_landing_past_throw(
                    observations[i], observations[j], observations, current_throws,
                    mode="preview_with_pending",
                ))
            ):
                keep.remove(i)
        return keep

    def _separate_crossed_catches(
        self, caught: list[_CatchObservation], accepted: list[int], horizon: float,
        falls: list[_CatchObservation],
    ) -> None:
        """Refine only confirmed landings, keeping the original fits for matching."""
        # As old flights leave the window, a group of spliced fits can
        # agree on the wrong gravity. Use confirmed flights bracketing
        # the suspect fit in the current window.
        prior = self._issued_flights["catch"]
        start = self._now - self.cfg.window_s - _CLOCK_EPS_S
        # Before the first catch, earlier windows can already have
        # confirmed the launches on both sides of a crossing.
        opening = not prior and not self._confirmed["catch"] and len(accepted) == 1
        source = self._issued_flights["throw"] if opening else prior
        reference = [o.arc for o in source if o.arc.t_start >= start
                     and o.arc.t_start < o.arc.apex_t() < o.arc.t_end]
        if len(reference) < (3 if opening else 4):
            return
        gravity = median(a.ay for a in reference)
        if gravity <= 0 or any(abs(a.ay - gravity) > _GRAVITY_BAND * gravity for a in reference):
            return

        starts = [a.t_start for a in reference]
        first, last = min(starts), max(starts)
        for i in accepted:
            obs = caught[i]
            if (not first <= obs.arc.t_start < last
                    or obs.arc.ay <= (1 + _GRAVITY_BAND) * gravity):
                continue
            if opening:
                reference.sort(key=lambda a: a.t_start)
                recovered = opening_descent(
                    obs.arc, obs.hand_line, reference, self._buffer, self.cfg.analyze,
                )
            else:
                recovered = refit_crossed_descent(
                    obs.arc, obs.hand_line, gravity, self._buffer, start + self.cfg.edge_pad,
                    self.cfg.analyze, confirmed=reference,
                )
            if recovered is None:
                continue
            event, arc = recovered
            replacement = obs._replace(arc=arc, event=event)
            if (event.t > horizon + _CLOCK_EPS_S or abs(event.x - obs.event.x) > _SAME_PLACE
                    or abs(event.t - obs.event.t) > self.cfg.event_match_tol
                    or any(self._same_event(replacement, old) for old in prior)
                    or any(i != j and self._same_event(replacement, o)
                           for j, o in enumerate(caught))
                    or any(self._same_flight(replacement, drop) for drop in falls)
                    or any(self._same_members(a, arc) for a in self._paired_decisions)
                    or (self.check_fall is not None and self.check_fall(arc, event.t))):
                continue
            if self._run_start is not None and min(obs.event.t, event.t) < self._run_start:
                continue
            # Earlier windows reuse arc IDs. Give each reference a fresh ID
            # before checking for a ball that kept falling below the hand.
            # At the opening, arc itself is the first reference.
            others = reference[1:] if opening else reference
            flights = [a.model_copy(update={"id": j}) for j, a in enumerate([arc, *others])]
            checked = mark_missed_flights(
                self._buffer, flights, obs.hand_line, self.cfg.analyze.resid_tol,
                join_short_falls=True,
            )
            if any(a.id == 0 and a.missed_fall_t is None for a in checked):
                caught[i] = replacement

    def _confirm_flights(self, kind: str, observations: list[_CatchObservation],
                         horizon: float, *,
                         current_throws: list[_CatchObservation] | None = None,
                         require_all: bool = False) -> list[int]:
        """Confirm each flight once, however its fit and hand crossing move.

        Compare times and places only with earlier cycles. In paired mode,
        also check whether two new fits split a single descent.
        A ball that leaves the top of
        the frame is fitted once rising and once falling, and the fall stays in
        the window after the rise has left it, so flights are kept for two windows.
        A flight whose fall past the hand was confirmed as a drop is never a catch.
        """
        prior = self._issued_flights[kind] = [
            o for o in self._issued_flights[kind] if o.arc.t_end >= self._now - 2 * self.cfg.window_s]
        falls = [k for d, k in self._issued_drops
                 if k is not None and "tracked_descent" in d.signals] if kind == "catch" else []
        accepted = [i for i, o in enumerate(observations) if o.event.t <= horizon + _CLOCK_EPS_S
                    and not any(self._same_event(o, k) for k in prior)
                    and not any(self._same_flight(o, k) for k in falls)]
        if kind == "catch" and self.check_fall is not None:
            retained = []
            for i in accepted:
                obs = observations[i]
                if self.check_fall(obs.arc, obs.event.t):
                    self._paired_decisions.append(obs.arc.model_copy())
                else:
                    retained.append(i)
            accepted = retained
        if kind == "catch" and self.cfg.catch_matching == "paired":
            # A rejected landing must never suppress a surviving one.
            accepted = self._paired_indices(observations, accepted, current_throws)
        if require_all and len(accepted) != len(observations):
            return []
        accepted.sort(key=lambda i: observations[i].event.t)
        # Remember the original fits for the next window. A corrected
        # landing can have a different apex and still be the same catch.
        identities = [
            o._replace(event=o.event.model_copy(), arc=o.arc.model_copy())
            for o in (observations[i] for i in accepted)]
        if accepted and kind == "catch" and self.cfg.catch_matching == "paired":
            self._separate_crossed_catches(observations, accepted, horizon, falls)
            accepted.sort(key=lambda i: observations[i].event.t)
        self._confirmed[kind].extend(observations[i].event.t for i in accepted)
        self._issued_flights[kind] = prior + identities
        return accepted

    def _same_event(self, a: _CatchObservation, b: _CatchObservation) -> bool:
        """Whether two throws, or two landings, are one ball's.

        Balls of a cascade cross near one apex and part toward opposite hands,
        so one flight's fits must also agree on where the ball is at `a`'s time.
        """
        if abs(a.event.t - b.event.t) <= self.cfg.event_match_tol and abs(a.event.x - b.event.x) <= _SAME_PLACE:
            return True
        return self._same_flight(a, b)

    def _same_flight(self, a: _CatchObservation, b: _CatchObservation) -> bool:
        """Whether two fits are one ball's flight, wherever the hand line puts their events."""
        return abs(a.event.x - b.arc.x_at(a.event.t)) <= _SAME_PLACE and self._same_apex(a, b, _SAME_APEX_TIME)

    def _same_persistent_flight(self, a: _CatchObservation, b: _CatchObservation) -> bool:
        """Frozen PR53 ea45194 geometry; local arc IDs never denote identity."""
        return abs(a.event.t - b.event.t) <= self.cfg.event_match_tol or (
            abs(a.event.x - b.event.x) <= .1 and self._same_apex(a, b, .25))

    @staticmethod
    def _same_apex(a: _CatchObservation, b: _CatchObservation, within: float) -> bool:
        """Whether two fits have one apex, which holds still while the hand line moves.

        `within` limits the difference in time, as a share of the shorter half flight.
        """
        aa, ba = a.arc.apex_t(), b.arc.apex_t()
        ar, br = a.hand_line - a.arc.apex_y(), b.hand_line - b.arc.apex_y()
        return (
            abs(aa - ba) <= within * min(abs(a.event.t - aa), abs(b.event.t - ba))
            and abs(a.arc.apex_y() - b.arc.apex_y()) <= .3 * min(ar, br)
            and abs(a.arc.x_at(aa) - b.arc.x_at(ba)) <= .03
        )

    def _regular_cascade_support(
        self, candidate: _CatchObservation, history: list[_CatchObservation],
    ) -> bool:
        """Check for the next beat of an established regular cascade.

        Six previous events of the same kind must alternate sides, with regular
        cadence. Gravity and rise must agree with their median flight geometry.
        These fixed experimental gates deliberately exclude mixed patterns.
        """
        if len(history) < 6:
            return False
        recent = sorted(history, key=lambda o: o.event.t)[-6:]
        intervals = [b.event.t - a.event.t for a, b in zip(recent, recent[1:])]
        period = median(intervals)
        if period <= 0 or any(abs(dt - period) > .3 * period for dt in intervals):
            return False
        dx = [b.event.x - a.event.x for a, b in zip(recent, recent[1:])]
        if any(abs(d) < .03 for d in dx) or any(a * b >= 0 for a, b in zip(dx, dx[1:])):
            return False
        # The retained candidate must be the next alternating beat of this
        # still-current rhythm, not a new run borrowing old regular history.
        gap = candidate.event.t - recent[-1].event.t
        step = candidate.event.x - recent[-1].event.x
        if (gap <= 0 or gap > self.cfg.analyze.gap_factor * period
                or abs(gap - period) > .3 * period
                or abs(step) < .03 or step * dx[-1] >= 0):
            return False
        gravity = median(o.arc.ay for o in recent)
        rise = median(o.hand_line - o.arc.apex_y() for o in recent)
        return (
            gravity > 0 and rise > 0
            and abs(candidate.arc.ay - gravity) <= .3 * gravity
            and abs(candidate.hand_line - candidate.arc.apex_y() - rise) <= .3 * rise
        )

    def _retained_flight_contradicted(
        self, observation: _CatchObservation, arcs: list[Arc], drops: list[DropEvent],
    ) -> bool:
        """Latch newer contrary evidence on this flight, never adjacent event time.

        Require extended observed support, compatible apex geometry and agreement
        across the shared fitted span. A linked ordinary drop or an original
        detection continuing below the retained hand line contradicts retention.
        A disappeared drop candidate must not later resurrect a cached catch.
        """
        old = observation.arc
        drop_ids = {d.arc_id for d in drops if d.arc_id is not None}
        tolerance = 2 * self.cfg.analyze.resid_tol
        for arc in arcs:
            if arc.t_start < self._now - self.cfg.window_s + self.cfg.edge_pad - _CLOCK_EPS_S:
                continue
            if arc.t_end <= old.t_end + _CLOCK_EPS_S:
                continue
            crossings = hand_line_crossings(arc, observation.hand_line)
            if crossings is None:
                continue
            landing = crossings[1]
            apex, old_apex = arc.apex_t(), old.apex_t()
            rise = min(observation.hand_line - arc.apex_y(),
                       observation.hand_line - old.apex_y())
            if (abs(apex - old_apex) > .25 * min(abs(landing - apex),
                                                abs(observation.event.t - old_apex))
                    or abs(arc.apex_y() - old.apex_y()) > .3 * rise
                    or abs(arc.x_at(apex) - old.x_at(old_apex)) > .03):
                continue
            lo, hi = max(old.t_start, arc.t_start), min(old.t_end, arc.t_end)
            if hi - lo < .15 or any(
                hypot(arc.x_at(t) - old.x_at(t), arc.y_at(t) - old.y_at(t)) > tolerance
                for t in (lo + (hi - lo) * i / 4 for i in range(5))
            ):
                continue
            if arc.id in drop_ids:
                return True
            # Fit continuation alone is insufficient: an actual later source
            # detection must witness the descending ball below the old hands.
            if arc.vy_at(arc.t_end) <= 0:
                continue
            for detection in self._buffer:
                if (detection.t <= max(old.t_end, observation.event.t) + _CLOCK_EPS_S
                        or detection.t > arc.t_end + _CLOCK_EPS_S
                        or detection.y <= observation.hand_line + FLOOR_MARGIN):
                    continue
                if hypot(detection.x - arc.x_at(detection.t),
                              detection.y - arc.y_at(detection.t)) <= tolerance:
                    return True
        return False

    def _persistent_slips(
        self, by_id: dict[int, Arc], drops: list[DropEvent],
    ) -> set[tuple[float, ...]]:
        """Retire a cached landing when the same flight fell on after contact.

        The free fall starts *after* the incoming fit. Unlike a floor-bound
        extension, it can contradict a pending catch without changing t_end.
        Only remember the verdict across windows if it still holds at the
        normal catch horizon. A brief early descent can end in a low save.
        """
        self._slipped_fits = {
            key for key in self._slipped_fits if key[1] >= self._now - self.cfg.window_s
        }
        for arc in by_id.values():
            if arc.has_controlled_return(EVENT_RULES):
                self._slipped_fits.discard(_fit_key(arc))

        falling = set()
        for drop in drops:
            if drop.arc_id is None or "free_fall" not in drop.signals:
                continue
            arc = by_id.get(drop.arc_id)
            if arc is None or not arc.fell_past_hand(EVENT_RULES):
                continue
            key = _fit_key(arc)
            falling.add(key)
            if drop.t <= self._now - self.cfg.freeze_s + _CLOCK_EPS_S:
                self._slipped_fits.add(key)
        return falling | self._slipped_fits

    def _confirm_persistent_catches(
        self, events: list[CatchEvent], arcs: list[Arc], hand_line: float, horizon: float,
        *, drops: list[DropEvent] | None = None,
    ) -> list[_CatchObservation]:
        """Retain run-supported candidates across transient rolling-window loss.

        Called only with the existing run-membership/nontruncation filtered
        candidates. Current resolved events take precedence over retained
        estimates. A vanished candidate needs two distinct source frames and
        regular-cascade evidence before its ordinary freeze horizon; finalize
        never advances that horizon for vanished candidates. Exact last-seen
        fit and hand line travel with each event, independent of reused IDs.
        """
        by_id = {a.id: a for a in arcs}
        slips = self._persistent_slips(by_id, drops or [])
        current = [_CatchObservation(e, by_id[e.arc_id], hand_line, self._source_frame, self._now)
                   for e in events if _fit_key(by_id[e.arc_id]) not in slips]
        old = [o for o in self._pending_catches
               if o.last_seen >= self._now - self.cfg.window_s - _CLOCK_EPS_S
               and _fit_key(o.arc) not in slips]
        old = [o._replace(contradicted=o.contradicted or
                          self._retained_flight_contradicted(o, arcs, drops or [])) for o in old]
        used = set()
        for i, observation in enumerate(current):
            match = next((j for j, o in enumerate(old)
                          if j not in used and self._same_persistent_flight(observation, o)), None)
            if match is not None:
                previous = old[match]
                used.add(match)
                current[i] = observation._replace(
                    witnesses=previous.witnesses + int(previous.last_frame != self._source_frame),
                    contradicted=previous.contradicted,
                )
        vanished = [o for j, o in enumerate(old) if j not in used
                    and not any(self._same_persistent_flight(o, c) for c in current)]
        ordinary_horizon = self._now - self.cfg.freeze_s
        ready = current + [o for o in vanished
                           if o.witnesses >= 2 and not o.contradicted
                           and o.event.t <= ordinary_horizon + _CLOCK_EPS_S
                           and self._regular_cascade_support(o, self._persistent_recent)]
        # A bounded lookup suffices: a flight cannot reappear outside its
        # observation window. Full public confirmation times remain available.
        self._persistent_known = [o for o in self._persistent_known
                                  if o.event.t >= self._now - 2 * self.cfg.window_s]
        prior = tuple(self._persistent_known)
        accepted = []
        for observation in sorted(ready, key=lambda o: o.event.t):
            if observation.event.t > horizon + _CLOCK_EPS_S:
                continue
            if any(self._same_persistent_flight(observation, o) for o in prior):
                continue
            self._confirmed["catch"].append(observation.event.t)
            self._persistent_known.append(observation)
            accepted.append(observation)
        self._persistent_recent = sorted(
            self._persistent_recent + accepted, key=lambda o: o.event.t,
        )[-6:]
        if self.preview_catches:
            # Retained losses may still confirm later, but are no longer
            # visible in this window. Preview only current observations.
            self._update_preview([
                (o.event.t, o.arc.t_end) for o in current
                if o.event.t > horizon + _CLOCK_EPS_S
                and not o.contradicted
                and not any(self._same_persistent_flight(o, c) for c in self._persistent_known)
            ])
        self._pending_catches = current + vanished
        return accepted

    def _visible_preview_times(self, estimates: list[tuple[float, float]]) -> tuple[float, ...]:
        """Require a second sighting before showing an unconfirmed catch."""
        previous = list(self._preview_previous)
        visible = []
        for t, end in sorted(estimates):
            # A ball still descending through the hand might be a miss.
            # Wait for both the crossing and the end of observed flight.
            if t > self._now or end >= self._now - _CLOCK_EPS_S or not previous:
                continue
            nearest = min(previous, key=lambda old: abs(old - t))
            if abs(nearest - t) <= self.cfg.event_match_tol:
                previous.remove(nearest)
                # A gap just below the hand can make a fall look caught.
                # Wait one update after a witnessed crossing. Match first
                # so a nearby estimate cannot borrow the same evidence.
                if end > t + _CLOCK_EPS_S and t > self._last_state.t + _CLOCK_EPS_S:
                    continue
                visible.append(t)
        return tuple(visible)

    def _update_preview(self, estimates: list[tuple[float, float]]) -> None:
        self.pending_catch_times = self._visible_preview_times(estimates)
        self._preview_previous = tuple(t for t, _ in estimates)

    def _state(self) -> RealtimeState:
        return self._last_state.model_copy(update={"t": self._now})
