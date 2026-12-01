"""Experimental causal reconciliation of an alternate detector's leading flights.

The primary engine owns all ordinary state. Alternate fits may add only an
observed prefix that joins its first two confirmed flights unambiguously. This
narrow contract avoids allowing alternate detections to change the primary
receiving height, arc extraction, drops or later catch ledger. It does not
establish that an alternate observation depicts a released, retained prop.
"""
from __future__ import annotations

from collections import defaultdict, deque
from math import isfinite
from dataclasses import dataclass

from juggletrack.pipeline.profile_flights import _same_flight
from juggletrack.pipeline.realtime import RealtimeAnalyzer, RealtimeConfig
from juggletrack.types import Arc, CatchEvent, Detection


@dataclass(frozen=True)
class PrefixConfirmation:
    event: CatchEvent
    arc: Arc
    hand_line: float
    issued_t: float
    source: str
    evidence: dict | None = None


class AnchoredPrefixRecovery:
    """Feed already-available positions; return only newly issued confirmations.

    Supplemental positions must be available by ``t``. Future-looking detector
    exports replayed at observation time do not satisfy this live contract.
    A decision requires two consecutive initial primary flights, each uniquely
    shared with the alternate ledger. Only alternate confirmations before those
    anchors, ending before the first primary flight starts, may be added. Each
    requires three distinct supplemental source frames and rise/fall support.
    The prefix is decided once; unresolved evidence expires after two windows.
    The primary analyzer and its callback/state remain directly inspectable.
    Prefix outputs are candidates: a delayed primary backfill can still match
    one later. Offline consumers must vet them against the final primary ledger
    (as scripts/reconcile_prefix.py does) before claiming distinct additions.
    """

    def __init__(self, config: RealtimeConfig | None = None):
        self.cfg = config or RealtimeConfig(catch_matching="persistent")
        self.primary = RealtimeAnalyzer(self.cfg)
        self.alternate = RealtimeAnalyzer(self.cfg)
        self.primary.on_catch_confirmed = self._primary_confirmation
        self.alternate.on_catch_confirmed = self._alternate_confirmation
        self._primary_events = []
        self._alternate_events = deque()
        self._points = deque()
        self._new = []
        self._now = 0.
        self._decided = False
        self.supplemental_total = 0

    def _primary_confirmation(self, event, arc, hand):
        row = PrefixConfirmation(event, arc, hand, self._now, "primary")
        if not self._decided:
            self._primary_events.append(row)
        self._new.append(row)

    def _alternate_confirmation(self, event, arc, hand):
        self._alternate_events.append(PrefixConfirmation(event, arc, hand, self._now, "alternate"))

    def _close_prefix(self):
        self._decided = True
        self._points.clear()
        self._alternate_events.clear()
        self._primary_events.clear()

    def _reconcile(self):
        if self._decided or len(self._primary_events) < 2:
            return
        primary = sorted(self._primary_events, key=lambda r: r.event.t)
        alternate = sorted(self._alternate_events, key=lambda r: r.event.t)
        matches = [[j for j, p in enumerate(primary)
                    if _same_flight(a.arc, p.arc, self.cfg.analyze)] for a in alternate]
        first = [i for i, ids in enumerate(matches) if 0 in ids]
        second = [i for i, ids in enumerate(matches) if 1 in ids]
        if (len(first) != 1 or len(second) != 1 or second[0] != first[0] + 1
                or matches[first[0]] != [0] or matches[second[0]] != [1]):
            return
        self._decided = True
        candidates = []
        for row, ids in zip(alternate[:first[0]], matches[:first[0]]):
            arc = row.arc
            if ids or arc.t_end >= primary[0].arc.t_start:
                continue
            owned = [(i, p) for i, p in enumerate(self._points) if arc.t_start <= p.t <= arc.t_end
                         and abs(arc.x_at(p.t)-p.x) <= self.cfg.analyze.resid_tol
                         and abs(arc.y_at(p.t)-p.y) <= self.cfg.analyze.resid_tol]
            supported = [p for _, p in owned]
            apex = arc.apex_t()
            if (len({p.frame_idx for p in supported}) < 3
                    or not any(p.t < apex for p in supported)
                    or not any(p.t > apex for p in supported)):
                continue
            candidates.append((row, supported, {i for i, _ in owned}))
        ambiguous = {i for i, (row, _, owned) in enumerate(candidates)
                     for j, (other, _, other_owned) in enumerate(candidates) if i != j
                     and (_same_flight(row.arc, other.arc, self.cfg.analyze) or owned & other_owned)}
        for i, (row, supported, _) in enumerate(candidates):
            if i in ambiguous:
                continue
            arc = row.arc
            self._new.append(PrefixConfirmation(row.event, arc, row.hand_line,
                                                self._now, "supplemental_prefix", dict(
                                                    anchor_primary_times=[p.event.t for p in primary[:2]],
                                                    anchor_alternate_times=[alternate[i].event.t for i in
                                                                            (first[0], second[0])],
                                                    supplemental_frames=sorted({p.frame_idx for p in supported}),
                                                    supplemental_times=sorted({p.t for p in supported}),
                                                    apex_t=arc.apex_t(),
                                                )))
            self.supplemental_total += 1

    def feed(self, primary: list[Detection], supplemental: list[Detection], t: float):
        if any(p.t > t + 1e-6 for p in [*primary, *supplemental]):
            raise ValueError("positions cannot be supplied before their observation time")
        self._now = t
        self._new = []
        self.primary.feed(primary, t)
        if self._decided:
            return list(self._new)
        cut = t - 2*self.cfg.window_s
        # Once the leading evidence has expired, later flights cannot resolve
        # the original prefix. Stop the alternate engine as well as releasing
        # its buffers: otherwise unmatched first anchors grow the primary
        # history and the reconciliation scan for the rest of a long recording.
        if any(row.arc.t_start < cut for row in
               (*self._primary_events, *self._alternate_events)):
            self._close_prefix()
            return list(self._new)
        self._points.extend(supplemental)
        self._points = deque(p for p in self._points if p.t >= cut)
        self._alternate_events = deque(r for r in self._alternate_events if r.event.t >= cut)
        self.alternate.feed([*primary, *supplemental], t)
        self._reconcile()
        if self._decided:
            self._close_prefix()
        return list(self._new)

    def finalize(self):
        self._new = []
        self.primary.finalize()
        if not self._decided:
            self.alternate.finalize()
            self._reconcile()
        self._close_prefix()
        return list(self._new)


def _propose_anchored_prefix(
    primary: list[Detection], supplemental: list[Detection], frames: list[tuple[int, float]],
) -> dict:
    """Build an intermediate proposal ledger on the decoded source clock.

    ``frames`` contains every decoded frame from zero with native timestamps
    rebased to zero. Proposals enter at observation time; generation/availability
    latency is unmeasured. The returned hypotheses require source review before inclusion in published counts.
    """
    primary_keys = {p.model_dump_json() for p in primary}
    if any(p.model_dump_json() in primary_keys for p in supplemental):
        raise ValueError("supplemental positions must exclude exact primary rows; supply proposals only")
    if not frames:
        raise ValueError("frame receipt must have strictly increasing unique frames and times")
    previous_t = None
    for expected_index, (index, t) in enumerate(frames):
        valid_time = (isinstance(t, (int, float)) and not isinstance(t, bool)
                      and isfinite(t) and t >= 0)
        if (type(index) is not int or index != expected_index or not valid_time
                or (previous_t is None and abs(t) > 1e-6)
                or (previous_t is not None and t <= previous_t)):
            raise ValueError("frame receipt must have strictly increasing unique frames and times")
        previous_t = t
    clocks = dict(frames)
    grouped = [defaultdict(list), defaultdict(list)]
    for bank, points in zip(grouped, (primary, supplemental)):
        for detection in points:
            if detection.frame_idx not in clocks or abs(clocks[detection.frame_idx]-detection.t) > 1e-6:
                raise ValueError("detection does not agree with frame receipt clock")
            bank[detection.frame_idx].append(detection)
    engine = AnchoredPrefixRecovery()
    reports = []
    issue_frame = None

    def append(rows, phase):
        reports.extend(dict(estimated_event_t=r.event.t, x=r.event.x,
                            fit=r.arc.model_dump(), hand_line_y=r.hand_line,
                            issued_t=r.issued_t, issued_frame=issue_frame, source=r.source, phase=phase, evidence=r.evidence) for r in rows)

    for issue_frame, t in frames:
        append(engine.feed(grouped[0][issue_frame], grouped[1][issue_frame], t), "feed")
    append(engine.finalize(), "finalize")
    primary_fits = [Arc.model_validate(r["fit"]) for r in reports if r["source"] == "primary"]
    withheld = [r for r in reports if r["source"] == "supplemental_prefix"
                and any(_same_flight(Arc.model_validate(r["fit"]), a, engine.cfg.analyze)
                        for a in primary_fits)]
    reports = [r for r in reports if r not in withheld]
    return dict(
        experimental=True, clock_mode="observation_time_simulation",
        availability="proposal availability is unmeasured; this is not a live latency result",
        primary_state=engine.primary.finalize().model_dump(),
        supplemental_catches_total=sum(r["source"] == "supplemental_prefix" for r in reports),
        withheld_primary_backfills=withheld,
        catches_total=len(reports), confirmations=reports,
    )
