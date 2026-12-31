"""Detections -> SessionResult: the full event core in one call (spec §3 data flow)."""
from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Callable
from functools import cache, partial
from itertools import pairwise

from pydantic import BaseModel, ConfigDict, Field, model_validator

from juggletrack.arcs.extract import (
    ARC_DEDUP_OVERLAP_FRAC,
    ARC_DEDUP_TRAJ_TOL,
    ball_box,
    dedup_parallel_arcs,
    extract_arcs,
    picture_shape,
    second_flights,
    shows_copies,
    without_repeats,
    without_shadows,
)
from juggletrack.arcs.uncounted import (
    around_missing,
    hidden_streaks,
    lacks_catches,
    missing_streaks,
    uncounted_stretches,
)
from juggletrack.detect.cluster import cluster_detections
from juggletrack.events import CATCH_EXTRAPOLATION_MARGIN, catch_witness_margin
from juggletrack.events.catches import derive_events, hand_line_crossings
from juggletrack.events.carry import trim_hand_carry
from juggletrack.events.drops import detect_drops
from juggletrack.events.handline import estimate_hand_line
from juggletrack.events.missed import mark_missed_flights
from juggletrack.events.runs import TOGETHER, segment_runs
from juggletrack.events.validate import is_drift_cohort
from juggletrack.types import Arc, Detection, PartStreak, Run, SessionResult, UncountedPart


class AnalyzeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    estimate_contact_times: bool = True
    recover_regular_cascades: bool = True
    recover_stable_apexes: bool = True
    recover_noisy_flights: bool = False

    g_range: tuple[float, float] = (0.1, 16.0)
    resid_tol: float = Field(0.02, gt=0)
    min_points: int = Field(6, ge=1)
    min_duration: float = 0.15
    # Greedy linker's per-step gates (extract_arcs defaults): how far ahead in
    # time / normalized distance a fragment may look for its next point.
    # Fixed too tight and closer-framed footage with wider per-sample
    # displacement links nothing (see docs/superpowers/plans/
    # 2026-07-16-plan3-flywheel-turn2-findings.md).
    # 0.12 -> 0.18: 0.12s tolerated zero consecutive missed-detection frames
    # at 24fps stride-2 (and only ~2 at 30fps stride-1); turn-4's outdoor
    # holdout showed 3-4 consecutive-frame detection gaps that exceeded the
    # old budget and cost 60% of that video's real misses (see
    # docs/superpowers/sdd/turn4-diagnosis.md). 0.18s tolerates 3 missed
    # frames at 24fps. Mirrors extract_arcs's default -- keep them in sync.
    link_max_dt: float = Field(0.18, gt=0)
    link_max_dist: float = Field(0.08, gt=0)
    em_iters: int = Field(5, ge=1)
    gap_factor: float = 1.3
    min_arcs: int = 3
    # Static-detection pre-filter (extract_arcs's filter_static_detections):
    # drops detections stuck in one cell-sized spatial bin across more than
    # static_max_span_s of video -- background false positives that would
    # otherwise poison the greedy linker (see docs/superpowers/plans/
    # 2026-07-16-plan3-flywheel-turn2-findings.md).
    static_cell: float = Field(0.03, gt=0)
    static_max_span_s: float = 1.5
    # Seconds of overshoot tolerance before an unconfirmed "stop" is
    # reclassified "video_end". It is the floor of the catch witness margin
    # (events.catch_witness_margin) and grows with the flight that ends the
    # run in the same way, so the two checks agree on what counts as
    # "confirmed by real data": a run's end_t comes from the same falling
    # hand-line crossing a catch would need to be witnessed at.
    video_end_margin: float = CATCH_EXTRAPOLATION_MARGIN
    # Merge near-duplicate detector boxes before extraction. Zero disables it.
    # Tuned on 22 development videos, not a held-out set; stronger merging
    # can erase real balls at crossings. See docs/parameter-tuning.md.
    cluster_merge_dist: float = 0.012
    # Suppress arcs that follow the same trajectory for most of their overlap.
    # These gates complement box clustering; they do not solve every duplicate
    # storm. In particular ss3_id_110 remains a known failure.
    arc_dedup_overlap_frac: float = ARC_DEDUP_OVERLAP_FRAC
    arc_dedup_traj_tol: float = ARC_DEDUP_TRAJ_TOL

    @model_validator(mode="after")
    def _validate_cluster_merge_dist(self) -> "AnalyzeConfig":
        if not self.g_range[0] < self.g_range[1]:
            raise ValueError(f"g_range must be (low, high) with low < high (got {self.g_range})")
        if self.cluster_merge_dist < 0:
            raise ValueError(
                f"cluster_merge_dist must be >= 0 (got {self.cluster_merge_dist})"
            )
        if not 0.0 <= self.arc_dedup_overlap_frac <= 1.0:
            raise ValueError(
                f"arc_dedup_overlap_frac must be in [0, 1] "
                f"(got {self.arc_dedup_overlap_frac})"
            )
        if self.arc_dedup_traj_tol < 0.0:
            raise ValueError(
                f"arc_dedup_traj_tol must be >= 0 (got {self.arc_dedup_traj_tol})"
            )
        return self


def _ending_flight_s(run: Run, arcs: list[Arc], hand_line: float) -> float:
    """Hand line to hand line time of the arc whose falling crossing is the
    run's end_t, or 0.0 when no arc's is (segment_runs then took an arc's
    t_end)."""
    by_id = {arc.id: arc for arc in arcs}
    for arc_id in run.arc_ids:
        crossings = hand_line_crossings(by_id[arc_id], hand_line) if arc_id in by_id else None
        if crossings is not None and crossings[1] == run.end_t:
            return crossings[1] - crossings[0]
    return 0.0


def _events_from_arcs(
    arcs: list[Arc], dets_t_last: float, cfg: AnalyzeConfig, *,
    hand_line_override: float | None = None, together: float = TOGETHER,
) -> SessionResult:
    """Post-extraction tail shared by every arc-set consumer (spec §3 data flow).

    Everything after arc extraction is identical whether the arcs came from
    ``analyze_detections``'s single global extraction or from
    ``oracle_events``'s per-ball extraction + union (see
    ``juggletrack.data.meschke_import``): hand-line estimate, throw/catch
    derivation, run segmentation, drop detection, and the video-end
    reclassification, all keyed only off the arc list and the timestamp of
    the last real observation (``dets_t_last``) — never off how the arcs
    were produced. Extracted so both callers share one code path instead of
    two copies that could drift out of sync.

    ``hand_line_override``: when given, skip re-estimating the hand line
    from ``arcs`` and use this value for every downstream derivation
    instead (throw/catch derivation, run segmentation, drop detection).
    RealtimeAnalyzer uses this so its EMA-smoothed hand line drives EVERY
    derivation in a cycle, not just ``derive_events`` — see
    ``pipeline/realtime.py``'s module docstring (E2 fix) for the bug this
    closes: without a single shared line, the same arc could be counted as
    a catch per one line and a drop per the other.
    """
    hand_line = hand_line_override if hand_line_override is not None else estimate_hand_line(arcs)
    throws, catches = derive_events(arcs, hand_line)
    runs = segment_runs(
        arcs, throws, catches, hand_line,
        gap_factor=cfg.gap_factor, min_arcs=cfg.min_arcs, together=together,
    )

    # Drift-cohort run gate (spec §4 validator): a self-consistent slow-drift
    # junk cohort can pass every arc-level check (each arc individually looks
    # like a plausible ballistic flight) yet be one object drifting across the
    # frame rather than juggling. Reject such a run outright; the conditions
    # that define the cohort are in is_drift_cohort's docstring. The run's
    # arcs stay in `arcs` (and in any other surviving run's arc_ids) untouched.
    #
    # This must run BEFORE detect_drops: a rejected run's arcs can still look
    # like a floor-descending "drop" in isolation (e.g. a drift path that
    # never returns to hand height), and detect_drops has no way to know the
    # run it belongs to was just thrown out. Gating first means a junk run's
    # arcs never reach detect_drops at all, so they can't mint a DropEvent
    # that would otherwise leak into SessionResult.drops even though the
    # corresponding run is absent from SessionResult.runs.
    by_id = {a.id: a for a in arcs}
    runs = [
        run for run in runs
        if not is_drift_cohort([by_id[i] for i in run.arc_ids if i in by_id])
    ]

    drops, runs = detect_drops(arcs, runs, hand_line)

    final: list[Run] = []
    for run in runs:
        # A "stop"-tagged run's end_t is only trustworthy when it lands at or
        # before the last thing actually observed: a fully-witnessed catch's
        # analytic hand-line-crossing time sits within a frame of the last
        # detection. When the video/detection stream cuts out before the arc
        # reaches the hand line, end_t is extrapolated from the fitted
        # parabola well past t_last — that overshoot (not a small gap toward
        # t_last) is the signal that the ending is unconfirmed.
        overshoot = run.end_t - dets_t_last
        if run.end_reason == "stop" and overshoot > cfg.video_end_margin:
            flight_s = _ending_flight_s(run, arcs, hand_line)
            if overshoot > catch_witness_margin(flight_s, cfg.video_end_margin):
                run = run.model_copy(update={"end_reason": "video_end"})
        final.append(run)

    return SessionResult(
        runs=final, drops=drops, arcs=arcs, hand_line_y=hand_line,
        meta={"t_last": dets_t_last},
    )


def _supplement_stable_run(
    result: SessionResult, dets: list[Detection], t_last: float, cfg: AnalyzeConfig,
    *, relink: Callable[[], list[Arc]] | None = None, used: list[Detection] | None = None,
) -> SessionResult:
    """Add witnessed flights without joining streaks or replacing an existing fit.

    The proposals hold every second box and every shadow again. With ``used``,
    the boxes that show which flights those are, ``without_repeats`` leaves them out.
    """
    from juggletrack.arcs.recover import (
        accept_stable_flights, propose_apex_flights, recover_relinked_flights, stable_cohort,
    )

    arcs = result.arcs
    hand = result.hand_line_y
    run = result.runs[0]
    kept_ids = set(run.arc_ids)
    cohort = stable_cohort([a for a in arcs if a.id in kept_ids], hand, cfg.resid_tol)
    if cohort is None:
        return result
    if relink is None:
        proposals = propose_apex_flights(
            dets, resid_tol=cfg.resid_tol, link_max_dt=cfg.link_max_dt,
            link_max_dist=cfg.link_max_dist, static_cell=cfg.static_cell,
            static_max_span_s=cfg.static_max_span_s,
        )
    else:
        proposals = relink()
    proposals = [p for p in proposals if run.start_t <= p.apex_t() <= run.end_t]
    if relink is None:
        augmented = accept_stable_flights(
            arcs, proposals, hand, resid_tol=cfg.resid_tol, min_points=cfg.min_points,
            min_duration=cfg.min_duration, cohort=cohort, shape=picture_shape(dets),
        )
        if used is not None:
            augmented = without_repeats(
                augmented, len(arcs), used, overlap_frac=cfg.arc_dedup_overlap_frac)
    else:
        augmented = recover_relinked_flights(arcs, proposals, dets, hand, run, cfg, cohort)
    added = len(augmented) - len(arcs)
    if not added:
        return result

    def one_longer_run(together: float) -> SessionResult | None:
        """The new count, if it is still one run and has each added catch."""
        longer = _events_from_arcs(
            augmented, t_last, cfg, hand_line_override=hand, together=together)
        if len(longer.runs) != 1 or longer.drops:
            return None
        whole = kept_ids.issubset(longer.runs[0].arc_ids)
        return longer if whole and longer.runs[0].catches == run.catches + added else None

    candidate = one_longer_run(TOGETHER)
    if candidate is None:
        return result
    # A second flight beside each ball fits into the run too, because both throws count as
    # one moment. If each counts for itself, the period falls to 0 and the run breaks up.
    if used is None and one_longer_run(0.0) is None:
        return result
    revised = candidate.runs[0]
    if relink is not None:
        if (revised.start_t, revised.end_t) != (run.start_t, run.end_t):
            return result
        candidate.meta["noisy_flights_recovered"] = added
    return candidate


def _with_second_balls(
    result: SessionResult, flights: list[Arc], dets: list[Detection], used: list[Detection],
    t_last: float, cfg: AnalyzeConfig,
) -> SessionResult:
    """Count both balls where two are thrown together, if nothing else changes.

    ``flights`` are all flights, with both of each such pair, and ``used`` the
    boxes that tell them from one ball seen twice. A run of one ball and its
    copy keeps its first count, also if other runs gain second balls.
    """
    arcs, second = second_flights(result.arcs, flights, used)
    next_id = max((a.id for a in arcs), default=-1) + 1
    second = [a.model_copy(update={"id": next_id + i}) for i, a in enumerate(second)]
    extended = without_repeats(
        [*arcs, *second], len(arcs), used, overlap_frac=cfg.arc_dedup_overlap_frac)
    count = partial(_events_from_arcs, dets_t_last=t_last, cfg=cfg,
                    hand_line_override=result.hand_line_y)
    candidate = count(extended) if len(extended) > len(arcs) else result
    copied = {
        i for run in candidate.runs
        if shows_copies([a for a in candidate.arcs if a.id in run.arc_ids], used)
        for i in run.arc_ids}
    if copied:
        candidate = count([
            *(a for a in result.arcs if a.id in copied),
            *(a for a in extended if a.id not in copied)])
    elif cfg.recover_stable_apexes and len(candidate.runs) == 1 and not candidate.drops:
        # Far from the camera, flights are missed more often. Those of second balls fit now.
        candidate = _supplement_stable_run(candidate, dets, t_last, cfg, used=used)
    if not _keeps_events(result, candidate) or shows_copies(candidate.arcs, used):
        return result
    candidate.meta.update(result.meta)
    return candidate


def _keeps_events(before: SessionResult, after: SessionResult) -> bool:
    """Whether each catch and drop is still there at its moment, and no run is split."""
    from juggletrack.events.catches import landing_catches

    caught = {c.arc_id: c.t for c in landing_catches(after)}
    return (
        all(abs(caught.get(c.arc_id, math.inf) - c.t) < TOGETHER for c in landing_catches(before))
        and all(any(abs(d.t - n.t) < TOGETHER for n in after.drops) for d in before.drops)
        and all(any(set(r.arc_ids) <= set(n.arc_ids) for n in after.runs) for r in before.runs))


def _undo_flat_stitch(
    result: SessionResult, before_stitch: list[Arc], dets: list[Detection], t_last: float,
    cfg: AnalyzeConfig,
) -> SessionResult:
    """Replace an uncredited stitch only if its entire run can be checked again."""
    from juggletrack.arcs.recover import recover_flat_stitch

    arcs = recover_flat_stitch(result, before_stitch, dets, cfg)
    if arcs is None:
        return result
    candidate = _events_from_arcs(arcs, t_last, cfg, hand_line_override=result.hand_line_y)
    if candidate.drops != result.drops or len(candidate.runs) != len(result.runs):
        return result
    old_ids = {a.id for a in result.arcs}
    new_ids = {a.id for a in arcs}
    added = new_ids - old_ids
    for old, new in zip(result.runs, candidate.runs, strict=True):
        if set(old.arc_ids) <= new_ids:
            if old != new:
                return result
            continue
        # Removing a flat extrapolation can shorten this run, but must
        # never extend it, join two attempts or move a catch across runs.
        expected = (set(old.arc_ids) & new_ids) | added
        if (set(new.arc_ids) != expected or new.catches != old.catches + len(added)
                or new.end_reason != old.end_reason
                or new.start_t < old.start_t or new.end_t > old.end_t):
            return result

    return _preserve_reports(result, candidate, added, dets, cfg)


def _preserve_reports(
    result: SessionResult, candidate: SessionResult, added: set[int],
    dets: list[Detection], cfg: AnalyzeConfig,
) -> SessionResult:
    from juggletrack.events.catches import landing_catches
    from juggletrack.events.contact_motion import timed_catches

    # Assigning boxes to a restored flight can change even a neighboring
    # flight's motion-based timestamp. Preserve every old report exactly.
    if cfg.estimate_contact_times:
        original = timed_catches(dets, result)
        candidate.catches = timed_catches(dets, candidate)
        reports = candidate.catches
    else:
        original, reports = landing_catches(result), landing_catches(candidate)
    revised = {c.arc_id: c for c in reports}
    if not added.issubset(revised) or any(revised.get(c.arc_id) != c for c in original):
        return result
    candidate.meta.update(result.meta)
    candidate.meta["noisy_flights_recovered"] = result.meta.get("noisy_flights_recovered", 0) + len(added)
    return candidate


def _recover_restarts(
    result: SessionResult, dets: list[Detection], t_last: float, cfg: AnalyzeConfig,
    relink: Callable[[], list[Arc]],
) -> SessionResult:
    """Recover inside a steady run even when practice continued after a pause."""
    from juggletrack.arcs.recover import recover_relinked_flights, stable_cohort
    from juggletrack.events.catches import landing_catches

    hand = result.hand_line_y
    catches = landing_catches(result)
    proposals: list[Arc] | None = None
    arcs = result.arcs
    additions: list[set[int]] = []
    # A run can split in the middle of a fumble. Only a gap that no
    # detection link can cross separates another attempt from the drop.
    breaks: list[float] = []
    if result.drops:
        observed = sorted(d.t for d in dets)
        breaks = [b for a, b in pairwise(observed) if b - a > cfg.link_max_dt]
    drop_sections = {bisect_right(breaks, drop.t) for drop in result.drops}
    for run in result.runs:
        if drop_sections:
            first = bisect_right(breaks, run.start_t)
            last = bisect_right(breaks, run.end_t)
            if run.end_reason != "stop" or any(first <= i <= last for i in drop_sections):
                additions.append(set())
                continue
        ids = set(run.arc_ids)
        cohort = stable_cohort([a for a in result.arcs if a.id in ids], hand, cfg.resid_tol)
        times = [c.t for c in catches if c.arc_id in ids]
        if cohort is None or len(times) < 2:
            additions.append(set())
            continue
        if proposals is None:
            proposals = relink()
        # Require counted landings on both sides. Never fill the pause.
        inside = [
            a for a in proposals if run.start_t <= a.apex_t() <= run.end_t
            and (roots := hand_line_crossings(a, hand)) and times[0] < roots[1] < times[-1]
        ]
        augmented = recover_relinked_flights(
            arcs, inside, dets, hand, run, cfg, cohort, require_rethrow=True,
        )
        additions.append({a.id for a in augmented[len(arcs):]})
        arcs = augmented

    if len(arcs) == len(result.arcs):
        return result
    candidate = _events_from_arcs(arcs, t_last, cfg, hand_line_override=hand)
    if candidate.drops != result.drops or len(candidate.runs) != len(result.runs):
        return result
    for old, new, added in zip(result.runs, candidate.runs, additions, strict=True):
        if not added and old != new:
            return result
        if (set(new.arc_ids) != set(old.arc_ids) | added or new.catches != old.catches + len(added)
                or (new.start_t, new.end_t, new.end_reason) != (old.start_t, old.end_t, old.end_reason)):
            return result
    return _preserve_reports(result, candidate, set().union(*additions), dets, cfg)


def _restore_truncated_flights(
    result: SessionResult, dets: list[Detection], t_last: float, cfg: AnalyzeConfig,
    relink: Callable[[], list[Arc]], *, join_short_falls: bool,
) -> SessionResult:
    """Accept longer descents only if the existing runs, reports and fall checks agree."""
    from juggletrack.arcs.parked_fall import mark_parked_fall
    from juggletrack.arcs.recover import complete_descents

    changes: dict[int, Arc] = {}
    for run in result.runs:
        changes.update(complete_descents(result, dets, run, cfg, relink))
    if not changes:
        return result

    hand = result.hand_line_y
    arcs = [changes.get(a.id, a) for a in result.arcs]
    candidate = _events_from_arcs(arcs, t_last, cfg, hand_line_override=hand)
    if candidate.drops or len(candidate.runs) != len(result.runs):
        return result
    for old, new in zip(result.runs, candidate.runs, strict=True):
        added = len(changes.keys() & set(old.arc_ids))
        if not added and old != new:
            return result
        if (new.arc_ids != old.arc_ids or new.throws != old.throws or new.catches != old.catches + added
                or (new.start_t, new.end_t, new.end_reason) != (old.start_t, old.end_t, old.end_reason)):
            return result

    # New descents change which observations are still free to reveal a fall.
    marked = mark_missed_flights(dets, arcs, hand, cfg.resid_tol, join_short_falls=join_short_falls)
    if marked != arcs or (len(candidate.runs) == 1 and mark_parked_fall(candidate, dets, cfg) != arcs):
        return result
    return _preserve_reports(result, candidate, set(changes), dets, cfg)


def _retry_sparse_cascade(
    result: SessionResult, dets: list[Detection], t_last: float, cfg: AnalyzeConfig, join_short_falls: bool,
    relink: Callable[[], list[Arc]],
) -> SessionResult:
    from juggletrack.arcs.local_cascade import recover_held_cascade, recover_sparse_cascade
    from juggletrack.arcs.parked_fall import mark_parked_fall
    from juggletrack.events.catches import landing_catches

    group = recover_sparse_cascade(result, dets, cfg)
    if group is None and result.runs[0].catches < len(result.arcs):
        group = recover_held_cascade(result, dets, cfg, relink)
    if group is None:
        return result
    arcs, hand = list(group.arcs), group.hand_line
    if group.pending is not None:
        arcs.append(group.pending)
    candidate = _events_from_arcs(arcs, t_last, cfg, hand_line_override=hand)
    if (len(candidate.runs) != 1 or candidate.drops or candidate.runs[0].catches != len(group.arcs)
            or mark_missed_flights(dets, arcs, hand, cfg.resid_tol, join_short_falls=join_short_falls) != arcs
            or mark_parked_fall(candidate, dets, cfg) != arcs):
        return result
    if group.pending is not None and candidate.runs[0].end_reason != "video_end":
        return result
    if hand == result.hand_line_y or group.pending is not None:
        # Extending an uncounted fragment can add an event under its old ID.
        added = {a.id for a in group.arcs} - {c.arc_id for c in landing_catches(result)}
        return _preserve_reports(result, candidate, added, dets, cfg)
    candidate.meta["sparse_flights_recovered"] = len(arcs)
    return candidate


def _remove_split_descents(
    result: SessionResult, dets: list[Detection], raw: list[Detection], t_last: float, cfg: AnalyzeConfig,
    relink: Callable[[], list[Arc]], *, join_short_falls: bool,
) -> SessionResult:
    """Leave the apex-spanning catch and every other report intact."""
    from juggletrack.arcs.parked_fall import mark_parked_fall
    from juggletrack.arcs.recover import split_descents
    from juggletrack.events.catches import reported_catches
    from juggletrack.events.contact_motion import timed_catches

    tails = split_descents(result, raw, cfg, relink)
    if not tails:
        return result
    arcs = [a for a in result.arcs if a.id not in tails]
    hand = result.hand_line_y
    candidate = _events_from_arcs(arcs, t_last, cfg, hand_line_override=hand)
    if len(candidate.runs) != len(result.runs) or candidate.drops:
        return result
    for old, new in zip(result.runs, candidate.runs, strict=True):
        removed = len(tails.intersection(old.arc_ids))
        if not removed:
            if old != new:
                return result
            continue
        if (new.arc_ids != [i for i in old.arc_ids if i not in tails]
                or new.catches != old.catches - removed or new.throws != old.throws - removed
                or (new.start_t, new.end_t, new.end_reason) != (old.start_t, old.end_t, old.end_reason)):
            return result
    if (mark_missed_flights(dets, arcs, hand, cfg.resid_tol, join_short_falls=join_short_falls) != arcs
            or (len(candidate.runs) == 1 and mark_parked_fall(candidate, dets, cfg) != arcs)):
        return result
    if cfg.estimate_contact_times:
        candidate.catches = timed_catches(dets, candidate)
    if reported_catches(candidate) != [c for c in reported_catches(result) if c.arc_id not in tails]:
        return result
    candidate.meta.update(result.meta)
    candidate.meta["split_descents_removed"] = len(tails)
    return candidate


def _confirm_bouncing_fall(result: SessionResult, dets: list[Detection], cfg: AnalyzeConfig) -> SessionResult:
    from juggletrack.arcs.bouncing_fall import mark_bouncing_falls

    arcs = mark_bouncing_falls(result, dets, cfg)
    if arcs is result.arcs:
        return result
    drops, runs = detect_drops(arcs, result.runs, result.hand_line_y)
    changed = {a.id for a, old in zip(arcs, result.arcs, strict=True) if a != old}
    if ({d.arc_id for d in drops if d.arc_id in changed} != changed
            or [d for d in drops if d.arc_id not in changed] != result.drops):
        return result
    return result.model_copy(update={"arcs": arcs, "drops": drops, "runs": runs})


def analyze_detections(
    dets: list[Detection], config: AnalyzeConfig | None = None, *, whole_recording: bool = True,
    recover_merged_flights: bool = True, rejected_parallel: list[Arc] | None = None,
    join_short_falls: bool = False,
) -> SessionResult:
    """Count a recording, or analyze a rolling window with causal fragment recovery."""
    cfg = config or AnalyzeConfig()
    raw = dets
    dets = cluster_detections(dets, merge_dist=cfg.cluster_merge_dist)
    if not dets:
        return SessionResult()

    extract = partial(
        extract_arcs, dets, g_range=cfg.g_range, resid_tol=cfg.resid_tol,
        min_points=cfg.min_points, min_duration=cfg.min_duration,
        link_max_dt=cfg.link_max_dt, link_max_dist=cfg.link_max_dist,
        em_iters=cfg.em_iters,
        static_cell=cfg.static_cell, static_max_span_s=cfg.static_max_span_s,
        # Full recordings retain the validated offline recovery. Rolling
        # windows restrict two-apex repair to a previously restored stationary
        # parent; calibration/enrollment explicitly excludes all recovery.
        recovery_mode=("off" if not recover_merged_flights else
                       "whole-recording" if whole_recording else "streaming"),
    )
    revisit = whole_recording and cfg.recover_noisy_flights and recover_merged_flights
    before_stitch: list[Arc] = []
    before_gravity: list[Arc] = []
    used: list[Detection] = []
    joined_pairs: list[tuple[Arc, Arc]] = []
    if whole_recording:
        # Counted first without second balls, so that these can only add to the count.
        whole = partial(extract, joined_pairs=joined_pairs)
        if revisit:
            relink = cache(partial(whole, smooth_velocity=True))
        initial = whole(before_stitch=before_stitch, before_gravity=before_gravity, used=used)
    else:
        initial = extract(used=used)
    dedup = partial(dedup_parallel_arcs, overlap_frac=cfg.arc_dedup_overlap_frac,
                    traj_tol=cfg.arc_dedup_traj_tol)
    arcs = dedup(initial) if whole_recording else dedup(without_shadows(
        initial, used, overlap_frac=cfg.arc_dedup_overlap_frac, traj_tol=cfg.arc_dedup_traj_tol,
    ), ball=ball_box(used))
    if rejected_parallel is not None and len(arcs) < len(initial):
        kept_ids = {a.id for a in arcs}
        rejected_parallel.extend(a for a in initial if a.id not in kept_ids)
    t_last = max(d.t for d in dets)
    # One flight of two that are close together shows the hands. The second can be
    # cut in the air by the edge of a live window, and its end would move the line.
    hand_line = estimate_hand_line(dedup(arcs))
    trim = partial(
        trim_hand_carry, dets, hand=hand_line, tol=cfg.resid_tol, link_max_dt=cfg.link_max_dt,
        g_range=cfg.g_range, min_points=cfg.min_points, min_duration=cfg.min_duration,
    )
    arcs = trim(arcs)
    result = _events_from_arcs(arcs, t_last, cfg, hand_line_override=hand_line)
    if whole_recording and cfg.recover_regular_cascades and len(result.runs) >= 2:
        from juggletrack.arcs.cascade import recover_cascade

        recovered = recover_cascade(
            dets, result, tol=.7 * cfg.resid_tol, min_points=cfg.min_points,
            min_duration=cfg.min_duration, g_range=cfg.g_range,
            max_gap=cfg.link_max_dt, max_distance=cfg.link_max_dist,
        )
        if recovered is not None:
            flights, hand = recovered
            candidate = _events_from_arcs(flights, t_last, cfg, hand_line_override=hand)
            if (len(candidate.runs) == 1 and not candidate.drops
                    and candidate.runs[0].catches == len(flights)):
                result = candidate
                result.meta["regular_cascade_recovered"] = 1
    if (whole_recording and len(result.runs) == 1 and not result.drops
            and not result.meta.get("regular_cascade_recovered")):
        if cfg.recover_stable_apexes:
            result = _supplement_stable_run(result, dets, t_last, cfg)
        # Complete ordinary recovery first so the second pass cannot replace it.
        if revisit:
            result = _supplement_stable_run(result, dets, t_last, cfg, relink=relink)
    if revisit and result.runs:
        repaired = _undo_flat_stitch(result, before_stitch, dets, t_last, cfg)
        if repaired is result and len(result.runs) > 1 and not result.drops:
            repaired = _recover_restarts(result, dets, t_last, cfg, relink)
        result = repaired
    if revisit and before_gravity:
        from juggletrack.arcs.recover import crossing_flights, witnessed_cascade

        flights = crossing_flights(before_gravity, result, cfg)
        if flights:
            candidate = _events_from_arcs(flights, t_last, cfg)
            if witnessed_cascade(result, candidate, dets, cfg):
                result = candidate
                result.meta["crossing_flights_recovered"] = 1
    # The crossing recovery leaves out the lifts of a hand. They are no second balls.
    if whole_recording and not result.meta.get("crossing_flights_recovered"):
        flights = trim(extract() if joined_pairs else initial)
        result = _with_second_balls(result, flights, dets, used, t_last, cfg)
    event_dets = dets
    if revisit and not result.arcs:
        from juggletrack.arcs.local_cascade import recover_parked_cascade

        retry = recover_parked_cascade(dets, cfg)
        if retry is not None:
            group, moving = retry
            candidate = _events_from_arcs(list(group.arcs), t_last, cfg, hand_line_override=group.hand_line)
            if len(candidate.runs) == 1 and not candidate.drops and candidate.runs[0].catches == len(group.arcs):
                result = candidate
                event_dets = moving
                result.meta["parked_flights_recovered"] = len(group.arcs)
    # Check the final flights before retrying attempts separated from a drop.
    marked = mark_missed_flights(
        event_dets, result.arcs, result.hand_line_y, cfg.resid_tol, join_short_falls=join_short_falls,
    )
    missed = [a.id for a in marked if a.missed_fall_t is not None]
    if revisit and len(result.runs) == 1 and not result.drops and not missed:
        from juggletrack.arcs.parked_fall import mark_parked_fall

        marked = mark_parked_fall(result, event_dets, cfg)
        missed = [a.id for a in marked if a.missed_fall_t is not None]
        if missed:
            result.meta["hidden_drop_found"] = missed[0]
    if missed:
        meta = result.meta
        result = _events_from_arcs(marked, t_last, cfg, hand_line_override=result.hand_line_y)
        result.meta.update(meta)
    if revisit and result.drops and len(result.runs) > 1:
        # Finish identifying losses first. An added flight must neither
        # hide an existing fall nor turn another landing into a miss.
        retry = _recover_restarts(result, dets, t_last, cfg, partial(extract, smooth_velocity=True))
        if retry is not result and mark_missed_flights(
            event_dets, retry.arcs, retry.hand_line_y, cfg.resid_tol, join_short_falls=join_short_falls,
        ) == retry.arcs:
            result = retry
    if revisit and result.runs and not result.drops and not missed:
        result = _restore_truncated_flights(
            result, event_dets, t_last, cfg, relink, join_short_falls=join_short_falls,
        )
    if revisit and len(result.runs) == 1 and not result.drops and not missed and result.catches is None:
        result = _retry_sparse_cascade(
            result, event_dets, t_last, cfg, join_short_falls, lambda: dedup(extract(frame_assignment=True)),
        )
    if revisit and result.drops and not missed and result.catches is None:
        from juggletrack.arcs.local_cascade import recover_held_cascade

        group = recover_held_cascade(result, event_dets, cfg, lambda: dedup(extract(frame_assignment=True)))
        if group is not None:
            flights = list(group.arcs)
            retry = _events_from_arcs(flights, t_last, cfg, hand_line_override=group.hand_line)
            if (len(retry.runs) == 1 and not retry.drops and retry.runs[0].catches == len(flights)
                    and mark_missed_flights(event_dets, flights, group.hand_line, cfg.resid_tol,
                                            join_short_falls=join_short_falls) == flights):
                result = retry
                result.meta["held_cascade_recovered"] = len(flights)
    if whole_recording and cfg.estimate_contact_times and result.runs and result.catches is None:
        from juggletrack.events.contact_motion import timed_catches

        result.catches = timed_catches(event_dets, result)
    if revisit and result.runs and not result.drops and not missed:
        result = _remove_split_descents(
            result, event_dets, raw, t_last, cfg, relink, join_short_falls=join_short_falls,
        )
    # n_detections is the RAW input count (pre-clustering), matching
    # oracle_events' meaning of the same key (meschke_import.py) so the two
    # are comparable; n_detections_clustered is the post-clustering count
    # (without the boxes at confidence 0, which clustering leaves out),
    # the merge-rate diagnostic n_detections alone used to conflate with the
    # raw count when this stage briefly rebound `dets` before recording it.
    result.meta["n_detections"] = len(raw)
    result.meta["n_detections_clustered"] = len(dets)
    if whole_recording and recover_merged_flights:
        def alone(start: float, end: float) -> UncountedPart:
            runs = analyze_detections([d for d in raw if start <= d.t < end], cfg,
                                      join_short_falls=join_short_falls).runs
            streaks = [PartStreak(start_t=r.start_t, end_t=r.end_t, catches=r.catches) for r in runs]
            return UncountedPart(start_t=start, end_t=end, catches=sum(s.catches for s in streaks), streaks=streaks)

        parts = []
        for span in uncounted_stretches(before_gravity, result):
            part = alone(*span)
            if not lacks_catches(part, result.runs):
                continue
            # Someone who counts this part alone must not lose a streak that is counted here.
            if hidden_streaks(part, result.runs) and (span := around_missing(part, result.runs)):
                shorter = alone(*span)
                wanted = [*result.runs, *missing_streaks(part, result.runs)]
                if lacks_catches(shorter, result.runs) and not hidden_streaks(shorter, wanted):
                    part = shorter
            parts.append(part)
        result.uncounted = parts or None
    # Finish all catch recovery first. A rebound can confirm a loss on
    # an uncounted flight without changing any later catches.
    if revisit and result.runs:
        result = _confirm_bouncing_fall(result, event_dets, cfg)
    return result
