"""Global arc extraction: detections -> ballistic arcs (hard-assignment EM).

Identity-free by design: works on the unordered detection cloud, so track-ID
switches upstream cannot corrupt results (spec section 4).
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator
from itertools import compress
from struct import pack
from typing import Literal, NamedTuple

import numpy as np

from juggletrack.arcs.fit import (
    fit_arc, points_array, record_members, values_of, x_residuals, y_residuals,
)
from juggletrack.events import FLOOR_MARGIN
from juggletrack.events.catches import derive_events, hand_line_crossings
from juggletrack.events.handline import estimate_hand_line
from juggletrack.step_memory import UNKNOWN, step_memory
from juggletrack.types import Arc, Detection

MergeRecoveryMode = Literal["whole-recording", "streaming", "off"]

_EM_TIME_MARGIN = 0.15  # arcs may claim points this far beyond their current span
# Real flights share one gravity: an arc whose ay is further than this share
# from the cohort's is not a flight (see _gravity_prune).
_GRAVITY_BAND = 0.3
# Four flights never lower the upper gravity limit below this, and they lower it
# to this when fewer than four are long enough to measure. Gravity in frame
# heights per second squared is 9.81 over the height in metres that the frame
# shows at the juggler, so this one is a view 1.23 m high.
_USUAL_G_MAX = 8.0
# A ball that is held and shaken also tops out like a flight, but a shake is
# short. In a view of up to 2.5 m, one that is seen for 0.4 s has more gravity
# than a throw only if the ball moves about 11 cm or more each way, and one that
# is seen for 0.3 s only from about 6 cm. So only flights this long are measured,
# the longer length first (see fit_gravity_range).
_THROW_S = (0.4, 0.3)
# A flight that moves sideways faster than both of these is not a throw (see
# crosses_too_fast): picture widths per second, and metres per second.
_MAX_WIDTHS_PER_S = 0.6
_MAX_SIDEWAYS_M_S = 1.6
# Width over height of the picture where no detection has a box to read it from.
_USUAL_SHAPE = 16 / 9
# Distance in ball widths from which two flights at the same time are two balls
# (see side_by_side). Two boxes on one ball were at most 1.31 apart on the
# labelled clips.
_BALLS_APART = 1.5
# Share of the confidence of one ball that a second ball reaches (see equally_sure).
_AS_SURE = 2 / 3
# A shadow or a reflection keeps the same gap to its ball, within this many ball
# widths. The gap between two balls thrown together changed by more than 1 in the
# saved videos. It takes this many pairs to tell (see shows_copies).
_SAME_GAP = 0.3
_ENOUGH_PAIRS = 3

# A bin's detections only chain into one "occupancy run" while consecutive
# timestamps are within this many seconds of each other (see
# filter_static_detections). Comfortably above a normal per-frame/per-stride
# interval (a real object present in a cell keeps re-appearing every frame,
# with gaps this small) and comfortably below a real juggling cascade's
# throw-to-throw period (>=0.45s in every existing sim config): a juggled
# ball passing back through the same cell on a *later* throw always leaves a
# gap well past this, so it starts a new run instead of extending one that
# spans the whole video.
_STATIC_RUN_GAP_S = 0.15


def filter_static_detections(
    dets: list[Detection], *, cell: float = 0.03, max_span_s: float = 1.5
) -> list[Detection]:
    """Drop detections parked in one spatial cell for too long: static clutter,
    not a ball.

    Field motivation: a fine-tuned detector can emit persistent high-confidence
    false positives at fixed image locations (background objects) on new-
    environment footage. The greedy nearest-neighbor linker in
    ``_link_fragments`` locks onto these static clusters and absorbs real ball
    detections into junk fragments, so filtering them out *before* linking is
    the fix (see docs/superpowers/plans/2026-07-16-plan3-flywheel-turn2-findings.md).

    Physics rationale: a juggled ball never *dwells* in one small region for
    long -- hand dwell is ~0.2-0.5s, and flights sweep across the frame. A
    detection cluster occupying one tiny spatial cell continuously across many
    seconds is therefore a static object, not a ball: bin detections into
    ``cell``-sized (x, y) grid cells (``floor(x/cell), floor(y/cell)``), and
    within each cell, chain consecutive (sorted-by-time) detections into
    "occupancy runs" -- a gap of more than ``_STATIC_RUN_GAP_S`` between
    neighbors starts a new run. Any cell with a run spanning more than
    ``max_span_s`` is judged static, and every detection in that cell is
    dropped (not just the offending run's points -- see the module-level
    comment above for why the gap threshold is chosen so this only ever
    matches genuine continuous presence). Survivors are returned in input
    order; bin membership and run spans are computed from each cell's own
    sorted timestamps regardless of input order, so this is order-invariant
    -- shuffling the input can't change which detections get kept.

    Why runs, not the raw (max t - min t) envelope: juggling is periodic --
    every same-hand throw starts and ends at the exact same hand position, so
    a real ball's own cell near a hand gets hit again on every later throw of
    that hand. The raw envelope across *all* those separate, brief visits
    spans nearly the whole video, indistinguishable by that measure alone
    from one continuously-present static object (confirmed empirically: on
    every multi-throw ``simulate_cascade`` scenario in this test suite, the
    raw-envelope version discards real detections, worst case 100% of them).
    A static object, unlike a revisited-but-otherwise-empty cell, is detected
    on essentially every frame throughout its whole span -- that continuity,
    not just the time envelope, is what "dwell" in the physics rationale
    above actually means, and is what the run-chaining picks out.

    v1 known gap: a static object that jitters across a cell boundary splits
    across two adjacent bins instead of landing in one. In the common case
    each split bin is *still* continuously occupied throughout the window
    (the object hasn't moved, so both bins keep getting hit on every frame)
    and both get dropped correctly anyway; only an unlucky short-looking
    timing pattern within one split bin could let a few of its points slip
    through. Not handled here.
    """
    static = _is_static(values_of(dets, "t", "x", "y"), cell, max_span_s)
    return list(compress(dets, (~static).tolist()))


def _is_static(txy: np.ndarray, cell: float, max_span_s: float) -> np.ndarray:
    """Which rows `filter_static_detections` drops."""
    if not len(txy):
        return np.zeros(0, dtype=bool)
    col, row = np.floor(txy[:, 1:] / cell).T
    if not (np.isfinite(col).all() and np.isfinite(row).all()):
        raise ValueError("a detection's position is not finite")
    order = np.lexsort((txy[:, 0], row, col))
    t, col, row = txy[order, 0], col[order], row[order]
    # Each cell's rows are now one stretch, and each occupancy run in it another.
    new_cell = np.append(True, (np.diff(col) != 0) | (np.diff(row) != 0))
    new_run = new_cell | np.append(False, np.diff(t) > _STATIC_RUN_GAP_S)
    run_start = t[new_run][np.cumsum(new_run) - 1]
    cell_of = np.cumsum(new_cell) - 1
    parked = np.zeros(cell_of[-1] + 1, dtype=bool)
    parked[cell_of[~new_run & (t - run_start > max_span_s)]] = True
    static = np.empty(len(txy), dtype=bool)
    static[order] = parked[cell_of]
    return static


def extract_arcs(
    dets: list[Detection],
    *,
    # Floor lowered 0.5 -> 0.1: normalized gravity scales with framing (a tight
    # crop shrinks ay below the old 0.25 ay-floor and zeroed out extraction on
    # ground-truth footage). KNOWN GAP accepted with this change: a cohort of
    # SELF-consistent slow-drift junk (ay in [0.05, 0.25)) now survives — the
    # cohort-relative _gravity_prune only rejects outliers within a cohort, it
    # cannot invalidate a junk-consistent cohort, and the old absolute floor
    # was the only arc-level defense. Pinned by
    # test_slow_drift_junk_cohort_known_gap.
    # The upper limit admits a close camera, one that shows 0.61 m at the
    # juggler. Four grown flights lower it (see fit_gravity_range).
    g_range: tuple[float, float] = (0.1, 16.0),
    # 0.12 -> 0.18: 0.12s tolerated zero consecutive missed-detection frames
    # at 24fps stride-2 (and only ~2 at 30fps stride-1) -- fine for in-domain
    # footage, but turn-4's outdoor/domain-shifted holdout showed 3-4
    # consecutive-frame detection gaps (0.125s-0.166s) clustering around
    # single flights, exceeding the old budget and costing 60% of that
    # video's real misses (see docs/superpowers/sdd/turn4-diagnosis.md).
    # 0.18s tolerates 3 missed frames at 24fps.
    link_max_dt: float = 0.18,
    link_max_dist: float = 0.08,
    resid_tol: float = 0.02,
    min_points: int = 6,
    min_duration: float = 0.15,
    # boundary recovery is bounded by _EM_TIME_MARGIN per iteration; 5
    # empirically closes crossing-swap deficits
    em_iters: int = 5,
    static_cell: float = 0.03,
    static_max_span_s: float = 1.5,
    recovery_mode: MergeRecoveryMode = "whole-recording",
    smooth_velocity: bool = False,
    frame_assignment: bool = False,
    before_stitch: list[Arc] | None = None,
    before_gravity: list[Arc] | None = None,
    used: list[Detection] | None = None,
    joined_pairs: list[tuple[Arc, Arc]] | None = None,
) -> list[Arc]:
    """Fit flights, optionally recovering constituents of gravity-rejected merges.

    Whole recordings recover the earlier damaged witnessed flight. Streaming
    windows recover both distinct-apex constituents only after a stationary
    merge actually lost and restored one ancestor within this extraction.
    Off excludes all recovery, including calibration and enrollment prefixes.
    Frame assignment gives each timestamp's detections and predictions a
    one-to-one match, avoiding dependence on which box is considered first.
    When requested, save the fits before joining adjacent fragments for
    the optional offline check for two throws incorrectly joined as one.
    The first gravity check can discard every crossing throw. Keep its
    inputs on request so offline recovery can check for a missed cascade.
    ``used`` receives the detections that a flight can be built from, without
    the ones that stand still. With ``joined_pairs``, two balls that move side by
    side are still joined into one flight, and the list receives each such pair.
    """
    if recovery_mode not in {"whole-recording", "streaming", "off"}:
        raise ValueError(f"unknown fragment recovery mode: {recovery_mode}")
    # Fits weight points by confidence, and a fit with no weight has no solution.
    dets = [d for d in dets if d.confidence > 0]
    values = values_of(dets, "t", "x", "y", "confidence", "w", "h")
    moving = ~_is_static(values[:, :3], static_cell, static_max_span_s)
    dets, values = list(compress(dets, moving.tolist())), values[moving]
    if used is not None:
        used.extend(dets)
    if len(dets) < min_points:
        return []
    shape = _shape_of(values[:, 4:])
    arr = values[:, :4].copy()
    ball = ball_box(dets)
    # Sort by t; break ties deterministically on content
    # (x, y, confidence) so results never depend on input ordering/identity.
    # This only guarantees order-independence for rows that differ in
    # (x, y, confidence); fully-identical rows are interchangeable anyway,
    # so their relative order can't affect the result.
    order = np.lexsort((arr[:, 3], arr[:, 2], arr[:, 1], arr[:, 0]))
    arr = arr[order]

    fragments = _link_fragments(
        arr, link_max_dt, link_max_dist,
        smooth_velocity=smooth_velocity, frame_assignment=frame_assignment,
    )
    cuts = [_cut_fragment(arr, frag, resid_tol) for frag in fragments]
    # One fragment's flights are too few and too noisy to say what gravity
    # is, so the fall test reads the median over every grown flight.
    gravities = [g for cut in cuts for g in cut.gravities]
    gravity = float(np.median(gravities)) if gravities else 0.0
    g_range = fit_gravity_range(g_range, gravities, [s for cut in cuts for s in cut.seconds])
    if len(gravities) >= 4:  # the quorum `_gravity_prune` needs for its median
        cuts = [
            _cut_fragment(arr, frag, resid_tol, gravity)
            if any(abs(g - gravity) > _GRAVITY_BAND * gravity for g in cut.gravities) else cut
            for frag, cut in zip(fragments, cuts)
        ]

    # (points, fragment, grown flight) per seed, and (point, fragment) per
    # point that may be a ball in a hand
    seeds: list[tuple[list[int], int, bool]] = []
    held: list[tuple[int, int]] = []
    for k, cut in enumerate(cuts):
        seeds.extend((flight, k, True) for flight in cut.flights)
        for stretch in [cut.after, *cut.in_hand]:
            if _keeps_falling(arr[stretch], gravity, resid_tol):
                seeds.append((stretch, k, False))
            else:
                held.extend((i, k) for i in stretch)
        seeds.extend((piece, k, False) for piece in cut.pieces)

    arcs: list[Arc] = []
    flights: list[tuple[Arc, int]] = []
    for idxs, k, grown in seeds:
        if len(idxs) < 4:
            continue
        try:
            arc = fit_arc(arr[idxs])
        except ValueError:
            continue  # degenerate seed (e.g. all-same-timestamp cluster)
        arcs.append(arc)
        if grown:
            flights.append((arc, k))

    # Streaming rescue is causal within this extraction: only descendants of
    # an actually restored stationary-corrupted fit may trigger two-apex repair.
    stationary_lineage: list[Arc] | None = [] if recovery_mode == "streaming" else None
    prior_gravity_band: tuple[float, float] | None = None
    # `cuts` index into the full cloud, which EM no longer sees once the
    # points in a hand are taken out.
    linked_points = arr
    if held:
        arr = np.delete(arr, _in_hand(arr, held, flights, resid_tol), axis=0)
    margin = _exact_margin(arr) if len(arr) else math.inf
    for iteration in range(em_iters):
        arcs = _em_assign_refit(arr, arcs, resid_tol, lineage=stationary_lineage)
        merged_flights: list[tuple[Arc, Arc]] | None = [] if recovery_mode != "off" else None
        stationary_candidates: list[Arc] | None = [] if stationary_lineage is not None else None
        arcs = _merge_pass(
            arr, arcs, resid_tol, merged_flights=merged_flights,
            lineage=stationary_lineage, stationary_candidates=stationary_candidates,
            recovery_mode=recovery_mode, margin=margin, ball=ball, joined_pairs=joined_pairs,
        )
        arcs = _prune(arcs, g_range, resid_tol, min_points, min_duration, shape)
        if merged_flights:
            merged_flights = [
                (union, flight) for union, flight in merged_flights
                if _prune([flight], g_range, resid_tol, min_points, min_duration, shape)
            ]
        restored: list[Arc] = []
        observed_band: list[tuple[float, float]] = []
        # Only two-apex candidates with stationary-recovery ancestry may use
        # an earlier quorum. Ordinary stationary candidates still need their
        # own current quorum, and unrelated small-cohort arcs are untouched.
        linked_flights = [(union, flight) for union, flight in merged_flights or []
                          if not any(flight is a for a in stationary_candidates or [])]
        if before_gravity is not None and iteration == 0:
            before_gravity.extend(arcs)
        arcs = _gravity_prune(
            arcs, merged_flights=merged_flights, restored_flights=restored,
            observed_band=observed_band,
            prior_band=prior_gravity_band if stationary_lineage is not None else None,
            linked_flights=linked_flights if stationary_lineage is not None else None,
            whole_recording=recovery_mode == "whole-recording",
        )
        if (observed_band and stationary_lineage is not None
                and (prior_gravity_band is not None or any(
                any(candidate is kept for kept in restored)
                for candidate in stationary_candidates or []
                ))):
            prior_gravity_band = observed_band[0]
        if stationary_lineage is not None:
            stationary_lineage[:] = [
                arc for arc in stationary_lineage if any(arc is kept for kept in arcs)
            ]
            stationary_lineage.extend(
                arc for arc in stationary_candidates or []
                if any(arc is kept for kept in restored)
            )

    if recovery_mode != "off":
        arcs = _restore_enclosed_flights(
            linked_points, arcs, cuts, g_range=g_range, resid_tol=resid_tol,
            min_points=min_points, min_duration=min_duration, shape=shape,
        )

    arcs = _follow_falls(linked_points, arcs, resid_tol)

    # Real, distinct ids are required before the split-stitch pass: every
    # arc up to this point still carries fit_arc's default id=-1, which
    # collides with assign_detections's own "no arc fits" sentinel.
    arcs.sort(key=lambda a: a.t_start)
    arcs = [a.model_copy(update={"id": i}) for i, a in enumerate(arcs)]

    if before_stitch is not None:
        before_stitch.extend(arcs)
    arcs = _stitch_splits(dets, arcs, resid_tol)

    arcs.sort(key=lambda a: a.t_start)
    return [a.model_copy(update={"id": i}) for i, a in enumerate(arcs)]


def fit_gravity_range(
    g_range: tuple[float, float], ays: list[float], seconds: list[float],
) -> tuple[float, float]:
    """Lower the upper gravity limit to fit the flights given by ``ays`` and ``seconds``.

    The default limit is high enough for a close camera. In a wider view it also
    admits a curve that joins two balls, and a ball that is shaken fast. Four
    flights are enough evidence to lower it, as in `_gravity_prune`. Shakes can
    outnumber the throws, so only the long flights are measured: those of the
    first length in `_THROW_S` if there are four, else those of the second if
    there are four. Else the limit is `_USUAL_G_MAX`. It never rises.
    """
    if len(ays) < 4:
        return g_range
    upper = _USUAL_G_MAX
    for shortest in _THROW_S:
        thrown = [ay for ay, s in zip(ays, seconds) if s >= shortest]
        if len(thrown) >= 4:
            upper = max(upper, (1 + _GRAVITY_BAND) * 2 * float(np.median(thrown)))
            break
    return g_range[0], min(g_range[1], upper)


def picture_shape(dets: list[Detection]) -> float:
    """Width over height of the picture, read from the boxes.

    A ball is round, so a box that is as wide as it is high in pixels gives the
    shape in picture widths and heights. Every caller has the boxes, and a saved
    detection file does not say what the picture measured.
    """
    return _shape_of(values_of(dets, "w", "h"))


def _shape_of(boxes: np.ndarray) -> float:
    w, h = boxes.T
    boxed = (w > 0) & (h > 0)
    return float(np.median(h[boxed] / w[boxed])) if boxed.any() else _USUAL_SHAPE


def ball_box(dets: list[Detection]) -> tuple[float, float] | None:
    """Median width and height of the boxes, or None if no detection has one."""
    boxes = [(d.w, d.h) for d in dets if d.w > 0 and d.h > 0]
    if not boxes:
        return None
    w, h = np.median(boxes, axis=0)
    return float(w), float(h)


def side_by_side(a: Arc, b: Arc, ball: tuple[float, float] | None, samples: int = 5, *,
                 together: bool = False) -> bool:
    """Whether two flights at the same time are two balls, not one ball seen twice.

    A detector can put two boxes on one ball, and each box can get its own
    flight. Those flights stay within about one ball width of each other. Two
    balls that are thrown together keep a gap. The distance is the mean over
    the time that both are seen, in ball widths across and ball heights down.

    Both flights must show their top. A shorter piece can belong to any flight
    near it. They must also share most of the shorter flight.

    ``together`` asks for two balls thrown at the same time. The longer flight
    must then come down to where the shorter one ends at about the same time.
    A hand that swings up under a ball also looks like a flight, but it is back
    while the ball is still in the air. A missed ball only falls on further.

    Without boxes (``ball`` is None) the answer is no.
    """
    if ball is None or not all(f.ay > 0 and f.t_start < f.apex_t() < f.t_end for f in (a, b)):
        return False
    # Seen for equally long, the ball that ends higher counts as the shorter one.
    shorter, longer = sorted((a, b), key=lambda f: (round(f.duration(), 6), f.y_at(f.t_end)))
    needed = shorter.duration()
    if together:
        _, down = hand_line_crossings(longer, shorter.y_at(shorter.t_end))
        needed = max(needed, down - longer.t_start)
    lo, hi = max(a.t_start, b.t_start), min(a.t_end, b.t_end)
    if hi - lo <= ARC_DEDUP_OVERLAP_FRAC * needed:
        return False
    return _apart(a, b, ball, samples) > _BALLS_APART


def _apart(a: Arc, b: Arc, ball: tuple[float, float], samples: int) -> float:
    """Mean distance of two flights while both are seen, in balls."""
    times = np.linspace(max(a.t_start, b.t_start), min(a.t_end, b.t_end), samples)
    return float(np.mean([math.hypot(*_gap(a, b, t, ball)) for t in times]))


def _gap(a: Arc, b: Arc, t: float, ball: tuple[float, float]) -> tuple[float, float]:
    """From one flight to the other at ``t``, in ball widths across and heights down."""
    w, h = ball
    return (a.x_at(t) - b.x_at(t)) / w, (a.y_at(t) - b.y_at(t)) / h


def equally_sure(a: Arc, b: Arc, dets: list[Detection], ball: tuple[float, float]) -> bool:
    """Whether the detector is about as sure of one flight as of the other.

    A shadow or a reflection moves with its ball and can keep a gap to it, so
    it passes ``side_by_side``. But it looks less like a ball. Two boxes that
    are closer than ``side_by_side`` allows can both lie on both flights, so
    this test does not tell them apart. ``dets`` must be sorted by time.
    """
    low, high = sorted(_confidence(f, dets, ball) for f in (a, b))
    return low > _AS_SURE * high


def _confidence(flight: Arc, dets: list[Detection], ball: tuple[float, float]) -> float:
    """Median confidence of the best box in each frame within half a ball of the flight."""
    best = _best_boxes(flight, dets, ball).values()
    seen = [c for c in best if c is not None]
    return float(np.median(seen)) if seen else 0.0


def _follows_a_ball(flight: Arc, dets: list[Detection], ball: tuple[float, float]) -> bool:
    """Whether most frames have a box within half a ball of the flight.

    A flight that joins two balls runs between them and meets a box only now and then.
    """
    best = _best_boxes(flight, dets, ball).values()
    return 2 * sum(c is not None for c in best) > len(best)


def _best_boxes(
    flight: Arc, dets: list[Detection], ball: tuple[float, float],
) -> dict[float, float | None]:
    """For each frame with boxes, the best confidence within half a ball of the flight."""
    w, h = ball
    best: dict[float, float | None] = {}
    first = bisect_left(dets, flight.t_start, key=lambda d: d.t)
    last = bisect_right(dets, flight.t_end, key=lambda d: d.t)
    for d in dets[first:last]:
        kept = best.setdefault(d.t, None)
        if math.hypot((d.x - flight.x_at(d.t)) / w, (d.y - flight.y_at(d.t)) / h) < 0.5:
            best[d.t] = max(kept or 0.0, d.confidence)
    return best


def crosses_too_fast(arc: Arc, shape: float) -> bool:
    """Whether ``arc`` moves sideways faster than a throw does.

    A ball in a hand that swings to the side can top out like a flight, and so
    can false detections that chain into a curve. x counts in picture widths, so
    the same throw is faster in a narrower picture. The picture is 9.81 over the
    arc's own gravity high in metres, and ``shape`` (`picture_shape`) times that
    wide.
    """
    pictures_per_m = 2 * arc.ay / 9.81 / shape
    return abs(arc.bx) > max(_MAX_WIDTHS_PER_S, _MAX_SIDEWAYS_M_S * pictures_per_m)


def _link_fragments(
    arr: np.ndarray, max_dt: float, max_dist: float, *,
    smooth_velocity: bool = False, frame_assignment: bool = False,
) -> list[list[int]]:
    """Link detections into fragments using constant-velocity predictions."""
    rows = arr[:, :3].tolist()
    # (indices, t, x, y, vx, vy) of each fragment that may still grow
    open_frags: list[tuple[list[int], float, float, float, float, float]] = []
    done: list[list[int]] = []
    # (position in open_frags, x, y) at the current timestamp.
    ahead: list[tuple[int, float, float]] = []
    pairs: dict[int, tuple[int, float, float]] = {}
    now = -math.inf
    first = 0
    for i, (t, x, y) in enumerate(rows):
        if t != now:
            now = t
            done.extend(fr[0] for fr in open_frags if t - fr[1] > max_dt)
            open_frags = [fr for fr in open_frags if not t - fr[1] > max_dt]
            ahead = [(k, last_x + vx * (t - last_t), last_y + vy * (t - last_t))
                     for k, (_, last_t, last_x, last_y, vx, vy) in enumerate(open_frags)]
            if frame_assignment:
                first = i
                pairs = {}
                if ahead:
                    stop = i + 1
                    while stop < len(rows) and rows[stop][0] == t:
                        stop += 1
                    pairs = _pair_frame(arr[i:stop, 1:3], ahead, max_dist)
        if frame_assignment:
            best = pairs.get(i - first)
        else:
            best, best_d = None, max_dist
            for candidate in ahead:
                dx = x - candidate[1]
                if -best_d <= dx <= best_d:
                    d = math.hypot(dx, y - candidate[2])
                    if d < best_d:
                        best, best_d = candidate, d
        if best is None:
            open_frags.append(([i], t, x, y, 0.0, 0.0))
        else:
            # A jittery last step can swap balls at a crossing. The optional
            # second pass estimates velocity over up to four sample intervals.
            # Predict from the latest center and fit the original points.
            if not frame_assignment:
                ahead.remove(best)
            indices, t0, x0, y0, _, _ = open_frags[best[0]]
            if smooth_velocity:
                t0, x0, y0 = rows[indices[max(0, len(indices) - 4)]]
            dt = t - t0
            indices.append(i)
            open_frags[best[0]] = indices, t, x, y, (x - x0) / dt, (y - y0) / dt
    done.extend(fr[0] for fr in open_frags)
    return [f for f in done if len(f) >= 4]


def _pair_frame(
    centers: np.ndarray, predictions: list[tuple[int, float, float]], max_dist: float,
) -> dict[int, tuple[int, float, float]]:
    """Maximize valid links, then minimize squared prediction error."""
    from scipy.optimize import linear_sum_assignment  # lazy: importing the counting core loads no scipy

    offsets = centers[:, None] - np.asarray(predictions)[None, :, 1:]
    distance = np.hypot(offsets[:, :, 0], offsets[:, :, 1])
    valid = distance < max_dist
    # Scale valid distances to [0, 1) so one invalid pair costs more
    # than all feasible links together.
    scaled = np.divide(distance, max_dist, where=valid, out=np.zeros_like(distance))
    squared = scaled ** 2
    penalty = min(squared.shape) + 1
    points, matches = linear_sum_assignment(np.where(valid, squared, penalty))
    return {i: predictions[j] for i, j in zip(points, matches, strict=True) if valid[i, j]}


# A closed-form statistic within this margin (per unit of coordinate scale) of
# its threshold is re-decided by fit_arc.
_EXACT_MARGIN = 1e-7
# Normal equations whose determinant is below this fraction of the product of
# their diagonal (det of the column-normalized Gram matrix, in (0, 1]) are too
# ill-conditioned to trust the closed-form solve. Measured per unit of
# coordinate scale: the closed-form statistics stay within 3e-10 of fit_arc's
# above 1e-6 but reach 4e-7 by 1e-9, and real-session fits sit at 3e-6 and up.
_MIN_REL_DET = 1e-6
# Beyond these bounds the closed-form solve is too inaccurate to decide, so the
# points go to fit_arc. The worst case known is a few certain boxes microseconds
# apart among many doubtful ones. It is off by up to 2% of the margin at a weight
# ratio of 1e4, and by many margins at 1e7.
_MIN_DISTINCT_DT = 1e-6
_MAX_WEIGHT_RATIO = 1e4


def _exact_margin(pts: np.ndarray) -> float:
    """_EXACT_MARGIN for statistics of ``pts`` or any subset of it, or inf to
    leave every decision to fit_arc. Both solves round relative to the
    coordinates, so the margin grows with the largest |x| or |y|."""
    t = np.unique(pts[:, 0])
    w = pts[pts[:, 3] > 0, 3]
    if (len(t) > 1 and np.diff(t).min() < _MIN_DISTINCT_DT) or (
        len(w) and w.max() > _MAX_WEIGHT_RATIO * w.min()
    ):
        return math.inf
    return _EXACT_MARGIN * float(np.abs(pts[:, 1:3]).max(initial=1.0))


def _minors(s0, s1, s2, s3, s4):
    """What the closed-form solve needs of the sums `_Moments.s`, the determinant
    last. Floats or arrays, as in the two functions below."""
    c11 = s2 * s0 - s1 * s1  # also the determinant of the x system
    c12 = s2 * s1 - s3 * s0
    c13 = s3 * s1 - s2 * s2
    return c11, c12, c13, s4 * c11 + s3 * c12 + s2 * c13


def _least_determinant(s0, s1, s2, s3, s4):
    return _MIN_REL_DET * s4 * s2 * s0


def _coefficients(s, sy, sx, minors):
    """ay, by, cy, bx, cx of the fit with the power sums of `_Moments`."""
    s0, s1, s2, s3, s4 = s
    c11, c12, c13, det = minors
    c22 = s4 * s0 - s2 * s2
    c23 = s3 * s2 - s4 * s1
    c33 = s4 * s2 - s3 * s3
    r0, r1, r2 = sy
    ay = (c11 * r2 + c12 * r1 + c13 * r0) / det
    by = (c12 * r2 + c22 * r1 + c23 * r0) / det
    cy = (c13 * r2 + c23 * r1 + c33 * r0) / det
    bx = (s0 * sx[1] - s1 * sx[0]) / c11
    cx = (s2 * sx[0] - s1 * sx[1]) / c11
    return ay, by, cy, bx, cx


def _solve_each(
    total: Callable[[np.ndarray], np.ndarray],
    dt: np.ndarray, x: np.ndarray, y: np.ndarray, w: np.ndarray,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Closed-form fits to many sets of points at once. ``total`` adds up a value
    per point over each set. Returns each set's sum of w^2 and its coefficients,
    NaN where `_Moments.solve` would give None."""
    powers = [w * w]
    for _ in range(4):
        powers.append(powers[-1] * dt)
    s = [total(p) for p in powers]
    *minors, det = _minors(*s)
    det = np.where(np.isfinite(det) & (det > _least_determinant(*s)), det, np.nan)
    c11 = np.where(np.isnan(det), np.nan, minors[0])
    sy, sx = [total(p * y) for p in powers[:3]], [total(p * x) for p in powers[:2]]
    return s[0], _coefficients(s, sy, sx, (c11, *minors[1:], det))


class _Moments:
    """Weighted power sums ``s[k] = sum(w^2 dt^k)`` (k = 0..4),
    ``sy[k] = sum(w^2 dt^k y)`` (k = 0..2) and ``sx[k] = sum(w^2 dt^k x)``
    (k = 0..1), with ``dt = t - t0``. The weight w is the detection
    confidence, fit_arc's polyfit weight, so polyfit minimizes
    sum((w*resid)^2) and every sum carries w^2.
    """

    __slots__ = ("t0", "s", "sy", "sx")

    def __init__(self, t0: float) -> None:
        self.t0 = t0
        self.s = [0.0] * 5
        self.sy = [0.0] * 3
        self.sx = [0.0] * 2

    @classmethod
    def of(cls, pts: np.ndarray) -> _Moments:
        m = cls(float(pts[:, 0].min()))
        pw = np.vander(pts[:, 0] - m.t0, 5, increasing=True) * (pts[:, 3] ** 2)[:, None]
        m.s = pw.sum(axis=0).tolist()
        m.sy = (pts[:, 2] @ pw[:, :3]).tolist()
        m.sx = (pts[:, 1] @ pw[:, :2]).tolist()
        return m

    def add(self, t: float, x: float, y: float, w: float) -> None:
        dt = t - self.t0
        s, sy, sx = self.s, self.sy, self.sx
        p = w * w
        s[0] += p
        sy[0] += p * y
        sx[0] += p * x
        p *= dt
        s[1] += p
        sy[1] += p * y
        sx[1] += p * x
        p *= dt
        s[2] += p
        sy[2] += p * y
        p *= dt
        s[3] += p
        s[4] += p * dt

    def solve(self) -> tuple[float, float, float, float, float] | None:
        """Weighted parabola and horizontal-line coefficients at ``t0``."""
        minors = _minors(*self.s)
        if not (math.isfinite(minors[-1]) and minors[-1] > _least_determinant(*self.s)):
            return None
        return _coefficients(self.s, self.sy, self.sx, minors)


# Prefixes of a fragment tested in one array operation.
_PREFIXES = 64


class _EnclosedFlight(NamedTuple):
    """An apex seed wholly inside a residual-based segment, indexed into ``arr``."""

    piece: list[int]
    flight: list[int]
    ay: float


class _Cut(NamedTuple):
    """One fragment as `_seed_pieces` divides it. Every list holds indices
    into the points array."""

    flights: list[list[int]]  # flights grown from their apexes, as seeds
    pieces: list[list[int]]  # `_split_ballistic` pieces, as seeds
    in_hand: list[list[int]]  # separate stretches between flights with no detected apex
    after: list[int]  # points after the last flight, down to `_sink_end`
    gravities: list[float]  # ay of every flight grown here, seeds or not
    seconds: list[float]  # how long each of those flights lasts
    enclosed: tuple[_EnclosedFlight, ...] = ()

    def at(self, idxs: list[int]) -> _Cut:
        """This cut of a fragment's own rows, with every position replaced by the
        point it stands for in ``idxs``."""
        def points(lists: list[list[int]]) -> list[list[int]]:
            return [[idxs[i] for i in positions] for positions in lists]

        return self._replace(
            flights=points(self.flights), pieces=points(self.pieces),
            in_hand=points(self.in_hand), after=[idxs[i] for i in self.after],
            enclosed=tuple(_EnclosedFlight(*points([e.piece, e.flight]), e.ay)
                           for e in self.enclosed),
        )


def _cut_fragment(
    arr: np.ndarray, idxs: list[int], resid_tol: float, gravity: float | None = None,
) -> _Cut:
    """`_seed_pieces`, remembered between live windows. A fragment keeps its rows
    from one window to the next, but not their positions in ``arr``."""
    memory = step_memory.get()
    if memory is None:
        return _seed_pieces(arr, idxs, resid_tol, gravity)
    rows = arr[idxs]
    return memory.recall(
        ("cut", resid_tol, gravity, rows.tobytes()),
        lambda: _seed_pieces(rows, list(range(len(idxs))), resid_tol, gravity),
    ).at(idxs)


def _seed_pieces(
    arr: np.ndarray, idxs: list[int], resid_tol: float, gravity: float | None = None,
) -> _Cut:
    """Cut one fragment into seed pieces, and name the points in it that may
    be a ball in a hand.

    A detector that never loses a ball links it into one fragment for many
    throws: flight, hand carry, flight. `_split_ballistic` scans left to
    right, so after the first hand each of its pieces starts inside a carry
    and runs on into half of the next flight. Those pieces fit a gravity far
    below the real one and are pruned, and nothing rebuilds the flight. Every
    flight has an apex, and the apex is the point farthest from both hands,
    so `_grow_flight` builds each flight outward from its apex and stops at
    the hands.

    The flights replace the left-to-right pieces only in a fragment where one
    of those pieces ends inside a flight. Every other fragment keeps the pieces
    `_split_ballistic` gives.

    The points between two flights of one fragment are the ball in a hand,
    and so are the points after the last flight while the ball sinks with
    the hand (`_sink_end`). No arc may be fitted to them: an arc that takes
    them in bends toward the hand, fits a gravity that is too low, and
    crosses the hand line late. Between two flights the track can still top
    out where a flight did not grow, because detector noise hid the
    curvature at its top. That stretch holds a flight, so `_split_ballistic`
    seeds it. Two more kinds are no carry, and `extract_arcs`
    tells them apart because it needs every fragment's flights to do so: a
    ball that keeps falling between or after grown flights (`_keeps_falling`),
    and a point the linker took from another ball (`_in_hand`).

    Two balls that meet near their tops can grow into one run, when the
    linker leaves one ball for the other there. Given the flights' ``gravity``,
    a run that misses it and turns back in x (`_turns_in_x`) is no flight, and
    `_split_ballistic` seeds that stretch.
    """
    rows = arr[idxs].tolist()
    margin = _exact_margin(arr[idxs])
    ys = [row[2] for row in rows]
    swing = 2 * resid_tol
    flights: list[tuple[int, int]] = []
    gravities: list[float] = []
    seconds: list[float] = []
    failed: list[int] = []  # tops that did not grow into a flight
    free = 0  # first position no flight has claimed yet
    for apex in _apexes(ys, swing):
        if apex < free:
            continue
        grown = _grow_flight(rows, apex, free, swing, resid_tol, margin)
        if (grown is not None and gravity is not None
                and abs(grown[2] - gravity) > _GRAVITY_BAND * gravity
                and _turns_in_x(rows[grown[0] : grown[1] + 1], resid_tol)):
            grown = None
        if grown is not None:
            lo, hi, ay = grown
            flights.append((lo, hi))
            gravities.append(ay)
            seconds.append(rows[hi][0] - rows[lo][0])
            free = hi + 1
        else:
            failed.append(apex)

    # Take the left-to-right pieces one at a time, and stop at the first that
    # ends inside a flight: a long fragment fails at its first hand, and the
    # rest of its pieces would be thrown away.
    scanned: list[list[int]] = []
    enclosed: list[_EnclosedFlight] = []
    held = 0  # flights[:held] sit whole inside one scanned piece
    start = 0
    for piece in _ballistic_pieces(arr, idxs, resid_tol, margin):
        end = start + len(piece) - 1
        while held < len(flights) and start <= flights[held][0] and flights[held][1] <= end:
            lo, hi = flights[held]
            if start < lo or hi < end:
                enclosed.append(_EnclosedFlight(piece, idxs[lo : hi + 1], gravities[held]))
            held += 1
        if held < len(flights) and flights[held][0] <= end:
            break
        scanned.append(piece)
        start = end + 1
    else:
        return _Cut(
            [], [piece for piece in scanned if len(piece) >= 4], [], [],
            gravities, seconds, tuple(enclosed),
        )

    head, last = flights[0][0], flights[-1][1]
    tail = _sink_end(ys, last, swing) + 1
    pieces: list[list[int]] = []
    if head >= 4:
        pieces.extend(_split_ballistic(arr, idxs[:head], resid_tol))
    if len(idxs) - tail >= 4:
        pieces.extend(_split_ballistic(arr, idxs[tail:], resid_tol))
    in_hand: list[list[int]] = []
    for (_, hi), (lo, _) in zip(flights, flights[1:]):
        if any(hi < apex < lo for apex in failed):
            pieces.extend(_split_ballistic(arr, idxs[hi + 1 : lo], resid_tol))
        else:
            in_hand.append(idxs[hi + 1 : lo])
    return _Cut(
        flights=[idxs[lo : hi + 1] for lo, hi in flights],
        pieces=pieces,
        in_hand=in_hand,
        after=idxs[last + 1 : tail],
        gravities=gravities,
        seconds=seconds,
    )


def _restore_enclosed_flights(
    arr: np.ndarray, arcs: list[Arc], cuts: list[_Cut], *,
    g_range: tuple[float, float], resid_tol: float,
    min_points: int, min_duration: float, shape: float,
) -> list[Arc]:
    """Recover unused apex seeds whose enclosing fit lost the cohort's gravity.

    A carry plus a whole flight can pass the splitter's residual gate while
    flattening the enclosing parabola. Wait until the original fits have converged.
    Only after extraction establishes a gravity cohort can an enclosed flight
    be restored, with the ordinary quality gates and no points claimed by any
    surviving flight. Claim each accepted recovery immediately so two backups
    cannot recover the same physical evidence.
    """
    if len(arcs) < 4 or not any(cut.enclosed for cut in cuts):
        return arcs
    gravity = float(np.median([a.ay for a in arcs]))
    candidates = [
        enclosed for cut in cuts for enclosed in cut.enclosed
        if abs(enclosed.ay - gravity) <= _GRAVITY_BAND * gravity
    ]
    if not candidates:
        return arcs

    # Recovery is for missed catches. A late seed that remains floor-bound
    # needs independent descent evidence, not just an internally clean fit.
    hand_line = estimate_hand_line(arcs)
    claimed = np.zeros(len(arr), dtype=bool)
    t = arr[:, 0]

    def claim(arc: Arc) -> None:
        lo = np.searchsorted(t, arc.t_start - _EM_TIME_MARGIN, side="left")
        hi = np.searchsorted(t, arc.t_end + _EM_TIME_MARGIN, side="right")
        window = arr[lo:hi]
        residual = np.maximum(y_residuals(arc, window), x_residuals(arc, window))
        claimed[lo:hi] |= residual <= 2 * resid_tol

    for arc in arcs:
        claim(arc)
    restored = list(arcs)
    for enclosed in candidates:
        if np.any(claimed[enclosed.flight]):
            continue
        try:
            enclosing = fit_arc(arr[enclosed.piece])
            trial = fit_arc(arr[enclosed.flight])
        except ValueError:
            continue
        if enclosing.ay >= (1 - _GRAVITY_BAND) * gravity:
            continue
        if abs(trial.ay - gravity) > _GRAVITY_BAND * gravity:
            continue
        if not _prune([trial], g_range, resid_tol, min_points, min_duration, shape):
            continue
        if not derive_events([trial], hand_line)[1]:
            continue
        if not _preserves_catch_witnesses(restored, trial):
            continue
        restored.append(trial)
        claim(trial)
    return restored


def _preserves_catch_witnesses(arcs: list[Arc], candidate: Arc) -> bool:
    """A recovered fragment must not erase independently witnessed catches.

    Its endpoints may still be airborne rather than at the hands. Reject the
    recovery if adding those endpoints to the height estimate would turn any
    existing catch into an unwitnessed or floor-bound flight elsewhere.
    """
    before = estimate_hand_line(arcs)
    after = estimate_hand_line([*arcs, candidate])
    if before == after:
        return True
    if not derive_events([candidate], after)[1]:
        return False
    for arc in arcs:
        if derive_events([arc], before)[1] and not derive_events([arc], after)[1]:
            return False
    return True


def _follow_falls(arr: np.ndarray, arcs: list[Arc], resid_tol: float) -> list[Arc]:
    """Extend each flight whose ball was seen to fall past the hands.

    A missed ball stays on its parabola down to the floor, but its arc can
    stop near the hands and look caught. When the linker swaps two balls just
    before the hands, the rest of the fall is set aside as a ball in a hand
    (`_in_hand`). In slow motion a flight can still be growing when the fitting
    passes end. So this reads every point in ``arr``, set aside or not, and
    follows the parabola until no point lies on it for `_EM_TIME_MARGIN`.

    A ball in a hand leaves the parabola, but a deep catch can stay on it for
    a while. So a fall counts only once it is twice `FLOOR_MARGIN` below the
    median lower end of the flights. At one `FLOOR_MARGIN`, live replay
    reported a caught ball as dropped on two of the labelled clips.
    """
    if not arcs:
        return arcs
    fallen = float(np.median([max(a.peer_hand_heights()) for a in arcs])) + 2 * FLOOR_MARGIN
    t = arr[:, 0]

    def on_path(arc: Arc, lo: int, hi: int) -> np.ndarray:
        window = arr[lo:hi]
        residual = np.maximum(y_residuals(arc, window), x_residuals(arc, window))
        return window[residual <= 2 * resid_tol]

    out: list[Arc] = []
    for arc in arcs:
        out.append(arc)
        leaves_frame = hand_line_crossings(arc, 1.0)
        if leaves_frame is None or arc.vy_at(arc.t_end) <= 0 or arc.y_at(arc.t_end) > fallen:
            continue
        lo = np.searchsorted(t, arc.t_start, side="left")
        mid = np.searchsorted(t, arc.t_end, side="right")
        hi = np.searchsorted(t, leaves_frame[1] + _EM_TIME_MARGIN, side="right")
        fall = on_path(arc, mid, hi)
        gaps = np.flatnonzero(np.diff(fall[:, 0], prepend=arc.t_end) > _EM_TIME_MARGIN)
        fall = fall[: gaps[0]] if len(gaps) else fall
        if len(fall) == 0 or fall[-1, 2] <= fallen:
            continue
        try:
            longer = fit_arc(np.concatenate((on_path(arc, lo, mid), fall)))
        except ValueError:
            continue
        if longer.rmse <= resid_tol and abs(longer.ay - arc.ay) <= _GRAVITY_BAND * arc.ay:
            out[-1] = longer
    return out


def _keeps_falling(pts: np.ndarray, gravity: float, resid_tol: float) -> bool:
    """Whether ``pts``, a contiguous stretch set aside as a carry, are the ball
    still in flight rather than sinking with a hand.

    A hand that touches a ball without holding it leaves it falling to the
    floor, and when the linker jumps to another ball the points are that
    ball's flight. Either way they lie on one parabola, as `_split_ballistic`
    holds a piece to, and fall with the flights' ``gravity`` within
    `_GRAVITY_BAND`. A hand slows the ball it holds, so a sink fits a far
    lower gravity, mostly below zero. The stretch must also last long enough
    for that gravity to bend a straight line by ``resid_tol``, or noise
    decides its fitted gravity: a 0.3 s sink in slow motion, where gravity
    is 0.19, bends by 0.004."""
    if len(pts) < 4 or gravity * ((pts[-1, 0] - pts[0, 0]) / 2) ** 2 < resid_tol:
        return False
    arc = fit_arc(pts)
    return bool(
        abs(arc.ay - gravity) <= _GRAVITY_BAND * gravity
        and arc.rmse <= resid_tol
        and x_residuals(arc, pts).max() <= 2 * resid_tol
    )


def _in_hand(
    arr: np.ndarray, held: list[tuple[int, int]], flights: list[tuple[Arc, int]],
    resid_tol: float,
) -> list[int]:
    """The points of ``held`` that stay out of EM as a ball in a hand.

    ``held`` pairs each point that may be in a hand with its fragment, and
    ``flights`` pairs each grown flight's arc with its own. The linker
    sometimes hands a ball's detection to another ball's fragment, where it
    sits after a flight like a point in a hand. A flight grown in another
    fragment that explains the point by EM's own test (within
    ``2 * resid_tol``, up to `_EM_TIME_MARGIN` past its ends) shows whose
    point it is, and EM may give it to that flight's arc. Only a grown
    flight counts: a `_split_ballistic` piece can be a duplicate box's track
    of the same ball through the same carry."""
    held = sorted(held)
    idx = np.array([i for i, _ in held])
    frag = np.array([k for _, k in held])
    pts = arr[idx]
    other = np.zeros(len(idx), dtype=bool)
    for arc, k in flights:
        lo = np.searchsorted(pts[:, 0], arc.t_start - _EM_TIME_MARGIN, side="left")
        hi = np.searchsorted(pts[:, 0], arc.t_end + _EM_TIME_MARGIN, side="right")
        if lo < hi:
            win = pts[lo:hi]
            fits = np.maximum(y_residuals(arc, win), x_residuals(arc, win)) < 2 * resid_tol
            other[lo:hi] |= fits & (frag[lo:hi] != k)
    return idx[~other].tolist()


def _sink_end(ys: list[float], landing: int, swing: float) -> int:
    """The position where a ball caught at ``landing`` stops sinking with the
    hand: the lowest point (largest y) after it, before the track climbs
    ``swing`` above that point again. ``landing`` itself when nothing follows.

    A piece fitted to the sinking stretch alone looks like the falling end of
    a flight whose apex is out of view, and counts the catch a second time."""
    low = landing
    for i in range(landing + 1, len(ys)):
        if i == landing + 1 or ys[i] > ys[low]:
            low = i
        elif ys[low] - ys[i] >= swing:
            break
    return low


def _apexes(ys: list[float], swing: float) -> list[int]:
    """Positions where a track tops out: it climbed at least ``swing`` to get
    there and fell at least ``swing`` afterwards. y grows downward, so an apex
    is a minimum of y. Wobble smaller than ``swing`` leaves none."""
    apexes: list[int] = []
    top = low = 0  # highest and lowest point since the last turn
    climbing: bool | None = None
    for i in range(1, len(ys)):
        y = ys[i]
        if y < ys[top]:
            top = i
        if y > ys[low]:
            low = i
        if climbing is not False and y - ys[top] >= swing:
            if climbing:
                apexes.append(top)
            climbing, low = False, i
        elif climbing is not True and ys[low] - y >= swing:
            climbing, top = True, i
    return apexes


def _grow_flight(
    rows: list[list[float]], apex: int, free: int, swing: float, resid_tol: float, margin: float,
) -> tuple[int, int, float] | None:
    """The run of ``rows`` around ``apex`` that one flight explains, as
    inclusive positions, with the ay of its fit, or None when the top of the
    track is not a flight.

    The fit starts from the points within ``swing`` of the apex height, which
    is deep enough to show the curvature above the noise. It then takes the
    next point on either side while that point lies on the current fit, and
    refits. The hands end the run: a ball that touches a hand leaves its
    parabola within a few frames. Positions before ``free`` are taken.

    The run must be a flight seen over its top: the fit climbs ``swing`` to
    its apex and falls ``swing`` after it, inside the run. A wobble in noise
    passes the apex test on raw heights and fails this one. Every x in the
    run must also lie within ``2 * resid_tol`` of the final x line, as
    `_split_ballistic` requires of a piece. Growth tests each point against
    the fit as it stood when that point joined, so two balls that cross on
    one y parabola can grow into one run. This check returns them to the
    split.

    The running sums decide whether a point joins. fit_arc decides instead
    where they cannot be solved, come within ``margin`` (`_exact_margin`) of
    a limit, or predict a point across a gap longer than the run, where their
    rounding error grows past the margin. It always fits the final run, so
    at confidences of 0.01 and up the result is that of a fit_arc call per
    point.
    """
    ceiling = rows[apex][2] + swing
    lo = hi = apex
    while lo > free and rows[lo - 1][2] <= ceiling:
        lo -= 1
    last = len(rows) - 1
    while hi < last and rows[hi + 1][2] <= ceiling:
        hi += 1
    if hi - lo < 3:
        return None
    mom = _Moments(rows[lo][0])
    for row in rows[lo : hi + 1]:
        mom.add(*row)
    fit = mom.solve()
    grew = True
    while grew:
        grew = False
        for nxt in (hi + 1, lo - 1):
            if not free <= nxt <= last:
                continue
            t, x, y, _ = rows[nxt]
            start, end = rows[lo][0], rows[hi][0]
            exact = fit is None or max(t - end, start - t) > end - start
            if not exact:
                ay, by, cy, bx, cx = fit
                dt = t - mom.t0
                y_off, x_off = abs((ay * dt + by) * dt + cy - y), abs(bx * dt + cx - x)
                exact = min(abs(y_off - resid_tol), abs(x_off - 2 * resid_tol)) <= margin
            if exact:
                arc, point = fit_arc(np.array(rows[lo : hi + 1])), np.array([rows[nxt]])
                y_off, x_off = y_residuals(arc, point)[0], x_residuals(arc, point)[0]
            if y_off > resid_tol or x_off > 2 * resid_tol:
                continue
            mom.add(*rows[nxt])
            lo, hi = min(lo, nxt), max(hi, nxt)
            fit, grew = mom.solve(), True
    run = np.array(rows[lo : hi + 1])
    arc = fit_arc(run)
    if arc.ay <= 0:
        return None
    reach = min(arc.apex_t() - arc.t_start, arc.t_end - arc.apex_t())
    if reach <= 0 or arc.ay * reach**2 < swing or x_residuals(arc, run).max() > 2 * resid_tol:
        return None
    return lo, hi, arc.ay


def _turns_in_x(rows: list[list[float]], resid_tol: float) -> bool:
    """Whether the two halves of a run each travel more than ``resid_tol`` in x,
    in opposite directions."""
    pts = np.array(rows)
    half = (pts[-1, 0] - pts[0, 0]) / 2
    late = pts[:, 0] > pts[0, 0] + half
    if late.sum() < 3 or (~late).sum() < 3:
        return False
    first, second = (float(np.polyfit(h[:, 0], h[:, 1], 1)[0]) * half for h in (pts[~late], pts[late]))
    return first * second < 0 and min(abs(first), abs(second)) > resid_tol


def _split_ballistic(arr: np.ndarray, idxs: list[int], resid_tol: float) -> list[list[int]]:
    """Split a fragment wherever one parabola -- or one x(t) line -- stops explaining it.

    y-rmse alone misses a crossing: two balls sharing the same gravity can
    briefly trace a near-identical y-parabola while their x(t) lines diverge
    (one ball's x rising as the other's falls through the same y-corridor),
    so `_link_fragments` links points from both into one fragment and the
    y-only check here used to let it ride as one seed all the way through
    (mirrors the x-gate `_merge_pass` already applies when unioning two
    already-separate arcs -- this closes the same hole one stage earlier,
    before a fragment is even split into candidate seeds).
    Use `max`, not an rmse, on x: a crossing shows up as the tail few points
    of `cur` suddenly landing off the fitted x-line right as the window
    should split, and averaging that into an rmse-style statistic dilutes
    the signal across the (still mostly x-consistent) rest of the window.
    The threshold constant `2*resid_tol` is reused by `_merge_pass`, but this
    check gates on the MAX x-residual (stricter), while `_merge_pass` gates on
    x-RMSE (looser) — deliberate, because rmse dilutes the tail-point signal.

    Most steps skip fit_arc: running sums give the least-squares fit of every
    prefix in closed form, and that fit may decide "keep extending" when both
    statistics clear their thresholds by ``_exact_margin``. Every other step,
    including every split, runs fit_arc as before, so the pieces are exactly
    those of a fit_arc call per step. An imperfect solve can only overstate
    the y-rmse, since no parabola beats the least-squares minimum; the x side
    relies on the well-conditioned 2x2 solve plus the margin.
    """
    return [piece for piece in _ballistic_pieces(arr, idxs, resid_tol) if len(piece) >= 4]


def _ballistic_pieces(
    arr: np.ndarray, idxs: list[int], resid_tol: float, margin: float | None = None,
) -> Iterator[list[int]]:
    """`_split_ballistic`'s pieces in order, each as soon as it is cut. Every
    point of ``idxs`` is in exactly one, so some are shorter than four."""
    rows = arr[idxs]
    margin = _exact_margin(rows) if margin is None else margin
    start = 0
    while len(rows) - start >= 4:
        size = 4  # rows[start : start + size] is the piece to test next
        holds = True
        while holds and start + size <= len(rows):
            tested = (size - 4) % _PREFIXES
            if tested == 0:
                y_rmse, x_max = _prefix_misses(rows[start : start + size + _PREFIXES - 1], size)
                clear = (y_rmse <= resid_tol - margin) & (x_max <= 2 * resid_tol - margin)
            holds = clear[tested] or _is_one_piece(rows[start : start + size], resid_tol)
            if holds:
                size += 1
        if holds:
            break
        yield idxs[start : start + size - 1]
        start += size - 1
    if start < len(rows):
        yield idxs[start:]


def _prefix_misses(rows: np.ndarray, shortest: int) -> tuple[np.ndarray, np.ndarray]:
    """The closed-form fits to the first ``shortest`` rows, to one row more, and so
    on to all of them: the weighted y-rmse and the largest x-residual of each. NaN
    where the sums cannot be solved. ``rows`` ascend in time."""
    t, x, y, w = rows.T
    dt = t - t[0]
    weight, (ay, by, cy, bx, cx) = _solve_each(lambda v: np.cumsum(v)[shortest - 1 :], dt, x, y, w)
    inside = np.tri(len(weight), len(rows), shortest - 1)
    with np.errstate(invalid="ignore"):
        y_res = (np.outer(ay, dt * dt) + np.outer(by, dt) + cy[:, None] - y) * w * inside
        x_res = np.abs(np.outer(bx, dt) + cx[:, None] - x) * inside
        return np.sqrt((y_res * y_res).sum(axis=1) / weight), x_res.max(axis=1)


def _is_one_piece(pts: np.ndarray, resid_tol: float) -> bool:
    """Whether one parabola and one x(t) line explain ``pts``."""
    arc = fit_arc(pts)
    # Known gap: some crossing-ball fusions are invisible to both curvature
    # and the incremental x-line check here; next locus would be _link_fragments.
    return not (arc.rmse > resid_tol or np.max(x_residuals(arc, pts)) > 2 * resid_tol)


# Arcs, or pairs of arcs, handled in one array operation. A live window fits in
# one block. A long recording takes many, so that its memory stays bounded.
_BLOCK = 512


def _ranges(first: np.ndarray, stop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The numbers of each range ``first[k]:stop[k]`` one after the other, and the k of each."""
    size = stop - first
    owner = np.repeat(np.arange(len(size)), size)
    return owner, np.arange(len(owner)) + np.repeat(first - (np.cumsum(size) - size), size)


def _em_assign_refit(
    arr: np.ndarray, arcs: list[Arc], resid_tol: float, *, lineage: list[Arc] | None = None,
) -> list[Arc]:
    """Give each point to its best-fitting arc, then refit every arc from its points.

    Requires ``arr`` sorted by t (extract_arcs sorts it): each arc's claim
    window is then one index range, and only that slice is scored.
    """
    if not arcs:
        if lineage is not None:
            lineage.clear()
        return []
    t, x, y = arr[:, 0], arr[:, 1], arr[:, 2]
    fits = np.array([(a.t_start, a.t_end, a.ay, a.by, a.cy, a.bx, a.cx) for a in arcs]).T
    best_res = np.full(len(arr), np.inf)
    best_arc = np.full(len(arr), len(arcs))  # len(arcs) stands for no arc
    for block in range(0, len(arcs), _BLOCK):
        t_start, t_end, ay, by, cy, bx, cx = fits[:, block : block + _BLOCK]
        arc, point = _ranges(t.searchsorted(t_start - _EM_TIME_MARGIN, side="left"),
                             t.searchsorted(t_end + _EM_TIME_MARGIN, side="right"))
        dt = t[point] - t_start[arc]
        res = np.abs(ay[arc] * dt * dt + by[arc] * dt + cy[arc] - y[point])
        near = res <= 2 * resid_tol
        arc, point, dt, res = arc[near], point[near], dt[near], res[near]
        res = np.maximum(res, np.abs(bx[arc] * dt + cx[arc] - x[point]))
        claims = (res <= 2 * resid_tol) & (res < best_res[point])
        arc, point, res = arc[claims], point[claims], res[claims]
        np.minimum.at(best_res, point, res)
        best = res == best_res[point]
        # The first of equally good arcs takes the point.
        best_arc[point[best]] = len(arcs)
        np.minimum.at(best_arc, point[best], block + arc[best])

    # stable, so each arc's members reach fit_arc in ascending row order, as
    # np.where gave them; fit_arc's own sort is unstable on tied timestamps
    order = np.argsort(best_arc, kind="stable")
    bounds = np.searchsorted(best_arc[order], np.arange(len(arcs) + 1), side="left")
    out: list[Arc] = []
    next_lineage: list[Arc] = []
    for k in range(len(arcs)):
        member = order[bounds[k] : bounds[k + 1]]
        if len(member) >= 3:
            try:
                fitted = fit_arc(arr[member])
                out.append(fitted)
                if lineage is not None and any(arcs[k] is old for old in lineage):
                    next_lineage.append(fitted)
            except ValueError:
                continue  # degenerate reassignment (e.g. all-same-timestamp cluster)
    if lineage is not None:
        lineage[:] = next_lineage
    return out


def _observed_y_span(arc: Arc) -> float:
    ys = [arc.y_at(arc.t_start), arc.y_at(arc.t_end)]
    if arc.t_start <= arc.apex_t() <= arc.t_end:
        ys.append(arc.apex_y())
    return max(ys) - min(ys)


def _vertical_motion_unresolved(arc: Arc) -> bool:
    """A constant height competes with this fragment's fitted vertical motion.

    On the observed time interval, compute the quadratic's RMS displacement
    from its own temporal mean. In midpoint coordinates the linear and
    quadratic terms are orthogonal, so the variance has this stable closed
    form. Compare to the fragment's own residual RMS, not a global tolerance:
    small but coherent flights still have resolved motion.
    """
    duration = arc.duration()
    velocity_mid = arc.vy_at((arc.t_start + arc.t_end) / 2)
    motion_rms = math.hypot(
        arc.ay * duration**2 / math.sqrt(180),
        velocity_mid * duration / math.sqrt(12),
    )
    # An exactly constant fit can retain roundoff-scale polynomial terms.
    roundoff = np.finfo(float).eps * max(1.0, abs(arc.cy))
    return motion_rms <= max(arc.rmse, roundoff)


def _flight_distorted_by_stationary_merge(union: Arc, a: Arc, b: Arc, resid_tol: float) -> Arc | None:
    """Find a witnessed flight distorted by a spatially parked fragment.

    A short or one-sided fit can change when genuine flight evidence arrives.
    Protect only a flight with a measured apex and substantial vertical travel,
    when the other fragment stays within the existing assignment error budget
    on both axes and its vertical motion is unresolved against its own noise.
    This targets stationary contamination without applying a trajectory
    preservation constraint to ordinary ballistic fragment merges.
    """
    for flight, parked in ((a, b), (b, a)):
        if (flight.n_points >= 6 and flight.rmse < resid_tol
                and flight.t_start < flight.apex_t() < flight.t_end
                and _observed_y_span(flight) > 2 * resid_tol
                and abs(parked.bx) * parked.duration() <= 2 * resid_tol
                and _observed_y_span(parked) <= 2 * resid_tol
                and _vertical_motion_unresolved(parked)
                and not _merge_preserves_arc(union, flight, resid_tol)):
            return flight
    return None


def _flights_distorted_by_two_apex_merge(
    union: Arc, a: Arc, b: Arc, resid_tol: float,
) -> list[Arc]:
    """Disjoint witnessed apexes belong to separate free flights.

    Retain each materially distorted constituent independently: recovering an
    earlier flight must not erase the later one. The subsequent plausibility
    and fixed cohort-gravity gates still apply to every retained fit.
    """
    a, b = sorted((a, b), key=lambda arc: (arc.t_start, arc.t_end))
    if a.t_end > b.t_start:
        return []
    if not all(
        arc.n_points >= 6 and arc.rmse < resid_tol
        and arc.t_start < arc.apex_t() < arc.t_end
        and not _vertical_motion_unresolved(arc)
        for arc in (a, b)
    ):
        return []
    return [arc for arc in (a, b) if not _merge_preserves_arc(union, arc, resid_tol)]


def _merge_preserves_arc(union: Arc, arc: Arc, resid_tol: float) -> bool:
    """Keep the measured trajectory within the existing fit error budget.

    Aggregate residuals can hide a bad merge: a dense unrelated fragment can
    pull a union away from a well-measured flight. Compare fitted positions
    only over the constituent's observed span, without extrapolating it.
    The difference in y is quadratic, so its maximum absolute deviation is
    at an endpoint or its stationary point; x needs only the endpoints.
    """
    duration = arc.duration()
    offset = arc.t_start - union.t_start
    quadratic = union.ay - arc.ay
    linear = 2 * union.ay * offset + union.by - arc.by
    times = [arc.t_start, arc.t_end]
    if quadratic != 0:
        stationary = -linear / (2 * quadratic)
        if 0 < stationary < duration:
            times.append(arc.t_start + stationary)
    return (
        all(abs(union.y_at(t) - arc.y_at(t)) <= resid_tol for t in times)
        and all(abs(union.x_at(t) - arc.x_at(t)) <= 2 * resid_tol
                for t in (arc.t_start, arc.t_end))
    )


def _ruled_out(
    arr: np.ndarray, arcs: list[Arc], pairs: list[tuple[int, int]],
    lo: np.ndarray, hi: np.ndarray, resid_tol: float, margin: float,
) -> np.ndarray:
    """Which ``pairs`` of arcs cannot be one flight: their union has fewer than
    three points, or its closed-form fit misses an acceptance bound of
    `_fit_union` by more than ``margin``. Arc k spans the rows ``lo[k]:hi[k]``."""
    first, last = lo.tolist(), hi.tolist()
    # The rows that the pairs of each arc span, and which of them lie near its parabola.
    reach: dict[int, tuple[int, int]] = {}
    for i, j in pairs:
        end = max(last[i], last[j])
        for k in (i, j):
            start, stop = reach.get(k, (first[i], end))
            reach[k] = min(start, first[i]), max(stop, end)
    near = {k: y_residuals(arcs[k], arr[start:stop]) < 2 * resid_tol
            for k, (start, stop) in reach.items()}
    members = []
    for i, j in pairs:
        start, end = first[i], max(last[i], last[j])
        near_i, near_j = (near[k][start - reach[k][0] : end - reach[k][0]] for k in (i, j))
        keep = near_i | near_j
        if last[i] < first[j]:
            keep[last[i] - start : first[j] - start] = False  # between the two spans
        members.append(np.flatnonzero(keep) + start)
    count = np.array([len(rows) for rows in members])
    ruled_out = count < 3
    if ruled_out.all():
        return ruled_out
    t, x, y, w = arr[np.concatenate([rows for rows in members if len(rows) >= 3])].T
    count = count[~ruled_out]
    starts = np.cumsum(count) - count

    def total(values: np.ndarray) -> np.ndarray:
        return np.add.reduceat(values, starts)

    def each(per_pair: np.ndarray) -> np.ndarray:
        return np.repeat(per_pair, count)

    dt = t - each(t[starts])  # a pair's rows ascend in time
    weight, (ay, by, cy, bx, cx) = _solve_each(total, dt, x, y, w)
    y_res = ((each(ay) * dt + each(by)) * dt + each(cy) - y) * w
    x_res = each(bx) * dt + each(cx) - x
    # NaN misses nothing, so a pair whose sums cannot be solved is not ruled out.
    misses = ((np.sqrt(total(y_res * y_res) / weight) > resid_tol + margin)
              | (np.sqrt(total(x_res * x_res) / count) > 2 * resid_tol + margin))
    ruled_out[~ruled_out] = misses
    return ruled_out


def _fit_union(a: Arc, b: Arc, pts: np.ndarray, resid_tol: float) -> Arc | None:
    """The one flight that ``a`` and ``b`` are pieces of, or None. ``pts`` are the
    points of both spans."""
    keep_a = y_residuals(a, pts) < 2 * resid_tol
    keep_b = y_residuals(b, pts) < 2 * resid_tol
    pts = pts[keep_a | keep_b]
    try:
        union = fit_arc(pts)
    except ValueError:
        return None  # degenerate union (e.g. all-same-timestamp cluster)
    if union.rmse > resid_tol:
        return None
    # x-gate: even when the union's y-fit looks fine, a fused pair of
    # crossing balls will not lie on one consistent x(t) line. Reject
    # unions whose x-residuals against their own linear x-fit are too
    # large to be one ball.
    dt = pts[:, 0] - union.t_start
    x_pred = union.bx * dt + union.cx
    x_rmse = float(np.sqrt(np.mean((x_pred - pts[:, 1]) ** 2)))
    return None if x_rmse > 2 * resid_tol else union


def _merge_pass(
    arr: np.ndarray, arcs: list[Arc], resid_tol: float, *,
    merged_flights: list[tuple[Arc, Arc]] | None = None,
    lineage: list[Arc] | None = None,
    stationary_candidates: list[Arc] | None = None,
    recovery_mode: MergeRecoveryMode = "whole-recording",
    margin: float | None = None, ball: tuple[float, float] | None = None,
    joined_pairs: list[tuple[Arc, Arc]] | None = None,
) -> list[Arc]:
    """Merge same-ball fragments split by a crossing with another ball's arc.

    Candidates are scanned by ascending ``t_start``, not just the immediate
    list neighbor: a ball crossing another mid-flight can leave its own
    fragments with a different ball's arc time-interleaved between them, so
    the two pieces that truly belong together are not adjacent in this sort
    order. Scanning ahead until the time gap exceeds the threshold finds them
    while keeping the same acceptance test (``union.rmse <= resid_tol``) that
    guards against merging genuinely different balls.

    y-rmse alone is not enough, though: two fragments from *different* balls
    that cross paths through the same y-corridor (e.g. one ball rising in x
    while another falls in x, briefly overlapping in y around the same time)
    can union into a single low-y-rmse arc, because y alone doesn't carry
    ball identity there. A real single ball has an (approximately) constant
    x-velocity across a short merge window, so we additionally require the
    union's own linear x-fit to explain the merged points, and reject
    outright when the two fragments' fitted x-velocities point in opposite
    directions with meaningful magnitude -- the structural signature of a
    crossing rather than one continuous flight.

    Two balls thrown together from close hands pass both tests, because they
    move alike. ``ball``, the size of a ball box, tells them apart (side_by_side).

    ``merged_flights`` records candidates for the actual cohort's gravity gate.
    Whole-recording mode retains the earlier distorted two-apex constituent;
    streaming mode requires stationary-recovery ancestry and retains each
    distorted constituent independently. Arc lineage is local to one extraction.

    Requires ``arr`` sorted by t (extract_arcs sorts it), so a union's rows
    come from two index ranges. A union whose closed-form fit misses either
    acceptance bound by more than ``margin`` (`_exact_margin` of ``arr``) is
    rejected without fit_arc; every other union takes fit_arc's acceptance test
    unchanged.

    Live analysis remembers whether two arcs merge, by the arcs, their rows and
    the settings of the fit. A rule that reads anything else must go into that
    key, or be tested outside the remembered step.
    """
    arcs = sorted(arcs, key=lambda a: a.t_start)
    margin = _exact_margin(arr) if margin is None else margin
    t = arr[:, 0]
    lo = np.searchsorted(t, [a.t_start for a in arcs], side="left")
    hi = np.searchsorted(t, [a.t_end for a in arcs], side="right")
    n = len(arcs)
    pairs = []
    for i, a in enumerate(arcs):
        for j in range(i + 1, n):
            b = arcs[j]
            if b.t_start - a.t_end >= 0.2:
                break  # candidates sorted by t_start: gap only grows from here
            # Crossing-balls signature: opposite-signed, non-negligible
            # x-velocities. A single ball's x-velocity can't flip sign like
            # this over such a short window, so reject before even fitting
            # the union.
            if not (a.bx * b.bx < 0 and abs(a.bx) > 0.02 and abs(b.bx) > 0.02):
                pairs.append((i, j))
    memory = step_memory.get()
    if memory is not None:
        # A union depends on these two of its arcs, and on the settings.
        names = [pack("5d", a.t_start, a.t_end, a.ay, a.by, a.cy) + arr[i:j].tobytes()
                 for a, i, j in zip(arcs, lo.tolist(), hi.tolist())]
        settings = "union", resid_tol, record_members.get()
    candidates: list[list[int]] = [[] for _ in arcs]
    new = []
    for i, j in pairs:
        known = UNKNOWN if memory is None else memory.find((settings, names[i], names[j]))
        if known is UNKNOWN:
            new.append((i, j))
        elif known is not None:
            candidates[i].append(j)
    for block in range(0, len(new), _BLOCK):
        some = new[block : block + _BLOCK]
        ruled_out = _ruled_out(arr, arcs, some, lo, hi, resid_tol, margin)
        for (i, j), impossible in zip(some, ruled_out.tolist()):
            if not impossible:
                candidates[i].append(j)
            elif memory is not None:
                memory.keep((settings, names[i], names[j]), None)
    used = [False] * n
    merged: list[Arc] = []
    next_lineage: list[Arc] = []
    for i in range(n):
        if used[i]:
            continue
        a = arcs[i]
        best_j, best_union = None, None
        for j in sorted(candidates[i]):
            if used[j]:
                continue

            def fit_union() -> Arc | None:
                # sorted by t_start, so lo[i] <= lo[j]: overlapping or touching
                # spans are one slice, disjoint ones two
                if lo[j] <= hi[i]:
                    pts = arr[lo[i] : max(hi[i], hi[j])]
                else:
                    pts = np.concatenate((arr[lo[i] : hi[i]], arr[lo[j] : hi[j]]))
                return _fit_union(a, arcs[j], pts, resid_tol)

            if memory is None:
                union = fit_union()
            else:
                union = memory.recall((settings, names[i], names[j]), fit_union)
            # Not remembered: the size of a ball box changes with the window.
            if union is None:
                continue
            if side_by_side(a, arcs[j], ball):
                if joined_pairs is None:
                    continue
                joined_pairs.append((a, arcs[j]))
            if best_union is None or union.rmse < best_union.rmse:
                best_j, best_union = j, union
        if best_j is not None:
            best_union = best_union.model_copy()
            used[i] = used[best_j] = True
            merged.append(best_union)
            ancestors = [arc for arc in (a, arcs[best_j])
                         if lineage is not None and any(arc is old for old in lineage)]
            if ancestors:
                next_lineage.append(best_union)
            if merged_flights is not None:
                flight = _flight_distorted_by_stationary_merge(best_union, a, arcs[best_j], resid_tol)
                if flight is not None:
                    merged_flights.append((best_union, flight))
                    if stationary_candidates is not None:
                        stationary_candidates.append(flight)
                elif recovery_mode == "whole-recording" or ancestors:
                    flights = _flights_distorted_by_two_apex_merge(
                        best_union, a, arcs[best_j], resid_tol,
                    )
                    if recovery_mode == "whole-recording":
                        # Preserve the independently validated whole-recording
                        # behavior: only the earlier damaged constituent.
                        flights = [candidate for candidate in flights if candidate is a]
                    merged_flights.extend((best_union, candidate) for candidate in flights)
                    next_lineage.extend(arc for arc in ancestors
                                        if any(arc is candidate for candidate in flights))
        else:
            merged.append(a)
            if lineage is not None and any(a is old for old in lineage):
                next_lineage.append(a)
    if lineage is not None:
        lineage[:] = next_lineage
    return merged


def _prune(
    arcs: list[Arc], g_range: tuple[float, float], resid_tol: float,
    min_points: int, min_duration: float, shape: float,
) -> list[Arc]:
    """Drop arcs that aren't physically plausible ball flights.

    ``lo <= ay <= hi`` bounds vertical motion to a plausible gravity range, and
    `crosses_too_fast` bounds sideways motion.
    """
    lo, hi = g_range[0] / 2.0, g_range[1] / 2.0
    return [
        a for a in arcs
        if a.n_points >= min_points
        and a.duration() >= min_duration
        and lo <= a.ay <= hi
        and a.rmse <= resid_tol
        and not crosses_too_fast(a, shape)
    ]


def _shared_gravity(ays: list[float], band: float = _GRAVITY_BAND) -> float:
    """The gravity (as ``ay``) that the fits of a whole recording share.

    The median is a throw's only while the throws are the majority. False
    detections and hand lifts can outnumber them in a long recording, and two
    camera distances can split them. If fewer than half of the fits lie within
    ``band`` of the median, a value that more fits agree on replaces it.
    """
    v = np.sort(ays)

    def agreeing(gravity: float) -> int:
        return np.count_nonzero(np.abs(v - gravity) <= band * gravity)

    median = float(np.median(v))
    if 2 * agreeing(median) >= len(v):
        return median
    first = np.searchsorted(v, (1.0 - band) * v, side="left")
    last = np.searchsorted(v, (1.0 + band) * v, side="right")
    largest = np.argmax(last - first)
    shared = float(np.median(v[first[largest]:last[largest]]))
    return shared if agreeing(shared) > agreeing(median) else median


def _gravity_prune(
    arcs: list[Arc], band: float = _GRAVITY_BAND, *,
    merged_flights: list[tuple[Arc, Arc]] | None = None,
    restored_flights: list[Arc] | None = None,
    observed_band: list[tuple[float, float]] | None = None,
    prior_band: tuple[float, float] | None = None,
    linked_flights: list[tuple[Arc, Arc]] | None = None,
    whole_recording: bool = True,
) -> list[Arc]:
    """Self-consistency: all real arcs share one gravity, so curvature outliers
    (cross-ball chimeras fit ay far above the cohort) are spurious. Needs a
    quorum of >=4 arcs to say what it is. A streaming caller may
    supply a prior cohort's band for linked two-apex replacements only; that
    fallback never filters unrelated small-cohort arcs. Expose the actual
    current band so extraction can retain it without recomputing it. A live
    window takes the plain median (see docs/parameter-tuning.md).
    """
    if len(arcs) < 4:
        kept = list(arcs)
        if prior_band is None:
            return arcs
        lo, hi = prior_band
        for union, flight in linked_flights or []:
            if (any(union is a for a in arcs) and not lo <= union.ay <= hi
                    and lo <= flight.ay <= hi):
                kept = [a for a in kept if a is not union]
                if flight not in kept:
                    kept.append(flight)
                    if restored_flights is not None:
                        restored_flights.append(flight)
        return kept
    ays = [a.ay for a in arcs]
    gravity = _shared_gravity(ays, band) if whole_recording else float(np.median(ays))
    lo, hi = (1.0 - band) * gravity, (1.0 + band) * gravity
    if observed_band is not None:
        observed_band.append((lo, hi))
    kept = [a for a in arcs if lo <= a.ay <= hi]
    # Restore only a plausible, witnessed flight that a damaging merge would
    # otherwise erase. Keep the actual merged cohort's gravity band:
    # adding a recovered fit must not shift the gate for unrelated arcs.
    for union, flight in merged_flights or []:
        if (union in arcs and union not in kept and lo <= flight.ay <= hi
                and flight not in kept):
            kept.append(flight)
            if restored_flights is not None:
                restored_flights.append(flight)
    return kept


# Split-stitch tunables (turn-4 overcount-surgeon bake-off, stage B): merges
# a single flight that a brief mid-flight detection dropout split into two
# sequential arcs. Deliberately conservative -- measured on the full turn-4
# battery to fire only on genuine same-flight splits (2 true repairs on af1,
# 0 elsewhere): a gap budget, midpoint continuity in both y and x, curvature
# (ay) agreement, compatible x-velocity sign, and a strict union-refit
# acceptance test are ALL required together before two arcs are merged.
_STITCH_GAP_MAX = 0.25
_STITCH_AY_BAND = 0.30


def _stitch_splits(dets: list[Detection], arcs: list[Arc], resid_tol: float) -> list[Arc]:
    """Merge sequential same-flight arc splits (final pass in extract_arcs).

    A brief mid-flight detection gap can make ``_link_fragments`` /
    ``_split_ballistic`` mint two arcs for what was really one continuous
    ball flight (see test_split_flight_gets_stitched_back_into_one_arc).
    This scans consecutive-in-time arc pairs and, only when their fitted
    parabolas agree closely enough across the gap to plausibly be one
    flight, refits the union of their member detections and accepts the
    merge only if that union is itself a clean single-arc fit -- the same
    acceptance bar (``resid_tol`` / ``2*resid_tol`` on x) real extraction
    uses everywhere else, so a stitched arc is never worse-fit than a
    freshly-extracted one would be. Requires ``arcs`` to already carry
    real, distinct ids (assign_detections's "no arc fits" sentinel is -1,
    which collides with fit_arc's default arc_id).
    """
    arcs = sorted(arcs, key=lambda a: a.t_start)
    continuity_tol = 2.0 * resid_tol
    changed = True
    while changed:
        changed = False
        for i in range(len(arcs) - 1):
            a = arcs[i]
            for j in range(i + 1, len(arcs)):
                b = arcs[j]
                gap = b.t_start - a.t_end
                if gap > _STITCH_GAP_MAX:
                    break  # candidates sorted by t_start: gap only grows from here
                if gap < 0:
                    continue
                tm = a.t_end + 0.5 * gap
                if abs(a.y_at(tm) - b.y_at(tm)) >= continuity_tol:
                    continue
                if abs(a.x_at(tm) - b.x_at(tm)) >= continuity_tol:
                    continue
                if abs(a.ay - b.ay) > _STITCH_AY_BAND * max(a.ay, b.ay):
                    continue
                # Crossing-balls signature (same guard as _merge_pass): a
                # single ball's x-velocity can't flip sign like this across
                # such a short gap.
                if a.bx * b.bx < 0 and abs(a.bx) > 0.02 and abs(b.bx) > 0.02:
                    continue
                window = [d for d in dets if a.t_start - 0.02 <= d.t <= b.t_end + 0.02]
                owner = assign_detections(window, [a, b], resid_tol=resid_tol)
                member = [d for d, o in zip(window, owner) if o in (a.id, b.id)]
                if len(member) < 4:
                    continue
                try:
                    union = fit_arc(points_array(member))
                except ValueError:
                    continue
                if union.rmse > resid_tol:
                    continue
                pts = points_array(member)
                dt = pts[:, 0] - union.t_start
                x_rmse = float(np.sqrt(np.mean((union.bx * dt + union.cx - pts[:, 1]) ** 2)))
                if x_rmse > 2 * resid_tol:
                    continue
                union = union.model_copy(update={"id": a.id})
                arcs = arcs[:i] + [union] + [c for c in arcs[i + 1 :] if c is not b]
                arcs.sort(key=lambda arc: arc.t_start)
                changed = True
                break
            if changed:
                break
    return arcs


# Arc-level parallel-arc dedup defaults (Plan 5 task 2b; full adjudication
# and combo-sweep history recorded in docs/parameter-tuning.md and in the
# committed findings doc
# docs/superpowers/plans/2026-08-03-meschke-validation-findings.md.
# .superpowers/sdd/task-2b-report.md §§9-10 has additional per-round detail
# but is an untracked local file, not resolvable from a fresh clone).
# Single-sourced here as module constants so AnalyzeConfig's own fields
# reference the same values instead of duplicating the literals (previously
# both dedup_parallel_arcs's keyword defaults and AnalyzeConfig carried
# independent copies of 0.75/0.15, which could silently drift apart).
ARC_DEDUP_OVERLAP_FRAC = 0.75
ARC_DEDUP_TRAJ_TOL = 0.15


def dedup_parallel_arcs(
    arcs: list[Arc], *, overlap_frac: float = ARC_DEDUP_OVERLAP_FRAC,
    traj_tol: float = ARC_DEDUP_TRAJ_TOL, samples: int = 5,
    ball: tuple[float, float] | None = None,
) -> list[Arc]:
    """Collapse arcs that trace the same physical flight (Plan 5 task 2b).

    Field motivation: per-frame duplicate-box clustering (detect/cluster.py)
    turns duplicate/crossing discrimination into a box-confidence question --
    but on REAL footage two crossing balls virtually always differ in
    confidence, so the box-level strict-lower-confidence guard that protects
    genuine crossings cannot also collapse duplicate storms without a large
    enough merge_dist to start swallowing real crossings too (measured:
    ss531_id_005 40->16 catches against an oracle of 63, see
    docs/superpowers/plans/2026-08-03-meschke-validation-findings.md).
    Box-level geometry in one frame simply lacks the discriminating
    information; full arc TRAJECTORIES have it -- a duplicate-box storm
    mints two (or more) arcs that trace nearly the same parabola over their
    ENTIRE shared time window (one physical flight seen through jittered
    duplicate boxes), while two crossing balls trace different trajectories
    that merely intersect briefly (near-zero separation at one instant, but
    large separation everywhere else in the window). Run AFTER extract_arcs
    and BEFORE the event-derivation tail (analyze.py's ``_events_from_arcs``)
    so both offline and realtime callers share the fix (same integration
    point clustering already uses).

    Only pairs whose temporal overlap exceeds ``overlap_frac`` of the
    SHORTER arc's own span are even compared -- a real crossing's brief
    intersection is not "overlap" in this sense; the two arcs' full spans
    need not coincide at all for two crossing balls. For a qualifying pair,
    both trajectories are sampled at ``samples`` evenly spaced times across
    the OVERLAP window (``Arc.x_at``/``Arc.y_at``); if the mean per-sample
    ``|dx| + |dy|`` is under ``traj_tol``, they are judged the same flight
    and only the better-witnessed one survives (higher ``n_points``, ties
    broken by lower ``rmse`` -- mirrors detect/cluster.py's own tie-break
    preference for "more real evidence wins").

    Two balls thrown together also trace nearly the same parabola, up to
    ``traj_tol`` apart. ``ball``, the size of a ball box, tells the two cases
    apart (see ``side_by_side``). Without it such a pair counts as one flight.
    A shadow passes for a second ball here (see ``without_shadows``).

    Applied greedily best-witnessed-first, mirroring detect/cluster.py's
    confidence-first greedy absorption: arcs are visited in
    ``(n_points desc, rmse asc)`` order, and a visited, still-surviving arc
    drops every later (worse-witnessed), still-surviving arc that duplicates
    it. A duplicate CLUSTER of 3+ parallel arcs therefore collapses directly
    to its one best-witnessed member (every member is compared against the
    best when the best is visited), not just pairwise-adjacent ones.
    """
    if not 0.0 <= overlap_frac <= 1.0:
        raise ValueError(f"overlap_frac must be in [0, 1] (got {overlap_frac})")
    if traj_tol < 0.0:
        raise ValueError(f"traj_tol must be >= 0 (got {traj_tol})")
    if len(arcs) < 2:
        return list(arcs)

    order = sorted(range(len(arcs)), key=lambda i: (-arcs[i].n_points, arcs[i].rmse))
    dropped = [False] * len(arcs)
    for oi in range(len(order)):
        i = order[oi]
        if dropped[i]:
            continue
        a = arcs[i]
        for oj in range(oi + 1, len(order)):
            j = order[oj]
            if dropped[j]:
                continue
            if (_same_flight(a, arcs[j], overlap_frac, traj_tol, samples)
                    and not side_by_side(a, arcs[j], ball, samples, together=True)):
                dropped[j] = True
    return [a for a, d in zip(arcs, dropped) if not d]


def without_shadows(
    arcs: list[Arc], dets: list[Detection], *, overlap_frac: float = ARC_DEDUP_OVERLAP_FRAC,
    traj_tol: float = ARC_DEDUP_TRAJ_TOL, samples: int = 5,
) -> list[Arc]:
    """Leave out flights beside a ball that the detector is much surer of.

    Only pairs that ``dedup_parallel_arcs`` keeps because of their gap are
    compared. A second box on one ball can lie closer to the next ball than its
    own ball does. If that ball is in the air together with the next one, but too
    far from it to be compared, the box leaves the next one alone. ``dets`` are
    the boxes without the ones that stand still, because those show the size of
    something else.
    """
    dets = sorted(dets, key=lambda d: d.t)
    ball = ball_box(dets)

    def reaches_past_its_ball(box, other):
        return any(
            _same_flight(own, box, overlap_frac, traj_tol, samples)
            and _apart(own, box, ball, samples) <= _BALLS_APART
            and _same_flight(own, other, overlap_frac, math.inf, samples)  # at the same time
            and not _same_flight(own, other, overlap_frac, traj_tol, samples)
            and _confidence(own, dets, ball) >= _confidence(box, dets, ball)
            for own in arcs)

    shadows = set()
    for i, a in enumerate(arcs):
        for j in range(i + 1, len(arcs)):
            if (_same_flight(a, arcs[j], overlap_frac, traj_tol, samples)
                    and side_by_side(a, arcs[j], ball, samples, together=True)
                    and not equally_sure(a, arcs[j], dets, ball)):
                weak, sure = sorted((i, j), key=lambda k: _confidence(arcs[k], dets, ball))
                if not reaches_past_its_ball(arcs[sure], arcs[weak]):
                    shadows.add(weak)
    return [a for i, a in enumerate(arcs) if i not in shadows]


def shows_copies(arcs: list[Arc], dets: list[Detection]) -> bool:
    """Whether the flights that pass for two balls thrown together are one ball and its copy.

    The detector can be as sure of a reflection, or of a sharp shadow, as of the
    ball. It keeps its gap to the ball from the throw to the catch. Two hands do
    not throw that evenly for long, but they can by chance, so a few pairs do not
    tell. ``dets`` is as in ``without_shadows``.
    """
    dets = sorted(dets, key=lambda d: d.t)
    ball = ball_box(dets)
    pairs = same = 0
    for i, a in enumerate(arcs):
        for b in arcs[i + 1:]:
            if (_same_flight(a, b, ARC_DEDUP_OVERLAP_FRAC, math.inf, 5)
                    and _two_balls(a, b, dets, ball, 5)):
                lo, hi = max(a.t_start, b.t_start), min(a.t_end, b.t_end)
                pairs += 1
                same += math.dist(_gap(a, b, lo, ball), _gap(a, b, hi, ball)) < _SAME_GAP
    return pairs >= _ENOUGH_PAIRS and 2 * same >= pairs


def without_repeats(
    arcs: list[Arc], known: int, dets: list[Detection], *,
    overlap_frac: float = ARC_DEDUP_OVERLAP_FRAC, samples: int = 5,
) -> list[Arc]:
    """Leave out later flights that can show the same ball as an earlier one.

    The first ``known`` flights stay. A later one that is in the air together with
    a flight before it must keep the gap of a second ball, at any distance, and the
    detector must be about as sure of it. One with nothing beside it stays without
    a check. ``dets`` is as in ``without_shadows``.
    """
    dets = sorted(dets, key=lambda d: d.t)
    ball = ball_box(dets)
    kept = arcs[:known]
    for flight in arcs[known:]:
        beside = [a for a in kept if _same_flight(flight, a, overlap_frac, math.inf, samples)]
        if all(_two_balls(flight, a, dets, ball, samples)
               and (_follows_a_ball(flight, dets, ball) or not _follows_a_ball(a, dets, ball))
               for a in beside):
            kept.append(flight)
    return kept


def second_flights(
    arcs: list[Arc], flights: list[Arc], dets: list[Detection],
) -> tuple[list[Arc], list[Arc]]:
    """Match each of ``arcs`` to the nearest of ``flights``, and return those left over,
    the best seen first.

    An arc that joins two balls runs between them, so few boxes lie on it. The
    flight that it is matched to takes its place in the first list.
    """
    dets = sorted(dets, key=lambda d: d.t)
    ball = ball_box(dets)
    near = []
    for i, a in enumerate(arcs):
        for j, b in enumerate(flights):
            lo, hi = max(a.t_start, b.t_start), min(a.t_end, b.t_end)
            if hi - lo > ARC_DEDUP_OVERLAP_FRAC * min(a.duration(), b.duration()):
                near.append((abs(a.x_at(hi) - b.x_at(hi)) + abs(a.y_at(hi) - b.y_at(hi)), i, j))
    of: dict[int, int] = {}
    taken: set[int] = set()
    for gap, i, j in sorted(near):
        if gap < ARC_DEDUP_TRAJ_TOL and i not in of and j not in taken:
            of[i] = j
            taken.add(j)
    first = [
        flights[of[i]].model_copy(update={"id": a.id})
        if ball and i in of and not _follows_a_ball(a, dets, ball) else a
        for i, a in enumerate(arcs)]
    left = [b for j, b in enumerate(flights) if j not in taken]
    return first, sorted(left, key=lambda a: (-a.n_points, a.rmse))


def _two_balls(a: Arc, b: Arc, dets: list[Detection], ball: tuple[float, float] | None,
               samples: int) -> bool:
    return (side_by_side(a, b, ball, samples, together=True)
            and equally_sure(a, b, dets, ball))


def _same_flight(
    a: Arc, b: Arc, overlap_frac: float, traj_tol: float, samples: int,
) -> bool:
    """True if `a` and `b` are judged the same physical flight (the
    per-pair predicate behind `dedup_parallel_arcs` -- see its own
    docstring for the acceptance rule this implements).

    Two balls thrown together from hands less than `traj_tol` apart also
    pass. `side_by_side` tells them from one ball seen twice.
    """
    ov_start = max(a.t_start, b.t_start)
    ov_end = min(a.t_end, b.t_end)
    ov_dur = ov_end - ov_start
    if ov_dur <= 0.0:
        return False
    shorter_span = min(a.duration(), b.duration())
    if shorter_span <= 0.0 or ov_dur <= overlap_frac * shorter_span:
        return False
    if samples <= 1:
        ts = [ov_start + 0.5 * ov_dur]
    else:
        ts = [ov_start + k * ov_dur / (samples - 1) for k in range(samples)]
    total = sum(abs(a.x_at(t) - b.x_at(t)) + abs(a.y_at(t) - b.y_at(t)) for t in ts)
    return (total / len(ts)) < traj_tol


def assign_detections(
    dets: list[Detection],
    arcs: list[Arc],
    *,
    resid_tol: float = 0.02,
    time_margin: float = 0.02,
) -> list[int]:
    """Best-fitting arc id per detection (input order), or -1 if none fits.

    Same acceptance rule as EM assignment (max of y/x residuals under
    2*resid_tol), so 'assigned' means 'would have survived extraction'.
    This is the auto-labeler's precision gate (spec §5).
    """
    out: list[int] = []
    for d in dets:
        best_id, best_res = -1, 2.0 * resid_tol
        for arc in arcs:
            if not (arc.t_start - time_margin <= d.t <= arc.t_end + time_margin):
                continue
            dt = d.t - arc.t_start
            ry = abs(arc.ay * dt * dt + arc.by * dt + arc.cy - d.y)
            rx = abs(arc.bx * dt + arc.cx - d.x)
            res = max(ry, rx)
            if res < best_res:
                best_id, best_res = arc.id, res
        out.append(best_id)
    return out
