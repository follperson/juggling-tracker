"""Time-only scoring restricted to exhaustively reviewed contact coverage."""
from __future__ import annotations

import heapq
import math
from bisect import bisect_left, bisect_right

from juggletrack.eval.labels import ReviewedCatchWindow, validate_catch_coverage
from juggletrack.events.catches import reported_catches
from juggletrack.types import CatchEvent, SessionResult


def pool_catch_timing(reports: list[dict]) -> dict:
    """Pool counts before computing rates; undefined denominators stay unknown."""
    tp = sum(r["tp"] for r in reports)
    fp = sum(r["fp"] for r in reports)
    fn = sum(r["fn"] for r in reports)
    return {
        "reviewed_windows": sum(r["reviewed_windows"] for r in reports),
        "reviewed_seconds": sum(r["reviewed_seconds"] for r in reports),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def score_catch_windows(
    predictions: list[CatchEvent], windows: list[ReviewedCatchWindow],
) -> dict:
    """Maximum-cardinality point/interval matching, without a timing tolerance.

    Process predictions chronologically and match the eligible bracket that
    expires first. Swapping that choice with any later-expiring bracket cannot
    reduce future matches, so this interval-specific greedy matching is maximum.
    Original bracket indices disambiguate simultaneous or identical contacts.
    """
    validate_catch_coverage(windows)
    ordered = sorted(predictions, key=lambda event: (event.t, event.arc_id))
    times = [event.t for event in ordered]
    results = []
    for window in windows:
        pending = sorted(enumerate(window.catches), key=lambda pair: pair[1].earliest_t)
        active: list[tuple[float, int]] = []
        cursor = 0
        matched: set[int] = set()
        matches, extras = [], []
        start = bisect_left(times, window.start_t)
        end = bisect_left(times, window.end_t)
        for event in ordered[start:end]:
            while cursor < len(pending) and pending[cursor][1].earliest_t <= event.t:
                index, bracket = pending[cursor]
                heapq.heappush(active, (bracket.latest_t, index))
                cursor += 1
            while active and active[0][0] < event.t:
                heapq.heappop(active)
            if not active:
                extras.append({"t": event.t, "arc_id": event.arc_id})
                continue
            _, index = heapq.heappop(active)
            matched.add(index)
            matches.append({"reference_index": index, **window.catches[index].model_dump(),
                            "predicted_t": event.t, "arc_id": event.arc_id})
        misses = [{"reference_index": i, **bracket.model_dump()}
                  for i, bracket in enumerate(window.catches) if i not in matched]
        results.append({"start_t": window.start_t, "end_t": window.end_t,
                        "matches": matches, "extras": extras, "misses": misses})
    counts = {
        "reviewed_windows": len(windows),
        "reviewed_seconds": sum(w.end_t - w.start_t for w in windows),
        "tp": sum(len(w["matches"]) for w in results),
        "fp": sum(len(w["extras"]) for w in results),
        "fn": sum(len(w["misses"]) for w in results),
    }
    return {**pool_catch_timing([counts]), "windows": results}


def evaluate_catch_timing(session: SessionResult, windows: list[ReviewedCatchWindow]) -> dict:
    """Score the same reported timestamps used by the recording overlay."""
    return score_catch_windows(reported_catches(session), windows)


def compare_catch_clocks(
    session: SessionResult,
    windows: list[ReviewedCatchWindow],
    *,
    association_tolerance_s: float = 0.14,
    diagnostic_tolerance_s: float = 0.0,
) -> dict:
    """Freeze time-only associations on geometric times, then compare both clocks.

    Associations maximize pairs within association_tolerance_s, then minimize
    total distance to the original brackets, preserving temporal order (bracket
    midpoint, then bounds/index; crossing time, then arc ID). This is a timing
    diagnostic, not evidence of physical identity or false catches. Diagnostic
    tolerance never changes associations or expands the reviewed coverage.
    """
    validate_catch_coverage(windows)
    for value in (association_tolerance_s, diagnostic_tolerance_s):
        if not math.isfinite(value) or value < 0:
            raise ValueError("catch timing tolerances must be finite and nonnegative")
    events = sorted(reported_catches(session), key=lambda e: (e.crossing_t, e.arc_id))
    if any(not math.isfinite(t) for e in events for t in (e.t, e.crossing_t)):
        raise ValueError("catch timestamps must be finite")

    def error(t, bracket):
        return min(0.0, t - bracket.earliest_t) + max(0.0, t - bracket.latest_t)

    def clock(t, bracket):
        delta = error(t, bracket)
        return {"t": t, "signed_error_s": delta,
                "direction": "early" if delta < 0 else "late" if delta > 0 else "inside",
                "inside_bracket": bracket.earliest_t <= t <= bracket.latest_t,
                "within_diagnostic_tolerance": abs(delta) <= diagnostic_tolerance_s}

    crossing_times = [e.crossing_t for e in events]
    ordered_windows = sorted(enumerate(windows), key=lambda pair: pair[1].start_t)
    starts = [window.start_t for _, window in ordered_windows]

    def window_index(t):
        i = bisect_right(starts, t) - 1
        if i >= 0 and t < ordered_windows[i][1].end_t:
            return ordered_windows[i][0]
        return None

    def event_row(e):
        return {"arc_id": e.arc_id, "reported_t": e.t, "crossing_t": e.crossing_t,
                "timing_source": e.timing_source,
                "crossing_window_index": window_index(e.crossing_t),
                "reported_window_index": window_index(e.t)}

    results, covered = [], set()
    for wi, window in enumerate(windows):
        lo = bisect_left(crossing_times, window.start_t)
        hi = bisect_left(crossing_times, window.end_t)
        preds = list(enumerate(events[lo:hi], start=lo))
        covered.update(range(lo, hi))
        refs = sorted(enumerate(window.catches),
                      key=lambda p: ((p[1].earliest_t + p[1].latest_t) / 2,
                                     p[1].earliest_t, p[1].latest_t, p[0]))
        matched = _associate_clocks(preds, refs, association_tolerance_s)
        used_p = {i for i, _ in matched}
        used_r = {j for _, j in matched}
        pairs = []
        for i, j in matched:
            e, (ri, bracket) = preds[i][1], refs[j]
            pairs.append({"reference_index": ri, **bracket.model_dump(), **event_row(e),
                          "crossing": clock(e.crossing_t, bracket),
                          "reported": clock(e.t, bracket)})
        extra = [event_row(e) for i, (_, e) in enumerate(preds) if i not in used_p]
        missing = [{"reference_index": ri, **bracket.model_dump()}
                   for j, (ri, bracket) in enumerate(refs) if j not in used_r]
        results.append({"window_index": wi, "start_t": window.start_t,
                        "end_t": window.end_t, "matches": pairs,
                        "extra_reports": extra, "missed_references": missing})
    pairs = [p for w in results for p in w["matches"]]
    return {
        "association_clock": "crossing_t",
        "association_policy": "Monotone max pairs, min summed bracket distance; "
                              "reference midpoint/bounds/index and crossing/arc-ID order; "
                              "independent admission blocks; block-local ties prefer match, skip report, "
                              "skip reference. Identity unadjudicated.",
        "association_tolerance_s": association_tolerance_s,
        "diagnostic_tolerance_s": diagnostic_tolerance_s,
        "interpretation": "Time-only associations; unmatched reports are not physical false catches.",
        "reviewed_windows": len(windows),
        "reviewed_seconds": sum(w.end_t - w.start_t for w in windows),
        "reviewed_reports": len(covered),
        "reviewed_references": sum(len(w.catches) for w in windows),
        "associated_pairs": len(pairs),
        "extra_reports": sum(len(w["extra_reports"]) for w in results),
        "missed_references": sum(len(w["missed_references"]) for w in results),
        "clocks": {name: {
            "inside_bracket": sum(p[name]["inside_bracket"] for p in pairs),
            "within_diagnostic_tolerance": sum(p[name]["within_diagnostic_tolerance"] for p in pairs),
            "early": sum(p[name]["direction"] == "early" for p in pairs),
            "late": sum(p[name]["direction"] == "late" for p in pairs),
        } for name in ("crossing", "reported")},
        "windows": results,
        "outside_reviewed_windows": [event_row(e) for i, e in enumerate(events) if i not in covered],
    }



def _associate_clocks(preds, refs, tolerance):
    """Exact monotone alignment in independent overlapping-admission blocks.

    Expanded reference intervals in separate components admit disjoint, ordered
    prediction ranges. No valid pair crosses a component boundary, so objectives
    decompose exactly. Ties are resolved within each component. Unadmitted points
    are skipped without allocating alignment cells. A dense component uses two
    cost rows and one byte per traceback cell, rather than Python tuple matrices.
    """
    components = []
    for j in sorted(range(len(refs)), key=lambda j: refs[j][1].earliest_t):
        bracket = refs[j][1]
        start = math.nextafter(bracket.earliest_t - tolerance, -math.inf)
        end = math.nextafter(bracket.latest_t + tolerance, math.inf)
        if components and start <= components[-1][1]:
            components[-1][1] = max(components[-1][1], end)
            components[-1][2].append(j)
        else:
            components.append([start, end, [j]])
    times = [e.crossing_t for _, e in preds]
    pairs = []
    for start, end, indices in components:
        indices.sort()
        lo, hi = bisect_left(times, start), bisect_right(times, end)
        n, m = hi - lo, len(indices)
        if not n:
            continue
        previous = [(0, 0.0)] * (m + 1)
        moves = [bytearray(m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            current = [(0, 0.0)] * (m + 1)
            for j in range(1, m + 1):
                bracket = refs[indices[j - 1]][1]
                t = times[lo + i - 1]
                distance = max(bracket.earliest_t - t, t - bracket.latest_t, 0.0)
                # Candidate order reproduces match, skip report, skip reference ties.
                best, move = previous[j], 1
                if current[j - 1] < best:
                    best, move = current[j - 1], 2
                if distance <= tolerance:
                    count, total = previous[j - 1]
                    candidate = (count - 1, total + distance)
                    if candidate <= best:
                        best, move = candidate, 3
                current[j], moves[i][j] = best, move
            previous = current
        i, j = n, m
        block = []
        while i and j:
            move = moves[i][j]
            if move == 3:
                block.append((lo + i - 1, indices[j - 1]))
                i, j = i - 1, j - 1
            elif move == 1:
                i -= 1
            else:
                j -= 1
        pairs.extend(reversed(block))
    return pairs
