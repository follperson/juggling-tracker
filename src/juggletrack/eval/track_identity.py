"""Center-gated identity diagnostics against independent per-ball source labels."""
from __future__ import annotations

from collections import defaultdict
from math import isfinite

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

from juggletrack.tracking.offline import TrackPoint
from juggletrack.types import Detection


def _identity_matches(
    predictions: list[tuple[float, float]], targets: list[tuple[float, float]],
    tolerance_px: float,
) -> tuple[int, list[tuple[int, int]]]:
    """Count all gated matches and identify pairs shared by every spatial optimum."""
    if not predictions or not targets:
        return 0, []
    distances = np.linalg.norm(
        np.asarray(predictions)[:, None] - np.asarray(targets)[None, :], axis=2,
    )
    eligible = distances <= tolerance_px
    pred_degree, target_degree = eligible.sum(axis=1), eligible.sum(axis=0)
    forced = []
    contested = []
    for pred, target in zip(*eligible.nonzero()):
        if pred_degree[pred] == target_degree[target] == 1:
            forced.append((int(pred), int(target)))
        else:
            numerator, denominator = float(distances[pred, target]).as_integer_ratio()
            contested.append((int(pred), len(predictions) + int(target), numerator, denominator))
    localized = len(forced)
    if not contested:
        return localized, forced

    # Binary64 distances have power-of-two denominators. A common integer scale
    # preserves even subpixel differences that a floating assignment can round away.
    scale = max(denominator for _, _, _, denominator in contested)
    graph = nx.Graph()
    graph.add_weighted_edges_from((left, right, -numerator * (scale // denominator))
                                  for left, right, numerator, denominator in contested)
    for nodes in nx.connected_components(graph):
        component = graph.subgraph(nodes).copy()
        best = nx.max_weight_matching(component, maxcardinality=True)
        best_weight = sum(component.edges[edge]["weight"] for edge in best)
        localized += len(best)
        for left, right in best:
            weight = component.edges[left, right]["weight"]
            component.remove_edge(left, right)
            other = nx.max_weight_matching(component, maxcardinality=True)
            other_weight = sum(component.edges[edge]["weight"] for edge in other)
            component.add_edge(left, right, weight=weight)
            # If forbidding this edge worsens the lexicographic optimum, it is forced.
            if (len(other), other_weight) < (len(best), best_weight):
                pred, label_node = sorted((left, right))
                forced.append((pred, label_node - len(predictions)))
    return localized, forced


def score_track_identity(
    tracks: list[TrackPoint], labels: list[list[Detection]], *, width: int, height: int,
    tolerance_px: float = 10, dead_gap_s: float = .2,
    reviewed_frame_span: tuple[int, int] | None = None,
) -> dict:
    """Report localization coverage alongside association errors and fragmentation.

    Only spatially forced matches supply identity evidence. Switch counts
    compare consecutive resolved samples, including across an ambiguous frame.
    Segments count contiguous resolved frames. IDF1 bounds retain all targets
    and predictions in the denominator.

    GT-ID changes compare consecutive resolved samples of a ball only while
    their elapsed time is <= dead_gap_s; longer gaps are separate reacquisitions.
    Track-ball switches compare different labelled balls assigned the same
    predicted ID under that same rule. Visible matched segments break whenever
    a labelled sample is unmatched or its predicted ID changes; unlabelled
    intervals reset segment continuity. IDF1 uses a global one-to-one mapping
    between output IDs and labelled balls. ``reviewed_frame_span=(start, stop)``
    asserts exhaustive visible-ball annotation on that half-open frame interval,
    including empty frames; only predictions there enter its denominator.
    Without that declaration, preserve the historical first-to-last visible
    label span. Sparse trajectories alone cannot establish reviewed empty tails.
    """
    if (width <= 0 or height <= 0 or not isfinite(tolerance_px) or tolerance_px <= 0
            or not isfinite(dead_gap_s) or dead_gap_s <= 0):
        raise ValueError("dimensions, tolerance and dead gap must be finite and positive")
    if reviewed_frame_span is not None:
        if (not isinstance(reviewed_frame_span, tuple) or len(reviewed_frame_span) != 2
                or any(type(v) is not int for v in reviewed_frame_span)
                or not 0 <= reviewed_frame_span[0] < reviewed_frame_span[1]):
            raise ValueError("reviewed_frame_span must be a nonempty half-open integer frame span")
    by_frame = defaultdict(list)
    gt_frame = defaultdict(list)
    seen_points = set()
    for p in tracks:
        key = (p.detection.frame_idx, p.track_id)
        if key in seen_points:
            raise ValueError("one predicted ID cannot have two observations in a frame")
        seen_points.add(key)
        if not all(isfinite(v) for v in (p.detection.x, p.detection.y, p.detection.t)):
            raise ValueError("nonfinite tracked center")
        by_frame[p.detection.frame_idx].append(p)
    for ball, trajectory in enumerate(labels):
        seen = set()
        for d in trajectory:
            if (reviewed_frame_span is not None
                    and not reviewed_frame_span[0] <= d.frame_idx < reviewed_frame_span[1]):
                raise ValueError("label outside reviewed_frame_span")
            if not all(isfinite(v) for v in (d.x, d.y, d.t)):
                raise ValueError("nonfinite label center")
            if d.frame_idx in seen:
                raise ValueError("duplicate per-ball label frame")
            seen.add(d.frame_idx)
            gt_frame[d.frame_idx].append((ball, d))
    last_ball = {}
    last_track = {}
    segments = defaultdict(int)
    id_changes = ball_switches = reacquisitions = matched = 0
    gt_id_comparisons = track_ball_comparisons = 0
    counts = defaultdict(int)
    previous_visible = {}
    ambiguous_frames = []
    ambiguous_matches = 0
    for frame in sorted(gt_frame):
        gt = gt_frame[frame]
        pred = by_frame[frame]
        localized, resolved = _identity_matches(
            [(p.detection.x * width, p.detection.y * height) for p in pred],
            [(d.x * width, d.y * height) for _, d in gt], tolerance_px)
        assigned = {gi: pred[pi].track_id for pi, gi in resolved}
        matched += localized
        uncertain = localized - len(resolved)
        if uncertain:
            ambiguous_matches += uncertain
            ambiguous_frames.append({"frame_idx": frame, "ambiguous_matches": uncertain})
        for gi, (ball, d) in enumerate(gt):
            identity = assigned.get(gi)
            old_visible = previous_visible.get(ball)
            if identity is not None:
                old = last_ball.get(ball)
                if old:
                    if d.t - old[1] <= dead_gap_s + 1e-9:
                        gt_id_comparisons += 1
                        id_changes += identity != old[0]
                    else:
                        reacquisitions += 1
                if (old_visible is None or old_visible != (frame - 1, identity)):
                    segments[ball] += 1
                prior = last_track.get(identity)
                if prior and d.t - prior[1] <= dead_gap_s + 1e-9:
                    track_ball_comparisons += 1
                    ball_switches += ball != prior[0]
                last_ball[ball] = (identity, d.t)
                last_track[identity] = (ball, d.t)
                counts[identity, ball] += 1
            previous_visible[ball] = (frame, identity)
    span = reviewed_frame_span
    if span is None and gt_frame:
        span = (min(gt_frame), max(gt_frame) + 1)
    scored_tracks = (
        [p for p in tracks if span[0] <= p.detection.frame_idx < span[1]] if span else []
    )
    # Historical reports counted IDs across the input, even beyond the visible label extent.
    tracks_for_ids = tracks if reviewed_frame_span is None else scored_tracks
    ids = sorted({p.track_id for p in tracks_for_ids})
    matrix = np.zeros((len(ids), len(labels)), dtype=int)
    id_to_row = {identity: i for i, identity in enumerate(ids)}
    for (identity, ball), n in counts.items():
        matrix[id_to_row[identity], ball] = n
    correct = 0
    if matrix.size:
        ii, jj = linear_sum_assignment(-matrix)
        correct = int(matrix[ii, jj].sum())
    targets = sum(len(track) for track in labels)
    n_predictions = len(scored_tracks)
    # Every spatial optimum includes the resolved pairs. The withheld matches
    # can contribute at most one additional true positive each under any ID map.
    upper = correct + ambiguous_matches
    denominator = targets + n_predictions
    idf1_bounds = [2 * n / denominator for n in (correct, upper)] if denominator else None
    return {
        "visible_targets": targets, "matched_targets": matched,
        "coverage": matched / targets if targets else None,
        "unmatched_predictions": n_predictions - matched, "predictions": n_predictions,
        "output_tracks": len(ids), "gt_id_changes": id_changes,
        "track_ball_switches": ball_switches, "reacquisitions_after_dead_gap": reacquisitions,
        "matched_segments": sum(segments.values()), "segments_per_ball": dict(segments),
        "gt_id_comparisons": gt_id_comparisons, "track_ball_comparisons": track_ball_comparisons,
        "identity_resolved_matches": matched - ambiguous_matches,
        "identity_ambiguous_matches": ambiguous_matches,
        "ambiguous_frames": ambiguous_frames,
        "id_true_positive": correct if not ambiguous_matches else None,
        "id_true_positive_bounds": [correct, upper],
        "idf1": idf1_bounds[0] if idf1_bounds and not ambiguous_matches else None,
        "idf1_bounds": idf1_bounds,
        "tolerance_px": tolerance_px, "dead_gap_s": dead_gap_s,
        "prediction_frame_span": list(span) if span is not None else None,
        "prediction_frame_span_basis": ("exhaustive_review" if reviewed_frame_span is not None
                                        else "visible_label_extent"),
    }
