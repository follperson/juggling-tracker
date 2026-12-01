"""Optional first-contact estimates from observed changes in a counted ball's motion.

Counts and original crossing events are inputs, never rewritten here. A fit can
locate a ballistic-to-hand change point without a fixed timing correction, but
it cannot prove physical contact. Missing/ambiguous/unchanged paths abstain.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import minimize_scalar

from juggletrack.detect.cluster import cluster_detections
from juggletrack.events.catches import landing_catches
from juggletrack.tracking.offline import associate_detections
from juggletrack.types import Arc, CatchEvent, Detection, SessionResult, TimedCatch, run_hand_line


@dataclass(frozen=True)
class ContactMotionConfig:
    max_track_gap_s: float = .2
    max_track_distance: float = .08
    cluster_distance: float = .012
    minimum_pre_samples: int = 6
    minimum_post_samples: int = 4
    minimum_post_span_half_fraction: float = .2
    minimum_improvement: float = .6
    maximum_interval_half_fraction: float = .15


class ContactEstimate(BaseModel):
    arc_id: int
    crossing_t: float
    crossing_x: float
    t: float | None = None
    x: float | None = None
    frame_idx: int | None = None
    observed_t: float | None = None
    interval_start_t: float | None = None
    interval_end_t: float | None = None
    source_before_frame: int | None = None
    source_after_frame: int | None = None
    track_id: int | None = None
    confidence: Literal["supported", "abstained"] = "abstained"
    reason: str
    method: str = "ballistic_hand_change_point"
    evidence: dict[str, float | int | str] = Field(default_factory=dict)


def _piecewise_fit(u, xy, tau, weights):
    hinge = np.maximum(u - tau, 0)
    y_design = np.column_stack((np.ones(len(u)), u, u**2, hinge, hinge**2))
    x_design = np.column_stack((np.ones(len(u)), u, hinge, hinge**2))
    y_fit = np.linalg.lstsq(y_design * weights[:, None], xy[:, 1] * weights, rcond=None)[0]
    x_fit = np.linalg.lstsq(x_design * weights[:, None], xy[:, 0] * weights, rcond=None)[0]
    residual = np.column_stack((x_design @ x_fit, y_design @ y_fit)) - xy
    cost = float(np.sum((residual * weights[:, None])**2))
    return cost, x_fit, y_fit


def estimate_contact_from_track(
    arc: Arc, crossing: CatchEvent, track: list[Detection], *,
    config: ContactMotionConfig | None = None, track_id: int | None = None,
) -> ContactEstimate:
    """Infer one change point; ``x`` is the nearest actually observed center.

    ``observed_t``/``frame_idx`` identify that center; interval and adjacent
    source frames expose temporal resolution. Confidence is a support category,
    not a calibrated probability. No estimate is returned when motion evidence
    cannot separate a reception from continued flight or a missing observation.
    """
    cfg = config or ContactMotionConfig()
    base = dict(arc_id=arc.id, crossing_t=crossing.t, crossing_x=crossing.x, track_id=track_id)

    def abstain(reason, **evidence):
        return ContactEstimate(**base, reason=reason, evidence=evidence)

    if not arc.t_start < arc.apex_t() < arc.t_end or arc.ay <= 0:
        return abstain("unwitnessed_free_flight")
    half = max(crossing.t - arc.apex_t(), .5 * arc.duration())
    if half <= 0:
        return abstain("invalid_flight_duration")
    height = arc.ay * half**2
    points = sorted((d for d in track
                     if arc.apex_t() + .1 * half <= d.t <= arc.t_end + .5 * half),
                    key=lambda d: d.t)
    if len(points) < cfg.minimum_pre_samples + cfg.minimum_post_samples:
        return abstain("insufficient_observed_context", samples=len(points))
    ts = np.asarray([d.t for d in points])
    if (not np.all(np.isfinite(ts)) or np.any(np.diff(ts) <= 0)
            or any(not all(np.isfinite(v) for v in (d.x, d.y, d.confidence))
                   for d in points)):
        return abstain("invalid_observed_path")
    xy = np.asarray([(d.x, d.y) for d in points])
    u = (ts - arc.apex_t()) / half
    weights = np.sqrt(np.clip([d.confidence for d in points], .05, 1))
    candidates = np.asarray([(u[i] + u[i + 1]) / 2
                             for i in range(cfg.minimum_pre_samples - 1,
                                            len(u) - cfg.minimum_post_samples)
                             if .3 <= (u[i] + u[i + 1]) / 2
                             <= (arc.t_end + .25 * half - arc.apex_t()) / half])
    if not len(candidates):
        return abstain("insufficient_pre_post_support")
    fits = [_piecewise_fit(u, xy, tau, weights) for tau in candidates]
    best = min(range(len(fits)), key=lambda i: fits[i][0])
    tau = float(candidates[best])
    low = candidates[max(0, best - 1)]
    high = candidates[min(len(candidates) - 1, best + 1)]
    if low < high:
        refined = minimize_scalar(lambda t: _piecewise_fit(u, xy, t, weights)[0],
                                  bounds=(low, high), method="bounded")
        if refined.success:
            tau = float(refined.x)
    cost, x_fit, y_fit = _piecewise_fit(u, xy, tau, weights)
    # An unchanged ballistic descent is the null, including an uncaught ball.
    y_null = np.column_stack((np.ones(len(u)), u, u**2))
    x_null = np.column_stack((np.ones(len(u)), u))
    null_cost = 0.
    for design, observed in ((x_null, xy[:, 0]), (y_null, xy[:, 1])):
        coefficients = np.linalg.lstsq(design * weights[:, None], observed * weights,
                                      rcond=None)[0]
        null_cost += float(np.sum(((design @ coefficients - observed) * weights)**2))
    improvement = 1 - cost / null_cost if null_cost > 0 else 0.
    pre_g = float(y_fit[2] / half**2)
    free_v = float((y_fit[1] + 2 * y_fit[2] * tau) / half)
    post_dt = min(.25, float(u[-1] - tau))
    velocity_change = float((y_fit[3] + 2 * y_fit[4] * post_dt) / half)
    slowdown = -velocity_change / free_v if free_v > 0 else 0.
    evidence = dict(samples=len(points), pre_samples=int(np.sum(u <= tau)),
                    post_samples=int(np.sum(u > tau)), improvement=float(improvement),
                    residual_rmse=float(np.sqrt(cost / (2 * len(u)))),
                    free_curvature=pre_g, reference_curvature=arc.ay,
                    slowdown_fraction=slowdown)
    if u[-1] - tau < cfg.minimum_post_span_half_fraction:
        return abstain("insufficient_post_change_duration", **evidence)
    if improvement < cfg.minimum_improvement:
        return abstain("no_supported_motion_change", **evidence)
    if not .5 * arc.ay <= pre_g <= 1.5 * arc.ay or free_v <= 0:
        return abstain("inconsistent_free_flight", **evidence)
    if slowdown < .2:
        return abstain("no_supported_vertical_slowdown", **evidence)
    if evidence["residual_rmse"] > max(.025 * height, 4 * arc.rmse):
        return abstain("poor_piecewise_fit", **evidence)
    estimated_t = arc.apex_t() + tau * half
    before = int(np.searchsorted(ts, estimated_t) - 1)
    after = before + 1
    if before < 0 or after >= len(points):
        return abstain("unbracketed_change", **evidence)
    # Profile support is deliberately a heuristic interval, not a confidence
    # probability. Broad/flat profiles and holes around contact abstain.
    noise = max(cost / max(1, 2 * len(u) - 9), (.002 * height)**2)
    supported = [float(t) for t, fit in zip(candidates, fits) if fit[0] <= cost + 3 * noise]
    interval_lo = min([tau, *supported]) * half + arc.apex_t()
    interval_hi = max([tau, *supported]) * half + arc.apex_t()
    interval_lo = min(interval_lo, float(ts[before]))
    interval_hi = max(interval_hi, float(ts[after]))
    evidence["support_interval_s"] = interval_hi - interval_lo
    frame_gap = points[after].frame_idx - points[before].frame_idx
    if frame_gap <= 0:
        return abstain("invalid_source_frame_order", **evidence)
    evidence["source_period_s"] = float(ts[after] - ts[before]) / frame_gap
    if (interval_hi - interval_lo > cfg.maximum_interval_half_fraction * half
            or ts[after] - ts[before] > .12 * half):
        return abstain("ambiguous_or_gapped_change", **evidence)
    nearest = min((before, after), key=lambda i: abs(ts[i] - estimated_t))
    return ContactEstimate(
        **base, t=estimated_t, x=points[nearest].x, frame_idx=points[nearest].frame_idx,
        observed_t=points[nearest].t, interval_start_t=interval_lo, interval_end_t=interval_hi,
        source_before_frame=points[before].frame_idx, source_after_frame=points[after].frame_idx,
        confidence="supported", reason="observed_ballistic_to_slower_hand_motion", evidence=evidence,
    )


def estimate_catch_contacts(
    detections: list[Detection], session: SessionResult, *,
    config: ContactMotionConfig | None = None, already_clustered: bool = False,
) -> dict[int, ContactEstimate]:
    """Return an estimate or explicit abstention for every existing counted arc ID."""
    cfg = config or ContactMotionConfig()
    catches = landing_catches(session)
    if not catches:
        return {}
    by_id = {a.id: a for a in session.arcs}
    paths = defaultdict(list)
    try:
        associated = associate_detections(
            detections if already_clustered else cluster_detections(detections, merge_dist=cfg.cluster_distance),
            max_gap_s=cfg.max_track_gap_s, max_distance=cfg.max_track_distance)
    except ValueError:
        return {c.arc_id: ContactEstimate(arc_id=c.arc_id, crossing_t=c.t, crossing_x=c.x,
                                         reason="unusable_source_tracks") for c in catches}
    for point in associated:
        paths[point.track_id].append(point.detection)
    for track in paths.values():
        track.sort(key=lambda d: (d.t, d.frame_idx))
    path_times = {key: [d.t for d in track] for key, track in paths.items()}
    results = {}
    for crossing in catches:
        arc = by_id[crossing.arc_id]
        gate = max(4 * arc.rmse, .01)
        choices = []
        for identity, track in paths.items():
            times = path_times[identity]
            local = track[bisect_left(times, arc.t_start):bisect_right(times, arc.t_end)]
            on_arc = [d for d in local
                      if np.hypot(d.x - arc.x_at(d.t), d.y - arc.y_at(d.t)) <= gate]
            if (len(on_arc) >= cfg.minimum_pre_samples
                    and on_arc[0].t <= arc.apex_t() < on_arc[-1].t):
                choices.append((len(on_arc), identity))
        choices.sort(key=lambda row: (-row[0], row[1]))
        if not choices or len(choices) > 1 and choices[1][0] >= .8 * choices[0][0]:
            results[arc.id] = ContactEstimate(arc_id=arc.id, crossing_t=crossing.t,
                                              crossing_x=crossing.x, reason="ambiguous_ball_path")
            continue
        _, identity = choices[0]
        half = max(crossing.t - arc.apex_t(), .5 * arc.duration())
        times = path_times[identity]
        track = paths[identity][bisect_left(times, arc.apex_t()):
                                bisect_right(times, arc.t_end + .5 * half)]
        results[arc.id] = estimate_contact_from_track(arc, crossing, track,
                                                     config=cfg, track_id=identity)
    return results


def timed_catches(detections: list[Detection], session: SessionResult) -> list[TimedCatch]:
    """Estimate replay times for existing counts from the already-clustered centers."""
    events = []
    arcs = {arc.id: arc for arc in session.arcs}
    hand_lines = {i: run_hand_line(run, session.hand_line_y)
                  for run in session.runs for i in run.arc_ids}
    for e in estimate_catch_contacts(detections, session, already_clustered=True).values():
        # This estimator can advance a projected catch when the free-flight
        # descent already broke down. It cannot independently certify a later
        # catch, or pinpoint a transition spanning several source samples.
        period = float(e.evidence.get("source_period_s", 0.))
        width = float(e.evidence.get("support_interval_s", 0.))
        arc = arcs[e.arc_id]
        # A kink nearer the apex than the hand line is insufficient evidence
        # of a catch without a separately observed receiving hand.
        receiving_half = (arc.apex_y() + hand_lines[arc.id]) / 2
        motion = (e.t is not None and e.x is not None and e.t < e.crossing_t
                  and arc.y_at(e.t) >= receiving_half
                  and period > 0 and width <= 3 * period + 1e-9)
        interval = ((e.interval_start_t, e.interval_end_t)
                    if e.interval_start_t is not None and e.interval_end_t is not None else None)
        events.append(TimedCatch(
            arc_id=e.arc_id, t=e.t if motion else e.crossing_t,
            x=e.x if motion else e.crossing_x, crossing_t=e.crossing_t, crossing_x=e.crossing_x,
            timing_source="ball_motion" if motion else "hand_line",
            frame_idx=e.frame_idx if motion else None, motion_interval_s=interval if motion else None,
        ))
    return sorted(events, key=lambda event: (event.t, event.arc_id))
