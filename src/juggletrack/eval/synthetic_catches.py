"""Associate counted fits with the physical flights in a generated scene."""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from juggletrack.events.catches import reported_catches
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.sim import CascadeParams, scheduled_flight
from juggletrack.types import Arc, SessionResult


class _Camera(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    frames: int = Field(gt=0)
    fps: float = Field(gt=0)


class _Events(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    throw_times: list[float]
    catch_times: list[float]
    missed_catch_t: float | None
    floor_impact_t: float | None = None


class _Scene(BaseModel):
    schema_version: Literal[1]
    synthetic: Literal[True]
    mode: Literal["cascade", "drop", "drop-continue", "held", "negative"]
    config: _Camera
    events: _Events
    physics: CascadeParams | None
    video_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


def _script(scene):
    cfg, events, p = scene.config, scene.events, scene.physics
    end = (cfg.frames - 1) / cfg.fps
    if scene.mode in {"held", "negative"}:
        if p is not None or events.throw_times or events.catch_times or events.missed_catch_t is not None:
            raise ValueError("nonflight scene contains a flight schedule")
        return []
    if (p is None or not all(math.isfinite(v) for v in p.model_dump().values())
            or p.n_balls < 1 or min(p.flight_s, p.g, p.hand_sep) <= 0):
        raise ValueError("invalid scripted flight physics")
    launches = events.throw_times
    has_drop = scene.mode in {"drop", "drop-continue"}
    if (launches != sorted(set(launches)) or any(t < 0 or t > end for t in launches)
            or has_drop != (events.missed_catch_t is not None)):
        raise ValueError("invalid scripted launch or missed-catch schedule")
    flights = []
    catches = []
    missed_ball = None
    continued = scene.mode == "drop-continue"
    if continued and (p.n_balls != 3 or not 0 < p.dwell_s < p.period_s):
        raise ValueError("invalid continued-drop cadence")
    beat = 0
    for launch in launches:
        if continued:
            if beat % p.n_balls + 1 == missed_ball:
                beat += 1
            if not math.isclose(launch, launches[0] + beat * p.period_s, rel_tol=0, abs_tol=1e-8):
                raise ValueError("continued-drop launches disagree with the surviving props' beats")
        landing = launch + p.flight_s
        missed = events.missed_catch_t is not None and math.isclose(landing, events.missed_catch_t, abs_tol=1e-9)
        outcome = "partial" if landing > end else "miss" if missed else "catch"
        if outcome == "catch":
            catches.append(landing)
        flight = scheduled_flight(p, beat, launch, caught=not missed)
        flights.append((flight, outcome))
        if missed:
            missed_ball = flight.ball_id
        beat += 1
    if continued and not any(f.t0 > events.missed_catch_t and outcome == "catch" for f, outcome in flights):
        raise ValueError("continued-drop scene needs a completed flight launched after the miss")
    if (len(catches) != len(events.catch_times)
            or any(abs(a-b) > 1e-8 for a, b in zip(catches, events.catch_times))
            or (has_drop and sum(outcome == "miss" for _, outcome in flights) != 1)):
        raise ValueError("scripted receptions disagree with the saved physical schedule")
    return flights


def _fit_candidates(arc: Arc, scene: _Scene, flights, tolerance_px, min_frames, *, include_fall=False):
    cfg = scene.config
    if (not all(math.isfinite(v) for v in (arc.t_start, arc.t_end, arc.bx, arc.cx,
                                           arc.ay, arc.by, arc.cy)) or arc.t_end < arc.t_start):
        raise ValueError("invalid fitted arc")
    first = max(0, math.ceil(arc.t_start * cfg.fps - 1e-8))
    last = min(cfg.frames - 1, math.floor(arc.t_end * cfg.fps + 1e-8))
    n = max(0, last - first + 1)
    candidates = []
    for i, (flight, outcome) in enumerate(flights):
        end = flight.t0 + flight.dur
        if include_fall and outcome == "miss" and scene.events.floor_impact_t is not None:
            end = scene.events.floor_impact_t
        lo = max(first, math.ceil(flight.t0 * cfg.fps - 1e-8))
        hi = min(last, math.floor(end * cfg.fps + 1e-8))
        common = hi - lo + 1
        if common < min_frames or 2 * common <= n:
            continue
        errors = []
        for j in range(lo, hi + 1):
            t = j / cfg.fps
            x, y = flight.pos(t, scene.physics)
            errors.append(math.hypot(cfg.width * (arc.x_at(t) - x), cfg.height * (arc.y_at(t) - y)))
        err = median(errors)
        if err <= tolerance_px:
            candidates.append(dict(throw_idx=i, frames=common, median_error_px=err))
    return n, candidates


def _score_drops(session, by_id, scene, flights, tolerance_px, min_frames):
    missed = scene.events.missed_catch_t
    impact = scene.events.floor_impact_t
    if impact is not None:
        fall = next((flight for flight, outcome in flights if outcome == "miss"), None)
        if (fall is None or impact <= missed
                or not math.isclose(fall.pos(impact, scene.physics)[1], scene.physics.floor_y, abs_tol=1e-7)):
            raise ValueError("floor impact disagrees with the scripted miss")

    rows = []
    for drop in session.drops:
        if not math.isfinite(drop.t):
            raise ValueError("invalid drop clock")
        row = dict(arc_id=drop.arc_id, reported_t=drop.t, status="unsupported", candidates=[], fit_frames=0)
        rows.append(row)
        if drop.arc_id is None:  # Legacy reports may lack a fitted identity.
            continue
        if drop.arc_id not in by_id:
            raise ValueError("drop references a missing fitted arc")
        n, candidates = _fit_candidates(by_id[drop.arc_id], scene, flights, tolerance_px, min_frames,
                                       include_fall=True)
        row.update(fit_frames=n, candidates=candidates)
        if len(candidates) > 1:
            row["status"] = "ambiguous"
        elif candidates:
            i = candidates[0]["throw_idx"]
            outcome = flights[i][1]
            row.update(throw_idx=i, status={"miss": "missed_flight", "catch": "retained_flight",
                                            "partial": "unfinished_flight"}[outcome])
            if outcome == "miss":
                row.update(miss_time_error_s=drop.t-missed,
                           floor_time_error_s=None if impact is None else drop.t-impact)
    matched = sorted((r for r in rows if r["status"] == "missed_flight"),
                     key=lambda r: (r["candidates"][0]["median_error_px"], abs(r["miss_time_error_s"]), r["arc_id"]))
    for extra in matched[1:]:
        extra["status"] = "duplicate"
    return dict(expected=int(missed is not None), matched=int(bool(matched)), reported=len(rows),
                missed_catch_t=missed, floor_impact_t=impact,
                launches_after_miss=sum(t > missed for t in scene.events.throw_times) if missed is not None else 0,
                surviving_receptions=sum(t > missed for t in scene.events.catch_times) if missed is not None else 0,
                reports=rows)


class _Confirmation(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, strict=True)
    estimated_event_t: float = Field(ge=0)
    frame_idx: int = Field(ge=0)
    state_t: float = Field(ge=0)
    phase: Literal["feed", "finalize"]
    source_pts_s: float | None = None
    evidence_source: str | None = None
    clock_mode: Literal["file_pts"]
    fit: Arc


class _CatchLedger(BaseModel):
    model_config = ConfigDict(strict=True)
    schema_version: Literal[1]
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    confirmations: list[_Confirmation]


class _LiveSession(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, strict=True)
    catches_total: int = Field(ge=0)
    t: float = Field(ge=0)
    catch_events: _CatchLedger


def _live_fits(live, scene, video):
    from juggletrack.data.review import _source_frame_pts

    # The generator uses one physical sample per frame on a uniform clock.
    # Reject mismatched media clocks before crediting a time or flight identity.
    pts = _source_frame_pts(video)
    if len(pts) != scene.config.frames or any(
            abs(t - pts[0] - i/scene.config.fps) > 1e-4 for i, t in enumerate(pts)):
        raise ValueError("native frame times differ from the scripted scene")
    if len(live.catch_events.confirmations) != live.catches_total:
        raise ValueError("incomplete live catch ledger")
    if min(abs(t - pts[0] - live.t) for t in pts) > 1e-5:
        raise ValueError("final live state time is outside the recorded frame clock")
    previous = -1
    for order, c in enumerate(live.catch_events.confirmations, 1):
        if (not previous <= c.frame_idx < len(pts) or abs(pts[c.frame_idx] - pts[0] - c.state_t) > 1e-5
                or (c.source_pts_s is not None and abs(c.source_pts_s - pts[c.frame_idx]) > 1e-5)
                or c.fit.n_points < 1 or not math.isfinite(c.fit.rmse) or c.fit.rmse < 0
                or c.state_t > live.t + 1e-5 or not 0 <= c.fit.t_start <= c.fit.t_end <= c.state_t + 1e-5
                or (c.phase == "finalize" and abs(c.state_t - live.t) > 1e-5)):
            raise ValueError("live confirmation disagrees with its source frame or fit span")
        previous = c.frame_idx
        yield c.fit, dict(reported_t=c.estimated_event_t, confirmation_index=order,
                          issue_t=c.state_t, issue_frame=c.frame_idx, phase=c.phase,
                          evidence_source=c.evidence_source or "primary")


def _offline_fits(session, by_id):
    for event in reported_catches(session):
        if not all(math.isfinite(v) for v in (event.t, event.crossing_t)):
            raise ValueError("invalid catch clock")
        yield by_id[event.arc_id], dict(reported_t=event.t, geometric_t=event.crossing_t)


def _score_fits(scene, flights, fits, tolerance_px, min_frames):
    refs = [dict(throw_idx=i, ball_id=f.ball_id, launch_t=f.t0,
                 reception_plane_t=f.t0 + f.dur, outcome=outcome) for i, (f, outcome) in enumerate(flights)]
    rows = []
    by_catch = defaultdict(list)
    for arc, fields in fits:
        n, candidates = _fit_candidates(arc, scene, flights, tolerance_px, min_frames)
        row = dict(arc_id=arc.id, **fields, fit_frames=n, candidates=candidates,
                   status="unsupported" if not candidates else "ambiguous")
        if len(candidates) == 1:
            i = candidates[0]["throw_idx"]
            ref = refs[i]
            row.update(throw_idx=i, status=ref["outcome"], reported_error_s=row["reported_t"]-ref["reception_plane_t"])
            if "geometric_t" in row:
                row["geometric_error_s"] = row["geometric_t"] - ref["reception_plane_t"]
            if "issue_t" in row:
                row["issue_delay_s"] = row["issue_t"] - ref["reception_plane_t"]
            if ref["outcome"] == "catch":
                by_catch[i].append(row)
        rows.append(row)
    for group in by_catch.values():
        ranked = sorted(group, key=lambda row: (row["candidates"][0]["median_error_px"], row["arc_id"]))
        for extra in ranked[1:]:
            extra["status"] = "duplicate"
    missing = [ref["throw_idx"] for ref in refs if ref["outcome"] == "catch" and ref["throw_idx"] not in by_catch]
    counts = {key: sum(row["status"] == key for row in rows)
              for key in ("catch", "duplicate", "miss", "partial", "ambiguous", "unsupported")}
    return dict(expected_receptions=len(by_catch)+len(missing), reported=len(rows), counts=counts,
                missed_throw_indices=missing, flights=refs, reports=rows)


def score_synthetic_catches(manifest: Path, analysis: Path, *, tolerance_px: float,
                            min_frames: int = 6) -> dict:
    """Compare counted fits to scripted flights, including occluded physical positions."""
    if not math.isfinite(tolerance_px) or tolerance_px <= 0 or type(min_frames) is not int or min_frames < 1:
        raise ValueError("require positive finite tolerance and positive integer min_frames")
    raw_manifest, raw_analysis = manifest.read_bytes(), analysis.read_bytes()
    scene = _Scene.model_validate_json(raw_manifest)
    flights = _script(scene)
    video = manifest.parent / "scene.mp4"
    digest = sha256_file(video) if video.is_file() else None
    if scene.video_sha256 and digest and scene.video_sha256 != digest:
        raise ValueError("rendered video differs from the scene manifest digest")
    expected_digest = scene.video_sha256 or digest
    payload = json.loads(raw_analysis)
    if not isinstance(payload, dict):
        raise ValueError("analysis or live session must be a JSON object")
    if "catches_total" in payload or "catch_events" in payload:
        if "catch_events" not in payload:
            raise ValueError("record the live session with --catch-events")
        live = _LiveSession.model_validate(payload)
        if not digest or live.catch_events.source_sha256 != digest:
            raise ValueError("live evaluation needs the matching rendered scene.mp4")
        fits = _live_fits(live, scene, video)
        binding = "scene_video_live_ledger_digest_match"
        details = dict(metric="scripted_live_catch_identity", last_processed_t=live.t,
                       evaluation_scope="whole_scene", input_mode="recorded_live_confirmations")
    else:
        session = SessionResult.model_validate(payload)
        cfg = scene.config
        for k, value in (("width", cfg.width), ("height", cfg.height), ("frame_count", cfg.frames)):
            if k in session.meta and session.meta[k] != value:
                raise ValueError(f"analysis {k} differs from scripted scene")
        if "fps" in session.meta and not math.isclose(float(session.meta["fps"]), cfg.fps, abs_tol=.001):
            raise ValueError("analysis fps differs from scripted scene")
        declared = [session.meta[k] for k in ("source_sha256", "detector_source_sha256") if k in session.meta]
        if any(v != expected_digest for v in declared):
            raise ValueError("analysis source digest does not match the scene video")
        binding = "unbound"
        if declared:
            binding = "manifest_analysis_digest_match" if scene.video_sha256 else "sibling_video_analysis_digest_match"
        by_id = {a.id: a for a in session.arcs}
        if (len(by_id) != len(session.arcs)
                or any(not set(run.arc_ids) <= by_id.keys() for run in session.runs)):
            raise ValueError("invalid analysis arc IDs")
        fits = _offline_fits(session, by_id)
        details = dict(metric="scripted_catch_identity",
                       drops=_score_drops(session, by_id, scene, flights, tolerance_px, min_frames))
    return dict(**details, scene_mode=scene.mode, min_frames=min_frames, tolerance_px=tolerance_px,
                source_binding=binding, input_sha256=dict(manifest=hashlib.sha256(raw_manifest).hexdigest(),
                analysis=hashlib.sha256(raw_analysis).hexdigest(), video=digest),
                **_score_fits(scene, flights, fits, tolerance_px, min_frames))
