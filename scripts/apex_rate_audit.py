"""Trace observed-apex recovery and its repeated co-observation requirement.

This is a component diagnostic, not a live counter. It decodes source pixels
with explicitly enrolled profiles, then reports fragments, apex proposals and
local physical groups for each requested linker distance. Run the actual live
command separately to measure confirmed catches and tentative cues.

    uv run python scripts/apex_rate_audit.py source.mp4 \
        --profile ball.json --link-distance .08 --link-distance .10 \
        --out /private/experiment/apex-audit.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from juggletrack.analyze import AnalyzeConfig
from juggletrack.arcs.extract import _link_fragments, assign_detections, filter_static_detections
from juggletrack.arcs.fit import points_array
from juggletrack.arcs.local_cascade import recover_local_flights
from juggletrack.arcs.recover import _apexes, _grow, propose_apex_flights
from juggletrack.detect.registered import BallProfile, registered_proposals
from juggletrack.eval.benchmark import _implementation_sha256
from juggletrack.pipeline.live_color import _overlapping_airborne_props
from juggletrack.video.reader import VideoReader


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _pairs(points, arcs, hand, tolerance):
    """Record the source frames behind the live distinct-prop gate, without widening it."""
    airborne = [p for p in points if p.y < hand - tolerance]
    ids = assign_detections(airborne, arcs, resid_tol=tolerance, time_margin=0.)
    frames = defaultdict(list)
    for point, arc_id in zip(airborne, ids):
        if arc_id >= 0:
            frames[point.frame_idx].append((arc_id, point))
    pairs = defaultdict(set)
    for frame, observations in frames.items():
        for (a, p), (b, q) in combinations(observations, 2):
            if a == b or (abs(p.x - q.x) <= max(2 * tolerance, (p.w + q.w) / 2)
                          and abs(p.y - q.y) <= max(2 * tolerance, (p.h + q.h) / 2)):
                continue
            pairs[tuple(sorted((a, b)))].add(frame)
    return [{"flight_indices": list(pair), "source_frames": sorted(frames)}
            for pair, frames in sorted(pairs.items())]


def audit(points, distance, cfg):
    kept = filter_static_detections(points, cell=cfg.static_cell,
                                    max_span_s=cfg.static_max_span_s)
    arr = points_array(kept)
    if len(arr):
        arr = arr[np.lexsort((arr[:, 3], arr[:, 2], arr[:, 1], arr[:, 0]))]
    fragments = []
    for indices in _link_fragments(arr, cfg.link_max_dt, distance):
        rows = arr[indices]
        apexes = _apexes(rows[:, 2], 2 * cfg.resid_tol)
        fragments.append({
            "observed_txy": rows[:, :3].tolist(),
            "turns": [{"row_index": i, "grown_fit": fitted.model_dump() if fitted else None}
                      for i in apexes for fitted in [_grow(rows, i, cfg.resid_tol)]],
        })
    options = dict(resid_tol=cfg.resid_tol, link_max_dt=cfg.link_max_dt,
                   link_max_dist=distance, static_cell=cfg.static_cell,
                   static_max_span_s=cfg.static_max_span_s)
    proposals = propose_apex_flights(points, **options)
    groups = recover_local_flights(points, **options, min_points=cfg.min_points,
                                  min_duration=cfg.min_duration, g_range=cfg.g_range)
    physical = []
    for group in groups:
        arcs = [arc.model_copy(update={"id": i}) for i, arc in enumerate(group.arcs)]
        physical.append({
            "hand_line": group.hand_line,
            "arcs": [a.model_dump() for a in arcs],
            "distinct_airborne_pairs": _pairs(points, arcs, group.hand_line, cfg.resid_tol),
            "passes_live_co_observation": _overlapping_airborne_props(
                arcs, points, group.hand_line, cfg.resid_tol),
        })
    return {"link_distance": distance, "fragments": fragments,
            "apex_proposals": [a.model_dump() for a in proposals], "physical_groups": physical}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--profile", type=Path, action="append", required=True)
    parser.add_argument("--link-distance", type=float, action="append")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    distances = args.link_distance or [AnalyzeConfig().link_max_dist]
    if any(not np.isfinite(d) or d <= 0 for d in distances):
        parser.error("link distances must be finite and positive")
    inputs = [args.video, *args.profile]
    if any(not p.is_file() for p in inputs):
        parser.error("video and profiles must be readable files")
    if any(args.out.resolve() == p.resolve()
           or (args.out.exists() and args.out.samefile(p)) for p in inputs):
        parser.error("output must not overwrite the video or a profile")
    profiles = [BallProfile.model_validate_json(p.read_bytes()) for p in args.profile]
    with VideoReader(args.video) as reader:
        points = list(registered_proposals(reader.frames(), profiles, profile_merge_fraction=.75))
    cfg = AnalyzeConfig()
    report = {
        "scope": "component_diagnostic_not_live_catch_counts",
        "implementation_sha256": _implementation_sha256(),
        "audit_script_sha256": _sha256(Path(__file__)),
        "source": str(args.video.resolve()),
        "source_sha256": _sha256(args.video),
        "profiles": [{"path": str(p.resolve()),
                      "sha256": _sha256(p)} for p in args.profile],
        "config": cfg.model_dump(), "video_info": reader.info.model_dump(),
        "decoded_span": reader.decoded_span.metadata() if reader.decoded_span else None,
        "proposal_points": len(points),
        "experiments": [audit(points, distance, cfg) for distance in distances],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for row in report["experiments"]:
        groups = row["physical_groups"]
        print(f"distance={row['link_distance']:g}: {len(row['apex_proposals'])} apex fits; "
              f"group sizes={[len(g['arcs']) for g in groups]}; "
              f"co-observation={[g['passes_live_co_observation'] for g in groups]}")


if __name__ == "__main__":
    main()
