"""Diagnose extraction and event gates with separately frozen pixel centers.

Diagnostic only: oracle coordinates never enter the runtime pipeline. Center
JSON has a ``centers`` list of Detection fields and an optional ``ball_id``
identifying each observed flight. Paths must include surrounding run context.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from juggletrack.analyze import AnalyzeConfig, _events_from_arcs, analyze_detections
from juggletrack.arcs.fit import fit_arc, points_array
from juggletrack.events.catches import landing_catches
from juggletrack.events.handline import estimate_hand_line
from juggletrack.pipeline.offline import load_detections_jsonl
from juggletrack.types import Detection, SessionResult


def summarize(session: SessionResult, start: float, end: float) -> dict:
    catches = landing_catches(session)
    return {
        "session": session.model_dump(),
        "landings": [c.model_dump() for c in catches],
        "window_landings": [c.model_dump() for c in catches if start <= c.t < end],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centers", type=Path, required=True)
    parser.add_argument("--detections", type=Path, action="append", default=[])
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.centers.read_text())["centers"]
    if not rows or args.start >= args.end:
        parser.error("centers must be nonempty and start must precede end")
    centers = [Detection(**{k: v for k, v in r.items() if k in Detection.model_fields})
               for r in rows]
    lo, hi = min(d.t for d in centers), max(d.t for d in centers)
    if args.start < lo or args.end > hi:
        parser.error("center observations must surround the scoring window")
    cfg = AnalyzeConfig()
    cloud = analyze_detections(centers)
    result = {"oracle_cloud": summarize(cloud, args.start, args.end)}
    if all("ball_id" in row for row in rows):
        arcs = []
        for flight in sorted({row["ball_id"] for row in rows}):
            members = [d for row, d in zip(rows, centers) if row["ball_id"] == flight]
            arcs.append(fit_arc(points_array(members)).model_copy(update={"id": len(arcs)}))
        identity = _events_from_arcs(arcs, hi, cfg)
        result["oracle_identity"] = summarize(identity, args.start, args.end)
    for path in args.detections:
        dets = load_detections_jsonl(path)
        baseline = analyze_detections(dets)
        substitution = analyze_detections([d for d in dets if not lo <= d.t <= hi] + centers)
        local_arcs = [a for a in substitution.arcs if lo <= a.t_start <= hi]
        local = _events_from_arcs(local_arcs, hi, cfg,
                                  hand_line_override=estimate_hand_line(local_arcs))
        result[str(path)] = {
            "baseline": summarize(baseline, args.start, args.end),
            "substitution": summarize(substitution, args.start, args.end),
            "substitution_local_event_tail": summarize(local, args.start, args.end),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
