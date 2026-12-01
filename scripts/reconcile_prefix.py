"""Offline observation-time replay of an experimental anchored catch prefix.

Run with --primary baseline.jsonl --combined augmented.jsonl --frames frames.json
--out report.json. The combined stream must contain every primary row unchanged.
The receipt's frames supply frame_idx/t, including frames with no detections.
Future-looking proposal generation is deliberately NOT presented as live time.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from juggletrack.cli import _atomic_report, _check_report_output
from juggletrack.pipeline.anchored_prefix import _propose_anchored_prefix
from juggletrack.pipeline.prefix_review import apply_prefix_review
from juggletrack.pipeline.offline import load_detections_jsonl
from juggletrack.pipeline.source_binding import sha256_file


def reconcile(primary_path, combined_path, frames_path):
    primary = load_detections_jsonl(primary_path)
    combined = load_detections_jsonl(combined_path)
    remaining = Counter(d.model_dump_json() for d in primary)
    extra = []
    for detection in combined:
        key = detection.model_dump_json()
        if remaining[key]:
            remaining[key] -= 1
        else:
            extra.append(detection)
    if any(remaining.values()):
        raise ValueError("combined input must preserve every primary detection unchanged")
    frames = json.loads(frames_path.read_text())["frames"]
    report = _propose_anchored_prefix(primary, extra, [(r["frame_idx"], r["t"]) for r in frames])
    report["inputs"] = {
        name: dict(path=str(path.resolve()), sha256=sha256_file(path)) for name, path in
        (("primary", primary_path), ("combined", combined_path), ("frames", frames_path))
    }
    return apply_prefix_review(report, {key: value["sha256"] for key, value in report["inputs"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "combined", "frames", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    _check_report_output(args.out, [args.primary, args.combined, args.frames])
    report = reconcile(args.primary, args.combined, args.frames)
    with _atomic_report(args.out) as output:
        output.write_text(json.dumps(report, indent=2)+"\n")
    print(f"{report['catches_total']} catches ({report['supplemental_catches_total']} reviewed additions, {len(report['prefix_candidates'])} candidates)")
