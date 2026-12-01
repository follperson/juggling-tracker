"""Export opt-in detection identities for review, separately from catch counting.

    uv run python scripts/export_tracks.py detections.jsonl tracks.json
"""
import argparse
from pathlib import Path

from juggletrack.tracking.export import export_tracks

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("detections", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--method", choices=("motion", "nearest"), default="motion")
parser.add_argument("--max-gap-s", type=float, default=.2)
parser.add_argument("--max-distance", type=float, default=.08)
args = parser.parse_args()
try:
    count = export_tracks(args.detections, args.out, method=args.method,
                          max_gap_s=args.max_gap_s, max_distance=args.max_distance)
except (OSError, ValueError) as exc:
    parser.error(str(exc))
print(f"Exported {count} observed points to {args.out}")
