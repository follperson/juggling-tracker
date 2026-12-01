"""Report within-flight detector gaps against the independent Meschke reference.

    uv run python scripts/flight_continuity.py /tmp/continuity.json --controls

No extractor, tracker or event thresholds run here. Predictions are on the
source frame clock. Missing labels break streaks and remain unjudged.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from flight_score import DEFAULT_ROOT, _overwrites_input, _sha256

from juggletrack.data.meschke_import import CITATION, _read_csv_rows, _trajectories_from_rows
from juggletrack.eval.benchmark import _implementation_sha256
from juggletrack.eval.flight_continuity import score_flight_continuity
from juggletrack.eval.flight_reference import flight_reference
from juggletrack.pipeline.offline import load_detections_jsonl
from juggletrack.video.reader import VideoReader


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path(DEFAULT_ROOT))
    parser.add_argument("--csv-dir", type=Path, default=Path("data/raw/meschke/csv"))
    parser.add_argument("--video-dir", type=Path, default=Path("data/raw/meschke/videos"))
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--tolerance-px", type=float, default=10.0)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    saved = sorted(args.root.glob("*/detections.jsonl"))
    inputs = [*saved, *args.csv_dir.glob("*.csv"), *args.video_dir.glob("*.MP4")]
    if _overwrites_input(args.out, inputs):
        parser.error("report would overwrite an input")
    report = {"meta": {
        "implementation_sha256": _implementation_sha256(),
        "script_sha256": _sha256(Path(__file__)), "citation": CITATION,
        "tolerance_px": args.tolerance_px,
    }, "clips": {}}
    for path in saved:
        clip = path.parent.name
        if args.only and not any(s in clip for s in args.only):
            continue
        csv = args.csv_dir / f"{clip}.csv"
        video = args.video_dir / f"{clip}.MP4"
        if not csv.exists() or not video.exists():
            continue
        with VideoReader(video) as reader:
            info = reader.info
        labels = _read_csv_rows(csv)
        if abs(len(labels) - info.frame_count) > 2:
            parser.error(f"{clip}: CSV and video frame counts differ by more than two")
        n_frames = min(len(labels), info.frame_count)
        tracks = _trajectories_from_rows(labels[:n_frames], fps=info.fps,
                                         width=info.width, height=info.height)
        reference = flight_reference(tracks)
        predictions = load_detections_jsonl(path)
        if any(not 0 <= d.frame_idx < info.frame_count for d in predictions):
            parser.error(f"{clip}: prediction frame outside video")
        predictions = [d for d in predictions if d.frame_idx < n_frames]

        def score(dets):
            return score_flight_continuity(reference, tracks, dets, width=info.width,
                                           height=info.height, fps=info.fps,
                                           frame_count=n_frames, tolerance_px=args.tolerance_px)

        row = {"detections_sha256": _sha256(path), "labels_sha256": _sha256(csv),
               "video_sha256": _sha256(video), "fps": info.fps,
               "width": info.width, "height": info.height, "frame_count": n_frames,
               "csv_frame_count": len(labels), "video_frame_count": info.frame_count,
               "sweep": reference.sweep, **score(predictions)}
        if args.controls:
            oracle = [d for track in tracks for d in track]
            # One contiguous gap per flight, selected from labels before matching.
            removed = {(f.ball, d.frame_idx) for f in reference.counted
                       for d in tracks[f.ball]
                       if abs(d.t - f.apex_t) <= 0.1 * (f.landing_t - f.launch_t)}
            thinned = [d for ball, track in enumerate(tracks) for d in track
                       if (ball, d.frame_idx) not in removed]
            row["controls"] = {
                "label_centers": score(oracle), "apex_gap": score(thinned),
                "duplicated_labels": score(oracle + oracle), "empty": score([]),
            }
        report["clips"][clip] = row
        print(f"{clip}: trusted={reference.trusted} flights={row['flights']} "
              f"centers={row['matched_frames']}/{row['visible_frames']} "
              f"longest_miss={row['longest_miss_s']:.3f}s", flush=True)
    if not report["clips"]:
        print("no selected labelled clip with detections", file=sys.stderr)
        return 2
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
