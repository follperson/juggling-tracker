"""Compare motion and fixed-position association against per-ball Meschke labels."""
import argparse
import hashlib
import json
from pathlib import Path

from juggletrack.data.meschke_import import CITATION, _read_csv_rows, _trajectories_from_rows
from juggletrack.eval.benchmark import _implementation_sha256
from juggletrack.eval.track_identity import score_track_identity
from juggletrack.pipeline.offline import load_detections_jsonl
from juggletrack.tracking.offline import associate_detections
from juggletrack.video.reader import VideoReader

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path)
parser.add_argument("--root", type=Path, default=Path("outputs/meschke-val/post-hardening-2b"))
parser.add_argument("--csv-dir", type=Path, default=Path("data/raw/meschke/csv"))
parser.add_argument("--video-dir", type=Path, default=Path("data/raw/meschke/videos"))
parser.add_argument("--only", action="append", default=[])
parser.add_argument("--max-gap-s", type=float, default=.2)
parser.add_argument("--max-distance", type=float, default=.08)
parser.add_argument("--tolerance-px", type=float, default=10)
parser.add_argument("--exhaustive-labels", action="store_true",
                    help=("include reviewed empty frames in every selected clip. Use only when all visible "
                          "balls have been labeled. An all-zero CSV row can contain visible balls."))
args = parser.parse_args()
if args.out.exists():
    parser.error("output must be a new file")
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()  # noqa: E731
report = {"meta": {"implementation_sha256": _implementation_sha256(), "citation": CITATION,
                   "script_sha256": sha(Path(__file__)), "max_gap_s": args.max_gap_s,
                   "max_distance": args.max_distance, "tolerance_px": args.tolerance_px,
                   "exhaustive_labels_attested": args.exhaustive_labels},
          "clips": {}, "rejected": {}}
for path in sorted(args.root.glob("*/detections.jsonl")):
    clip = path.parent.name
    if args.only and not any(s in clip for s in args.only):
        continue
    video = args.video_dir / f"{clip}.MP4"
    csv_path = args.csv_dir / f"{clip}.csv"
    if not video.exists() or not csv_path.exists():
        report["rejected"][clip] = "missing source video or labels"
        continue
    with VideoReader(video) as reader:
        info = reader.info
    try:
        rows = _read_csv_rows(csv_path, require_frame_rows=True)
    except (ValueError, OverflowError) as exc:
        report["rejected"][clip] = f"invalid frame labels: {exc}"
        continue
    if abs(len(rows) - info.frame_count) > 2:
        report["rejected"][clip] = {"reason": "source/CSV length mismatch exceeds two frames",
                                     "csv_frames": len(rows), "video_frames": info.frame_count}
        continue
    n_frames = min(len(rows), info.frame_count)
    labels = _trajectories_from_rows(rows[:n_frames], fps=info.fps,
                                     width=info.width, height=info.height)
    dets = load_detections_jsonl(path)
    if any(not 0 <= d.frame_idx < info.frame_count or abs(d.t - d.frame_idx / info.fps) > .001
           for d in dets):
        parser.error(f"{clip}: predictions outside video or off source clock")
    dets = [d for d in dets if d.frame_idx < n_frames]
    clip_report = {"detections_sha256": sha(path), "video_sha256": sha(video),
                   "labels_sha256": sha(csv_path), "frame_count": n_frames,
                   "csv_frames": len(rows), "video_frames": info.frame_count, "arms": {}}
    for method in ("nearest", "motion"):
        tracks = associate_detections(dets, method=method, max_gap_s=args.max_gap_s,
                                      max_distance=args.max_distance)
        clip_report["arms"][method] = score_track_identity(
            tracks, labels, width=info.width, height=info.height,
            tolerance_px=args.tolerance_px, dead_gap_s=args.max_gap_s,
            reviewed_frame_span=(0, n_frames) if args.exhaustive_labels else None)
    report["clips"][clip] = clip_report
    print(clip, {m: (r["gt_id_changes"], r["track_ball_switches"],
                     round(r["idf1"], 3) if r["idf1"] is not None else None)
                 for m, r in clip_report["arms"].items()}, flush=True)
    for method, score in clip_report["arms"].items():
        if score["identity_ambiguous_matches"]:
            low, high = score["idf1_bounds"]
            print(f"  {method}: {score['identity_ambiguous_matches']} spatially ambiguous matches "
                  f"on {len(score['ambiguous_frames'])} frames; IDF1 bounds {low:.3f}–{high:.3f}.",
                  flush=True)
if not report["clips"]:
    parser.error("no aligned labelled clip selected")
args.out.write_text(json.dumps(report, indent=1) + "\n")
