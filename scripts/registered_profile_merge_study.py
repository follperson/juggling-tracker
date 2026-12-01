"""Paired development study on local Meschke recordings; no model inference.

Inputs are the original videos/CSV centers and a frozen JSON mapping clip IDs to
[frame, x, y, full_radius] enrollment taps. Both arms receive the same decoded
arrays and ffprobe PTS. The output directory must be new and private. See
``docs/registered-profile-merge-study.md`` for interpretation and reproduction.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess

import cv2

from juggletrack.detect import registered
from juggletrack.eval.detection_metrics import match_centers
from juggletrack.pipeline.offline import save_detections_jsonl


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def study(root: Path, enrollments: Path, out: Path):
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    taps_by_clip = json.loads(enrollments.read_text())
    report = {
        'implementation_sha256': sha256(registered.__file__),
        'enrollments_sha256': sha256(enrollments),
        'python': platform.python_version(), 'opencv': cv2.__version__,
        'window_seconds': [2, 12], 'tolerance_px': 15,
        'profile_merge_fraction': .75, 'clips': [],
        'warning': 'Development diagnostics; repeated centers, incomplete labels, no catch truth.',
    }
    pooled = defaultdict(Counter)
    for clip, taps in taps_by_clip.items():
        # Keep clip IDs as names, never allow a manifest to escape the input tree.
        if Path(clip).name != clip or clip in ('.', '..'):
            raise ValueError('clip IDs must be single path components')
        video = root/'data/raw/meschke/videos'/f'{clip}.MP4'
        csv_path = root/'data/raw/meschke/csv'/f'{clip}.csv'
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise ValueError(f'cannot open {video}')
        try:
            width, height = int(cap.get(3)), int(cap.get(4))
            fps, count = cap.get(5), int(cap.get(7))
            profiles, enrollment_frames, rejected = [], [], []
            for frame_idx, x, y, radius in taps:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f'unreadable enrollment frame {frame_idx} in {clip}')
                try:
                    profiles.append(registered.register_ball(frame, x, y, radius))
                    enrollment_frames.append(frame)
                except ValueError as exc:
                    rejected.append({'tap': [frame_idx, x, y, radius], 'reason': str(exc)})
            with csv_path.open() as handle:
                labels = list(csv.reader(handle))[1:]
            start, end = math.ceil(2*fps), min(math.ceil(12*fps), count, len(labels))
            probe = subprocess.run([
                'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                'frame=best_effort_timestamp_time', '-of', 'json', str(video),
            ], capture_output=True, text=True, check=True)
            pts = [float(f['best_effort_timestamp_time'])
                   for f in json.loads(probe.stdout)['frames']]
            if len(pts) != count or start >= end:
                raise ValueError(f'inconsistent clock or empty scoring window in {clip}')
            cap.set(cv2.CAP_PROP_POS_FRAMES, start-1)
            frames = []
            for index in range(start-1, min(end+2, count)):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f'unreadable frame {index} in {clip}')
                frames.append((index, pts[index], frame))
        finally:
            cap.release()
        row = {
            'clip': clip, 'source_sha256': sha256(video), 'labels_sha256': sha256(csv_path),
            'width': width, 'height': height, 'frames': [start, end],
            'pts': [pts[start], pts[end-1]], 'rejected_enrollments': rejected,
            'profiles': [p.model_dump() for p in profiles], 'arms': {},
        }
        for arm, fraction in [('baseline', 0.), ('merged', .75)]:
            predictions = defaultdict(list)
            detections = list(registered.registered_proposals(
                frames, profiles, profile_merge_fraction=fraction)) if profiles else []
            prediction_path = out/f'{clip}-{arm}.jsonl'
            save_detections_jsonl(detections, prediction_path)
            for d in detections:
                predictions[d.frame_idx].append((d.x*width, d.y*height))
            totals = Counter()
            for index in range(start, end):
                pairs = zip(labels[index][::2], labels[index][1::2])
                truth = [(float(x), float(y)) for x, y in pairs
                         if min(float(x), float(y)) >= 0 and (float(x), float(y)) != (0, 0)]
                matched = len(match_centers(predictions[index], truth, 15))
                totals.update(tp=matched, fp=len(predictions[index])-matched, fn=len(truth)-matched)
            static = [len(list(registered.registered_proposals(
                [(i, i/30, frame) for i in range(5)], [p], profile_merge_fraction=fraction)))
                for p, frame in zip(profiles, enrollment_frames)]
            cyan_count = None
            if profiles:
                cyan = profiles[0].model_copy(update={'hue': 90., 'saturation_min': 160.})
                cyan_count = len(list(registered.registered_proposals(
                    frames, [cyan], profile_merge_fraction=fraction)))
            row['arms'][arm] = dict(
                totals, repeated_frame_proposals=static, cyan_proposals=cyan_count,
                predictions_sha256=sha256(prediction_path),
            )
            pooled[arm].update(totals)
        report['clips'].append(row)
        print(clip, json.dumps(row['arms']), flush=True)
    report['pooled'] = {arm: dict(counts) for arm, counts in pooled.items()}
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--enrollments', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    study(args.root, args.enrollments, args.out)
