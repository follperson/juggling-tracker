"""Compare experimental apex color positions on the original decoded clock.

Example: uv run python scripts/audit_ballistic_color.py video.mp4 --profile
profile.json --marks reviewed.json --out /private/audit.json
Marks use a flight_pixels list of [decoded_index, native_x, native_y]. The
output includes system proposals and localization diagnostics, not event truth.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from juggletrack.cli import _atomic_report, _check_report_output
from juggletrack.data.review import _source_frame_pts
from juggletrack.detect import registered as reg
from juggletrack.detect.ballistic_color import ballistic_color_proposals
from juggletrack.detect.profile_motion import profile_motion_proposals


def audit(source, profiles, marks):
    pts = _source_frame_pts(source)
    marked_frames = {}
    wanted = {row[0] for row in marks}
    shape = None

    def frames():
        nonlocal shape
        cap = cv2.VideoCapture(str(source))
        try:
            for index, t in enumerate(pts):
                ok, image = cap.read()
                if not ok:
                    raise ValueError('source decoded fewer frames than its PTS stream')
                shape = image.shape
                if index in wanted:
                    marked_frames[index] = image
                yield index, float(t), image
            if cap.grab():
                raise ValueError('source decoded more frames than its PTS stream')
        finally:
            cap.release()

    streams = {
        'registered': list(reg.registered_proposals(frames(), profiles)),
        'symmetric_five_frame': list(profile_motion_proposals(frames(), profiles)),
        'ballistic': list(ballistic_color_proposals(frames(), profiles)),
    }
    if shape is None:
        raise ValueError('source contains no decoded frames')
    height, width = shape[:2]
    rows = []
    kernel = np.ones((3, 3), np.uint8)
    for index, x, y in marks:
        image = marked_frames[index]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        row = {'frame_idx': index, 'source_t': float(pts[index]), 'hsv': hsv[y, x].tolist()}
        stages = []
        for profile in profiles:
            mask = ((reg._hue_distance(hsv[:, :, 0].astype(float), profile.hue)
                     <= profile.hue_halfwidth) & (hsv[:, :, 1] >= profile.saturation_min)
                    & (hsv[:, :, 2] >= profile.value_min)).astype(np.uint8)
            stage = {'raw_pixel_pass': bool(mask[y, x])}
            for name, candidate_mask in [('raw', mask), ('morphed', cv2.morphologyEx(
                    cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel))]:
                _, labels, stats, centers = cv2.connectedComponentsWithStats(candidate_mask)
                label = labels[y, x]
                stage[name] = {'foreground': bool(label), 'bbox_area': stats[label].tolist(),
                               'centroid': centers[label].tolist()}
            stages.append(stage)
        row['profiles'] = stages
        row['nearest_error_native_pixels'] = {
            name: min((float(np.hypot(d.x*width-x, d.y*height-y))
                       for d in points if d.frame_idx == index), default=None)
            for name, points in streams.items()}
        rows.append(row)
    return {'source': str(source), 'frame_count': len(pts), 'marks': rows,
            'profiles': [p.model_dump() for p in profiles],
            'proposals': {name: [d.model_dump() for d in points] for name, points in streams.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--profile', type=Path, action='append', required=True)
    parser.add_argument('--marks', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        _check_report_output(args.out, [args.source, *args.profile,
                                        *([args.marks] if args.marks else [])])
    except ValueError as exc:
        parser.error(str(exc))
    profiles = [reg.BallProfile.model_validate_json(p.read_text()) for p in args.profile]
    marks = json.loads(args.marks.read_text())['flight_pixels'] if args.marks else []
    result = audit(args.source, profiles, marks)
    with _atomic_report(args.out) as path:
        path.write_text(json.dumps(result, indent=2)+'\n')
    print({name: len(points) for name, points in result['proposals'].items()})


if __name__ == '__main__':
    main()
