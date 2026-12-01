"""Opt-in, causal source-pixel inspection after one detector seed.

Fixed seed appearance and size restrict a constant-velocity search. No labels,
future frames, interpolation, event inference, or detector updates are consumed.
A missing/ambiguous observation ends the track permanently.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np


def follow_seed(frames, seed, *, max_frames=30):
    """Return evidence rows in source pixels; the seed itself is not a prediction."""
    import cv2

    if type(max_frames) is not int or max_frames < 1:
        raise ValueError('max_frames must be a positive integer')
    if (type(seed.frame_idx) is not int or seed.frame_idx < 0 or
            not math.isfinite(seed.t) or seed.t < 0 or
            not all(math.isfinite(v) and 0 <= v <= 1 for v in (seed.x, seed.y)) or
            not all(math.isfinite(v) and 0 < v <= 1 for v in (seed.w, seed.h))):
        raise ValueError('seed requires finite normalized coordinates/dimensions and source time')
    xy = velocity = color = spread = None
    previous_t = None
    previous_index = None
    seed_area = diameter = None
    rows = []
    for index, t, image in frames:
        if index < seed.frame_idx:
            continue
        if len(rows) >= max_frames:
            break
        if not math.isfinite(t) or (previous_t is not None and t <= previous_t):
            raise ValueError('source times must be finite and increasing')
        if previous_index is not None and index != previous_index + 1:
            raise ValueError('source frames must be consecutive')
        height, width = image.shape[:2]
        if xy is None:
            if index != seed.frame_idx or abs(t-seed.t) > .002:
                raise ValueError('seed frame/time disagrees with decoded source')
            xy = np.array([seed.x*width, seed.y*height])
            bw, bh = seed.w*width, seed.h*height
            if not all(math.isfinite(v) and v >= 8 for v in (bw, bh)):
                raise ValueError('seed box must be finite and at least 8 source pixels wide/high')
            x0, y0 = np.floor(xy-[bw/4, bh/4]).astype(int)
            x1, y1 = np.ceil(xy+[bw/4, bh/4]).astype(int)
            if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
                raise ValueError('seed inner box must be inside the image')
            sample = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2LAB)
            sample = sample.astype(float).reshape(-1, 3)
            color = np.median(sample, axis=0)
            spread = np.maximum(1.4826*np.median(abs(sample-color), axis=0), [40, 5, 5])
            seed_area = math.pi*bw*bh/4
            diameter = max(bw, bh)
            velocity = np.zeros(2)
            rows.append({'frame_idx': index, 't': t, 'status': 'seed',
                         'center_px': xy.tolist(), 'frame_rgb_sha256':
                         hashlib.sha256(image[:, :, ::-1].tobytes()).hexdigest()})
        else:
            dt = t-previous_t
            if dt > .1:
                rows.append({'frame_idx': index, 't': t, 'status': 'abstained_clock_gap'})
                break
            predicted = xy+velocity*dt
            radius = 2.5*diameter if len(rows) == 1 else diameter
            x0, y0 = np.maximum(np.floor(predicted-radius), 0).astype(int)
            x1, y1 = np.minimum(np.ceil(predicted+radius), [width, height]).astype(int)
            candidates = []
            if x1 > x0 and y1 > y0:
                roi = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(float)
                mask = (np.mean(((roi-color)/spread)**2, axis=2) < 3).astype('uint8')
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
                for stat, center in zip(stats[1:], centers[1:]):
                    left, top, bw, bh, area = stat
                    if (left <= 0 or top <= 0 or left+bw >= x1-x0 or
                            top+bh >= y1-y0):
                        continue
                    center = center+[x0, y0]
                    distance = float(np.linalg.norm(center-predicted))
                    if (.25*seed_area <= area <= 2.5*seed_area and
                            max(bw, bh) <= 2*diameter and distance <= radius):
                        candidates.append({'center_px': center.tolist(), 'area_px': int(area),
                                           'prediction_distance_px': distance})
            candidates.sort(key=lambda c: c['prediction_distance_px'])
            row = {'frame_idx': index, 't': t, 'predicted_px': predicted.tolist(),
                   'candidates': candidates, 'frame_rgb_sha256':
                   hashlib.sha256(image[:, :, ::-1].tobytes()).hexdigest()}
            rows.append(row)
            if not candidates:
                row['status'] = 'abstained_no_pixel_component'
                break
            if len(candidates) > 1 and (candidates[1]['prediction_distance_px']-
                                       candidates[0]['prediction_distance_px'] < diameter*.25):
                row['status'] = 'abstained_ambiguous_components'
                break
            new = np.array(candidates[0]['center_px'])
            velocity = (new-xy)/dt
            xy = new
            row.update(status='observed', center_px=xy.tolist())
        previous_t, previous_index = t, index
    if not rows:
        raise ValueError('seed frame unavailable')
    return rows


def _select_seed_row(raw, width, height, at_pixel):
    if len(at_pixel) != 3 or any(type(n) is not int for n in at_pixel):
        raise ValueError('at_pixel requires an integer frame, x and y')
    index, x, y = at_pixel
    if index < 0 or not 0 <= x < width or not 0 <= y < height:
        raise ValueError('select a nonnegative frame and a pixel within the native image')
    nx, ny = x/width, y/height
    candidates = [i for i, d in enumerate(raw) if d.frame_idx == index and
                  d.x-d.w/2 <= nx < d.x+d.w/2 and d.y-d.h/2 <= ny < d.y+d.h/2]
    if not candidates:
        raise ValueError('no raw detector box contains that pixel on the selected frame')
    if len(candidates) > 1:
        raise ValueError(f'overlapping raw boxes at the selected pixel; inspect rows {candidates} and use --seed-row')
    return candidates[0]


def inspect_seed_track(video: Path, detections: Path, *, seed_row: int | None = None,
                       at_pixel: tuple[int, int, int] | None = None, max_frames: int = 30):
    """Bind an explicitly selected raw detector row and inspect only source pixels thereafter."""
    from juggletrack.data.review import _source_frame_pts
    from juggletrack.pipeline.offline import parse_detections_jsonl
    from juggletrack.pipeline.source_binding import check_detector_source, sha256_file
    from juggletrack.video.reader import VideoReader

    if (seed_row is None) == (at_pixel is None):
        raise ValueError('choose one of --seed-row or --at-pixel FRAME X Y')
    if seed_row is not None and (type(seed_row) is not int or seed_row < 0):
        raise ValueError('seed row must be a nonnegative integer')
    source_hash = sha256_file(video)
    payload = detections.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    binding = check_detector_source(detections, video, detections_sha256=digest)
    if sha256_file(video) != source_hash:
        raise ValueError('source changed during detector binding check')
    if binding != 'verified_detector_source':
        raise ValueError('seed inspection requires a source-bound raw detector stream')
    raw = parse_detections_jsonl(io.BytesIO(payload), detections)
    if seed_row is not None and seed_row >= len(raw):
        raise ValueError('seed row outside detector stream')
    pts = _source_frame_pts(video)
    with VideoReader(video) as reader:
        if at_pixel is not None:
            seed_row = _select_seed_row(raw, reader.info.width, reader.info.height, at_pixel)
        seed = raw[seed_row]
        def frames():
            for i, _, image in reader.frames():
                if i >= len(pts):
                    raise ValueError('decoded frames exceed original source PTS')
                yield i, pts[i]-pts[0], image
        rows = follow_seed(frames(), seed, max_frames=max_frames)
        width, height = reader.info.width, reader.info.height
    if sha256_file(video) != source_hash:
        raise ValueError('source changed during inspection')
    report = {'schema_version': 1, 'purpose': 'experimental_pixel_track_not_catch_events',
            'source_sha256': source_hash, 'width': width, 'height': height,
            'clock': 'session_seconds_zero_at_first_source_pts',
            'timestamp_mode': 'ffprobe_frame_pts_no_fallback', 'source_pts_offset_s': pts[0],
            'detections_sha256': digest, 'seed_row': seed_row,
            'seed': seed.model_dump(mode='json'), 'max_frames': max_frames,
            'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'method': 'fixed_seed_lab_components_causal_velocity_v2_edge_abstention',
            'limitations': 'inspection only; appearance can match held balls or clothing; no event inference',
            'frames': rows}
    if at_pixel is not None:
        report['selection_pixel'] = dict(frame_idx=at_pixel[0], x=at_pixel[1], y=at_pixel[2])
    return report


def write_inspection(out: Path, report: dict):
    """Publish a complete new file atomically; never clobber a concurrent writer."""
    payload = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.seed-track-', dir=out.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, out)
    finally:
        temporary.unlink(missing_ok=True)
