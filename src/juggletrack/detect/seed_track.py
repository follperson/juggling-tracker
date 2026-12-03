"""Follow source pixels forward from a selected detector box or review rectangle.

Fixed seed appearance and bounded component-size history restrict a velocity search. No labels,
future frames, interpolation, event inference, or detector updates are consumed.
A missing/ambiguous observation ends the track permanently.
"""
from __future__ import annotations

import hashlib
import heapq
import io
import json
import math
import os
import tempfile
from itertools import chain, dropwhile, islice
from pathlib import Path
from typing import NamedTuple

import numpy as np


def follow_seed(frames, seed, *, max_frames=30, adapt_area=False, separate_background=False,
                stop_on_color_conflict=False, include_candidate_boxes=False, _try_split_seed=False,
                _first_branch=None):
    """Return source evidence; optional foreground proposals never extend observations."""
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
    seed_area = diameter = background = None
    rows = []
    area_history = []
    history_fallbacks = 0
    using_foreground = False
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
            # An exact 8px native side can round-trip one ULP low through normalization.
            if not all(math.isfinite(v) and v >= math.nextafter(8., 0.) for v in (bw, bh)):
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
            if separate_background or _try_split_seed:
                background = _seed_background(image, xy, bw, bh)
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
            # A blurred seed rectangle can overstate the prop's component area.
            # Learn only from ordinary, unambiguous observations, never from the
            # seed ellipse or relaxed observations (which would ratchet the floor).
            minimum_area = .25*seed_area
            history_minimum = minimum_area
            if adapt_area and len(area_history) == 3 and history_fallbacks < 2:
                history_minimum = min(minimum_area, max(
                    .125*seed_area, .5*float(np.median(area_history))))
            candidates = []
            smaller_candidates = []
            maximum_area = 2.5*seed_area
            maximum_side = 2*diameter
            has_search = x1 > x0 and y1 > y0
            merged_parent = None
            if has_search:
                roi = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(float)
                mask = (np.mean(((roi-color)/spread)**2, axis=2) < 3).astype('uint8')
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                gates = (predicted, (x0, y0), (x1-x0, y1-y0), history_minimum,
                         maximum_area, maximum_side, radius)
                observation_mask = (
                    _foreground_mask(roi, mask, color, background) if using_foreground else mask
                )
                components = _measure_components(observation_mask, *gates)
                if (_try_split_seed and len(rows) == 1 and background is not None
                        and components.failed.any(axis=1).all()):
                    split = _measure_components(_foreground_mask(roi, mask, color, background), *gates)
                    merged_parent = _merged_parent(components, split, (x0, y0))
                    if merged_parent is not None:
                        components = split
                        using_foreground = True
                labels, stats, centers, distances, edges, failed = components
                for i in np.flatnonzero(~failed.any(axis=1)):
                    area = stats[i, 4]
                    component = {'center_px': centers[i].tolist(), 'area_px': int(area),
                                 'prediction_distance_px': float(distances[i])}
                    if include_candidate_boxes:
                        left, top, w, h = map(int, stats[i, :4])
                        component['box_px'] = [int(x0)+left, int(y0)+top,
                                               int(x0)+left+w, int(y0)+top+h]
                    if area >= minimum_area:
                        candidates.append(component)
                    else:
                        smaller_candidates.append(component)
            # Preserve the original first choice and original ambiguity decision.
            # A smaller component may rescue absence, never displace an ordinary one.
            using_history = not candidates and bool(smaller_candidates)
            if using_history:
                candidates = smaller_candidates
            candidates.sort(key=lambda c: c['prediction_distance_px'])
            row = {'frame_idx': index, 't': t, 'predicted_px': predicted.tolist(),
                   'candidates': candidates, 'frame_rgb_sha256':
                   hashlib.sha256(image[:, :, ::-1].tobytes()).hexdigest()}
            rows.append(row)
            if not candidates:
                row['status'] = 'abstained_no_pixel_component'
                # Reuse measured components and the exact decision gates. Selection
                # and serialization run only on this terminal no-candidate row.
                examples = _rejected_examples(stats, centers, distances, edges, failed,
                                              (x0, y0)) if has_search else []
                row['rejected_components'] = dict(
                    search_box_px=([int(x0), int(y0), int(x1), int(y1)]
                                   if has_search else None),
                    thresholds=dict(minimum_area_px=history_minimum,
                                    ordinary_minimum_area_px=minimum_area,
                                    maximum_area_px=maximum_area,
                                    maximum_side_px=maximum_side,
                                    maximum_prediction_distance_px=radius),
                    total=len(stats) if has_search else 0, examples=examples)
                if separate_background:
                    if not has_search:
                        preview = dict(status='empty_search', total=0, proposals=[])
                    elif background is None:
                        preview = dict(status='insufficient_background', total=0, proposals=[])
                    else:
                        preview = _foreground_preview(
                            roi, mask, color, background, predicted, (x0, y0),
                            minimum_area, maximum_area, maximum_side, radius)
                    row['foreground_preview'] = preview
                break
            # Offline branch review conditions only this first step on a numbered
            # eligible component. Subsequent steps use the ordinary ambiguity check.
            conditional = len(rows) == 2 and _first_branch is not None
            if not conditional and len(candidates) > 1 and (
                    candidates[1]['prediction_distance_px'] -
                    candidates[0]['prediction_distance_px'] < diameter*.25):
                row['status'] = 'abstained_ambiguous_components'
                break
            if stop_on_color_conflict:
                conflict = _color_conflict(labels, stats, failed, predicted,
                                           (x0, y0))
                if conflict is not None:
                    row.update(status='abstained_ambiguous_components', color_conflict=conflict)
                    break
            chosen = candidates[_first_branch - 1] if conditional else candidates[0]
            new = np.array(chosen['center_px'])
            velocity = (new-xy)/dt
            xy = new
            row.update(status='observed', center_px=xy.tolist())
            if using_foreground:
                row['segmentation'] = 'fixed_seed_foreground_annulus'
            if merged_parent is not None:
                row['merged_seed_parent'] = merged_parent
            if using_history:
                history_fallbacks += 1
                row['area_gate'] = 'causal_history_fallback'
                row['minimum_area_px'] = history_minimum
            elif adapt_area:
                area_history.append(chosen['area_px'])
                area_history = area_history[-3:]
        previous_t, previous_index = t, index
    if not rows:
        raise ValueError('seed frame unavailable')
    return rows


def _color_conflict(labels, stats, failed, predicted, origin):
    """Refuse a disconnected winner when the predicted mask label failed only extent gates."""
    pixel = np.floor(predicted).astype(int)
    x, y = pixel-np.asarray(origin)
    if not (0 <= x < labels.shape[1] and 0 <= y < labels.shape[0]):
        return None
    label = int(labels[y, x])
    if not label:
        return None
    index = label-1
    # Every surviving candidate passes these gates, so a rejected label is
    # necessarily disconnected from the winner (including history candidates).
    if not failed[index, :4].any() or failed[index, 4]:
        return None
    left, top, width, height = map(int, stats[index, :4])
    left, top = int(left+origin[0]), int(top+origin[1])
    reasons = ('touches_search_edge', 'area_below_minimum',
               'area_above_maximum', 'side_above_maximum')
    return dict(prediction_pixel_px=pixel.tolist(),
                rejected_box_px=[left, top, left+width, top+height],
                reasons=[reason for reason, hit in zip(reasons, failed[index, :4]) if hit])


# Above this cap, deterministic grid samples bound seed-model memory. Native
# frame/search masks retain their source grid; original seed statistics stay exact.
_SEED_SAMPLE_CAP = 65_536
_LAB_BACKGROUND_SCALE = (40., 5., 5.)


def _seed_sample_strides(height, width):
    """Keep the original grid when bounded; cap discrete samples on either axis."""
    def ceil_div(size, divisor):
        return (size+divisor-1)//divisor

    step = max(1, math.ceil(math.sqrt(height*width/_SEED_SAMPLE_CAP)))
    row_step = column_step = step
    rows, columns = ceil_div(height, step), ceil_div(width, step)
    if rows*columns > _SEED_SAMPLE_CAP:
        # Correct the longer sampled axis first. The second correction also
        # covers extreme aspect ratios where even one row/column exceeds cap.
        if rows >= columns:
            row_step = ceil_div(height, max(1, _SEED_SAMPLE_CAP//columns))
            rows = ceil_div(height, row_step)
            column_step = max(step, ceil_div(width, max(1, _SEED_SAMPLE_CAP//rows)))
        else:
            column_step = ceil_div(width, max(1, _SEED_SAMPLE_CAP//rows))
            columns = ceil_div(width, column_step)
            row_step = max(step, ceil_div(height, max(1, _SEED_SAMPLE_CAP//columns)))
    return row_step, column_step


def _seed_background(image, xy, bw, bh):
    """Fixed four-cluster local negatives; absent surroundings disable fallback."""
    import cv2

    height, width = image.shape[:2]
    x0, y0 = np.maximum(np.floor(xy-[bw, bh]), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(xy+[bw, bh]), [width, height]).astype(int)
    if x1 <= x0 or y1 <= y0:
        return None
    row_step, column_step = _seed_sample_strides(int(y1-y0), int(x1-x0))
    sy, sx = np.ogrid[y0:y1:row_step, x0:x1:column_step]
    annulus = (abs(sx-xy[0]) > bw*.625) | (abs(sy-xy[1]) > bh*.625)
    if np.count_nonzero(annulus) < 4:
        return None
    sample = cv2.cvtColor(image[y0:y1:row_step, x0:x1:column_step], cv2.COLOR_BGR2LAB)
    negative = sample.astype(float)[annulus]/_LAB_BACKGROUND_SCALE
    cv2.setRNGSeed(0)
    _, _, centers = cv2.kmeans(negative.astype('float32'), 4, None,
        (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 50, .001),
        1, cv2.KMEANS_PP_CENTERS)
    return centers


def _color_distance(lab, center):
    """Squared normalized Lab distance without an image×clusters tensor."""
    result = (lab[:, :, 0]/_LAB_BACKGROUND_SCALE[0]-center[0])**2
    for channel in (1, 2):
        result += (lab[:, :, channel]/_LAB_BACKGROUND_SCALE[channel]-center[channel])**2
    return result


def _foreground_mask(lab, original_mask, color, background):
    import cv2

    foreground = _color_distance(lab, color/_LAB_BACKGROUND_SCALE)
    nearest = np.full(lab.shape[:2], np.inf)
    for center in background:
        np.minimum(nearest, _color_distance(lab, center), out=nearest)
    mask = (original_mask.astype(bool) & (foreground+.5 < nearest)).astype('uint8')
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _foreground_preview(lab, original_mask, color, background, predicted, origin,
                        minimum_area, maximum_area, maximum_side, radius):
    """Propose bounded source regions at a stop; never contribute observations."""
    split = _foreground_mask(lab, original_mask, color, background)
    _, stats, centers, distances, _, failed = _measure_components(
        split, predicted, origin, (lab.shape[1], lab.shape[0]),
        minimum_area, maximum_area, maximum_side, radius)
    valid = np.flatnonzero(~failed.any(axis=1))

    def order(i):
        return (float(distances[i]), -int(stats[i, 4]),
                tuple(int(v) for v in stats[i, :4]))

    proposals = []
    for i in heapq.nsmallest(3, valid, key=order):
        left, top, width, height, area = map(int, stats[i])
        left, top = int(left+origin[0]), int(top+origin[1])
        proposals.append(dict(
            box_px=[left, top, left+width, top+height],
            center_px=centers[i].tolist(), area_px=area,
            prediction_distance_px=float(distances[i]),
            segmentation='fixed_seed_foreground_annulus'))
    return dict(status='proposals' if proposals else 'no_viable_proposal',
                total=len(valid), proposals=proposals)


class _Components(NamedTuple):
    labels: np.ndarray
    stats: np.ndarray
    centers: np.ndarray
    distances: np.ndarray
    edges: np.ndarray
    failed: np.ndarray


def _measure_components(mask, *gates) -> _Components:
    import cv2

    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    stats = stats[1:]
    centers, distances, edges, failed = _component_gates(stats, centers[1:], *gates)
    return _Components(labels, stats, centers, distances, edges, failed)


def _merged_parent(original, split, origin):
    """Identify an oversized original component beneath the only eligible split center."""
    eligible = np.flatnonzero(~split.failed.any(axis=1))
    if len(eligible) != 1:
        return None
    component = eligible[0]
    x, y = np.floor(split.centers[component] - origin).astype(int)
    # A concave component can have its centroid on an unrelated object.
    if split.labels[y, x] != component + 1:
        return None
    parent = int(original.labels[y, x]) - 1
    if parent < 0 or not original.failed[parent, 2:4].any():  # maximum area or maximum side
        return None
    left, top, width, height, area = map(int, original.stats[parent])
    left, top = int(left + origin[0]), int(top + origin[1])
    return dict(box_px=[left, top, left + width, top + height], area_px=area)


def _component_gates(stats, centers, predicted, origin, search_size,
                     minimum_area, maximum_area, maximum_side, radius):
    """Measure each opened color component once for both decisions and diagnostics."""
    centers = centers+origin
    distances = np.linalg.norm(centers-predicted, axis=1)
    edges = np.column_stack((stats[:, 0] <= 0, stats[:, 1] <= 0,
                             stats[:, 0]+stats[:, 2] >= search_size[0],
                             stats[:, 1]+stats[:, 3] >= search_size[1]))
    failed = np.column_stack((edges.any(axis=1), stats[:, 4] < minimum_area,
                              stats[:, 4] > maximum_area,
                              np.maximum(stats[:, 2], stats[:, 3]) > maximum_side,
                              distances > radius))
    return centers, distances, edges, failed


def _rejected_examples(stats, centers, distances, edges, failed, origin):
    """Bound stop diagnostics to nearest, largest, then next nearest; no identity claim."""
    def near_key(i):
        return (float(distances[i]), -int(stats[i, 4]), tuple(int(v) for v in stats[i, :4]))

    nearest = heapq.nsmallest(3, range(len(stats)), key=near_key)
    if not nearest:
        return []
    largest = min(range(len(stats)), key=lambda i: (-int(stats[i, 4]), near_key(i)))
    selected = dict.fromkeys(nearest[:1]+[largest]+nearest[1:])
    reasons = ('touches_search_edge', 'area_below_minimum', 'area_above_maximum',
               'side_above_maximum', 'prediction_distance_above_maximum')
    examples = []
    for i in selected:
        left, top, width, height, area = (int(v) for v in stats[i])
        x, y = int(left+origin[0]), int(top+origin[1])
        examples.append(dict(
            box_px=[x, y, x+width, y+height], center_px=centers[i].tolist(),
            area_px=area, prediction_distance_px=float(distances[i]),
            touches_search_edges=[name for name, hit in zip(
                ('left', 'top', 'right', 'bottom'), edges[i]) if hit],
            reasons=[name for name, hit in zip(reasons, failed[i]) if hit]))
        if len(examples) == 3:
            break
    return examples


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


def _inspection_pixels(frames, seed, *, preview_merged_seed, **options):
    """Keep the ordinary inspection intact. Reuse two decoded images if its first step stops."""
    if not preview_merged_seed:
        return follow_seed(frames, seed, **options), None

    source = iter(dropwhile(lambda item: item[0] < seed.frame_idx, frames))
    prefix = list(islice(source, min(2, options['max_frames'])))
    rows = follow_seed(chain(prefix, source), seed, **options)
    if len(rows) != 2 or rows[1]['status'] != 'abstained_no_pixel_component':
        return rows, None

    # A no-component stop breaks on its current frame, leaving the rest of the
    # original decoder available for the hypothetical continuation.
    trial = follow_seed(chain(prefix, source), seed, _try_split_seed=True, **options)
    parent = trial[1].get('merged_seed_parent')
    if parent is None:
        return rows, None
    proposals = []
    for row in trial[1:]:
        item = dict(frame_idx=row['frame_idx'], t=row['t'])
        if 'frame_rgb_sha256' in row:
            item['frame_rgb_sha256'] = row['frame_rgb_sha256']
        if row['status'] == 'observed':
            item.update(status='proposed', center_px=row['center_px'])
        else:
            item.update(status='stopped', stop_reason=row['status'])
        proposals.append(item)
    return rows, dict(kind='unconfirmed_foreground_track', parent=parent, frames=proposals)


def inspect_seed_track(video: Path, detections: Path | None = None, *,
                       region: Path | None = None, seed_row: int | None = None,
                       at_pixel: tuple[int, int, int] | None = None, max_frames: int = 30,
                       adapt_area: bool = False, separate_background: bool = False,
                       stop_on_color_conflict: bool = False, preview_merged_seed: bool = False):
    """Inspect source pixels after a bound detector seed or selected native source region."""
    if region is not None:
        if detections is not None or seed_row is not None or at_pixel is not None:
            raise ValueError('source region is mutually exclusive with detector input and seeds')
        return _inspect_source_region(video, region, max_frames=max_frames, adapt_area=adapt_area,
                                      separate_background=separate_background,
                                      stop_on_color_conflict=stop_on_color_conflict,
                                      preview_merged_seed=preview_merged_seed)
    if detections is None:
        raise ValueError('choose a source region or source-bound detector input')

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
        rows, preview = _inspection_pixels(
            _source_frames(reader, pts), seed, max_frames=max_frames, adapt_area=adapt_area,
            separate_background=separate_background, stop_on_color_conflict=stop_on_color_conflict,
            preview_merged_seed=preview_merged_seed)
        width, height = reader.info.width, reader.info.height
    if sha256_file(video) != source_hash:
        raise ValueError('source changed during inspection')
    report = _inspection_metadata(source_hash, width, height, pts, max_frames, rows, adapt_area,
                                  separate_background, stop_on_color_conflict)
    if preview is not None:
        report['merged_seed_preview'] = preview
    report.update(detections_sha256=digest, seed_row=seed_row,
                  seed=seed.model_dump(mode='json'))
    if at_pixel is not None:
        report['selection_pixel'] = dict(frame_idx=at_pixel[0], x=at_pixel[1], y=at_pixel[2])
    return report


def _source_frames(reader, pts, *, check_dimensions=False):
    """Decode original pixels against the strict source clock, never reader fallback time."""
    for index, _, image in reader.frames():
        if index >= len(pts):
            raise ValueError('decoded frames exceed original source PTS')
        if check_dimensions and image.shape[:2] != (reader.info.height, reader.info.width):
            raise ValueError('decoded pixels disagree with native display dimensions')
        yield index, pts[index]-pts[0], image


def _inspection_metadata(source_hash, width, height, pts, max_frames, rows, adapt_area,
                         separate_background=False, stop_on_color_conflict=False):
    return dict(schema_version=1, purpose='experimental_pixel_track_not_catch_events',
                source_sha256=source_hash, width=width, height=height,
                clock='session_seconds_zero_at_first_source_pts',
                timestamp_mode='ffprobe_frame_pts_no_fallback', source_pts_offset_s=pts[0],
                max_frames=max_frames,
                implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                method=(('fixed_seed_lab_components_causal_velocity_v3_bounded_area_history' if adapt_area
                         else 'fixed_seed_lab_components_causal_velocity_v2_edge_abstention') +
                        ('_stop_on_color_conflict' if stop_on_color_conflict else '') +
                        ('_foreground_preview' if separate_background else '')),
                limitations='inspection only; appearance can match held balls or clothing; no event inference',
                frames=rows)


def _read_source_region(payload: bytes) -> dict:
    """Read a drawn rectangle or an explicitly chosen motion-review candidate."""
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate source region JSON key')
            result[key] = value
        return result

    def constant(_):
        raise ValueError('source region JSON must contain only finite numbers')

    try:
        data = json.loads(payload.decode('utf-8'), object_pairs_hook=pairs,
                          parse_constant=constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError('source region must be strict UTF-8 JSON') from exc
    keys = {'schema_version', 'kind', 'source_sha256', 'width', 'height', 'frame_idx',
            'source_pts_s', 'source_pts_offset_s', 'box_px'}
    if not isinstance(data, dict) or type(data.get('schema_version')) is not int:
        raise ValueError('invalid source region schema version')
    version = data['schema_version']
    if version not in (1, 2):
        raise ValueError('unsupported source region schema version')
    if version == 2:
        keys.update(('motion_review_sha256', 'candidate_rank'))
    if set(data) != keys:
        raise ValueError('source region fields differ from its declared version')
    if version == 2:
        digest = data['motion_review_sha256']
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)
                or type(data['candidate_rank']) is not int or data['candidate_rank'] < 1):
            raise ValueError('candidate region requires its motion review digest and positive rank')
    if data['kind'] != 'source_track_seed_region':
        raise ValueError('unsupported source region kind')
    digest = data['source_sha256']
    if (not isinstance(digest, str) or len(digest) != 64 or
            any(c not in '0123456789abcdef' for c in digest)):
        raise ValueError('source region requires a lowercase source SHA-256')
    for name in ('width', 'height', 'frame_idx'):
        if type(data[name]) is not int or data[name] < (0 if name == 'frame_idx' else 1):
            raise ValueError('source region dimensions and frame must be valid integers')
    for name in ('source_pts_s', 'source_pts_offset_s'):
        try:
            finite = type(data[name]) in (int, float) and math.isfinite(data[name])
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError('source region requires finite native source PTS')
    box = data['box_px']
    if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
        raise ValueError('source region box must contain four integer pixel bounds')
    left, top, right, bottom = box
    if not (0 <= left < right <= data['width'] and
            0 <= top < bottom <= data['height'] and right-left >= 8 and bottom-top >= 8):
        raise ValueError('source region requires half-open in-image bounds at least 8 pixels per side')
    return data


def _inspect_source_region(video: Path, region: Path, *, max_frames: int, adapt_area: bool,
                           separate_background: bool = False,
                           stop_on_color_conflict: bool = False, preview_merged_seed: bool = False) -> dict:
    from types import SimpleNamespace
    from juggletrack.data.review import _source_frame_pts
    from juggletrack.pipeline.source_binding import sha256_file
    from juggletrack.video.reader import VideoReader

    payload = region.read_bytes()
    try:
        data = _read_source_region(payload)
    except ValueError as exc:
        raise ValueError(f'{region}: {exc}') from exc
    region_digest = hashlib.sha256(payload).hexdigest()
    source_hash = sha256_file(video)
    if data['source_sha256'] != source_hash:
        raise ValueError(f'{region}: source region SHA-256 disagrees with source {video}')
    pts = _source_frame_pts(video)
    index = data['frame_idx']
    if (index >= len(pts) or abs(data['source_pts_s']-pts[index]) > 1e-6 or
            abs(data['source_pts_offset_s']-pts[0]) > 1e-6):
        raise ValueError(f'{region}: source region frame or native PTS disagrees with source {video}')
    width, height = data['width'], data['height']
    left, top, right, bottom = data['box_px']
    seed_data = dict(frame_idx=index, t=pts[index]-pts[0], x=(left+right)/(2*width),
                     y=(top+bottom)/(2*height), w=(right-left)/width, h=(bottom-top)/height)
    seed = SimpleNamespace(**seed_data)
    with VideoReader(video) as reader:
        if (reader.info.width, reader.info.height) != (width, height):
            raise ValueError(f'{region}: source region dimensions disagree with native display {video}')

        rows, preview = _inspection_pixels(
            _source_frames(reader, pts, check_dimensions=True), seed, max_frames=max_frames,
            adapt_area=adapt_area, separate_background=separate_background,
            stop_on_color_conflict=stop_on_color_conflict, preview_merged_seed=preview_merged_seed)
    if (not rows or rows[0].get('frame_idx') != index or rows[0].get('status') != 'seed' or
            not isinstance(rows[0].get('frame_rgb_sha256'), str) or
            len(rows[0]['frame_rgb_sha256']) != 64 or
            any(c not in '0123456789abcdef' for c in rows[0]['frame_rgb_sha256'])):
        raise ValueError(f'{region}: source region seed frame lacks decoded pixel evidence')
    if sha256_file(video) != source_hash:
        raise ValueError('source changed during inspection')
    if region.read_bytes() != payload:
        raise ValueError(f'{region}: source region changed during inspection')
    report = _inspection_metadata(source_hash, width, height, pts, max_frames, rows, adapt_area,
                                  separate_background, stop_on_color_conflict)
    if preview is not None:
        report['merged_seed_preview'] = preview
    report.update(seed_origin='source_region', seed_region_sha256=region_digest,
                  seed_box_px=data['box_px'], seed=seed_data)
    if data['schema_version'] == 2:
        report['seed_selection'] = dict(method='reviewed_motion_candidate',
                                        motion_review_sha256=data['motion_review_sha256'],
                                        candidate_rank=data['candidate_rank'])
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
