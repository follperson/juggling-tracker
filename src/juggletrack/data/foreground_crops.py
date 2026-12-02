"""Export reviewed foreground regions and their actual seeds from bound source pixels."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2

from juggletrack.data.review import _seed_context_request, _source_frame_pts
from juggletrack.detect.seed_track import _source_frames
from juggletrack.eval.benchmark import _sha256
from juggletrack.eval.foreground_cohort import summarize_foreground_cohort
from juggletrack.eval.foreground_reviews import METHODS, _geometry, _read
from juggletrack.video.reader import VideoReader


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def _snapshot(path, snapshots):
    if path not in snapshots:
        snapshots[path] = _read(path)
    return snapshots[path]


def _reference(ref, directory, snapshots, method, reports):
    path = directory / ref['report']
    payload, report = _snapshot(path, snapshots)
    if _digest(payload) != ref['tracker_report_sha256']:
        raise ValueError('inspection changed after cohort validation')
    reviews = [directory / name for name in ref['review_files'].get(method, [])]
    review_hashes = sorted({_digest(_snapshot(p, snapshots)[0]) for p in reviews})
    reports[ref['tracker_report_sha256']] = report
    return dict(tracker_report_sha256=ref['tracker_report_sha256'],
                proposal_index=ref['proposal_index'], review_sha256=review_hashes)


def _prepare(manifest, videos, method):
    snapshots = {}
    # Aggregation and selection see one immutable parse of every declared input,
    # including excluded reports and feedback from the other review method.
    cohort = summarize_foreground_cohort(manifest, read=lambda path: _snapshot(path, snapshots))
    selected = [(source, item) for source in cohort['sources'] for item in source['proposals']
                if item['judgements'][method]['status'] == 'reviewed']
    required = {source['source_sha256']: source for source, _ in selected}
    originals = {}
    for video in dict.fromkeys(Path(v) for v in videos):
        source = _sha256(video)
        originals.setdefault(source, video)
    missing = sorted(set(required)-originals.keys())
    if missing:
        raise ValueError('original video required for eligible source SHA: '+', '.join(missing))
    plans = {}
    for source, binding in required.items():
        video = originals[source]
        pts = _source_frame_pts(video)
        with VideoReader(video) as reader:
            if ((reader.info.width, reader.info.height) != (binding['width'], binding['height'])
                    or pts[0] != binding['source_pts_offset_s']):
                raise ValueError('original source dimensions or PTS offset differ from cohort')
        plans[source] = dict(video=video, pts=pts, binding=binding, evidence={}, actions=defaultdict(list))
    rows, reports = [], {}
    for source, item in selected:
        plan = plans[source['source_sha256']]
        verdict = item['judgements'][method]['verdicts'][0]
        refs = [_reference(ref, manifest.parent, snapshots, method, reports)
                for ref in sorted(item['references'], key=lambda r: (r['tracker_report_sha256'], r['proposal_index']))]
        chosen = None
        seed = None
        for ref in refs:
            report = reports[ref['tracker_report_sha256']]
            request = _seed_context_request(report, source['source_sha256'], plan['pts'],
                                           source['width'], source['height'], lambda idx: idx == item['frame_idx'])
            if request is not None:
                ref.update(seed_origin=request['origin'], seed_box_px=request['box_px'])
                if chosen is None:
                    chosen, seed = ref, request
            for frame in report['frames']:
                idx = frame['frame_idx']
                if (idx >= len(plan['pts']) or abs(frame['t']+source['source_pts_offset_s']-plan['pts'][idx]) > 1e-6):
                    raise ValueError('inspection time differs from original native source PTS')
                evidence = frame.get('frame_rgb_sha256')
                if evidence is not None:
                    previous = plan['evidence'].setdefault(idx, evidence)
                    if previous != evidence:
                        raise ValueError('inspection RGB differs for the same source frame')
        if seed is None:
            raise ValueError('eligible region lacks reproducible source or detector seed geometry')
        if (seed['frame_idx'] != item['seed_frame'] or seed['frame_rgb_sha256'] != item['seed_frame_rgb_sha256']
                or abs(seed['source_pts_s']-item['seed_source_pts_s']) > 1e-6):
            raise ValueError('selected seed differs from cohort binding')
        geometry = _geometry(item['proposal'], source['width'], source['height'])
        geometry['center_px'] = [float(value) for value in geometry['center_px']]
        geometry['prediction_distance_px'] = float(geometry['prediction_distance_px'])
        identity = [source['source_sha256'], item['seed_frame'], [float(v) for v in item['seed_xywh']],
                    item['frame_idx'], geometry]
        region_id = _digest(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode())
        seed = dict(seed)
        seed['normalized_xywh'] = item['seed_xywh']
        row = dict(region_id=region_id, source_sha256=source['source_sha256'],
                   width=source['width'], height=source['height'],
                   source_pts_offset_s=source['source_pts_offset_s'], review_method=method,
                   verdict=verdict, seed=seed,
                   judged_region=dict(frame_idx=item['frame_idx'], source_pts_s=plan['pts'][item['frame_idx']],
                                      frame_rgb_sha256=item['frame_rgb_sha256'], **geometry),
                   chosen_reference=chosen, references=refs)
        for kind in ('seed', 'judged_region'):
            record = row[kind]
            plan['actions'][record['frame_idx']].append((record, f'{region_id}-{kind}.png'))
        rows.append(row)
    return cohort, rows, plans, snapshots


def _write_crop(directory, image, record, filename):
    left, top, right, bottom = record['box_px']
    crop = image[top:bottom, left:right]
    destination = directory/filename
    if not cv2.imwrite(str(destination), crop):
        raise OSError('could not write native foreground crop')
    reread = cv2.imread(str(destination), cv2.IMREAD_COLOR)
    rgb = _digest(crop[:, :, ::-1].tobytes())
    if reread is None or reread.shape != crop.shape or _digest(reread[:, :, ::-1].tobytes()) != rgb:
        raise ValueError('exported PNG does not preserve native crop pixels')
    record.update(image='images/'+filename, crop_rgb_sha256=rgb, png_sha256=_sha256(destination))


def export_foreground_crops(manifest: Path, videos: list[Path], *, review_method: str, out: Path) -> dict:
    """Export agreed judgements, never conflicting/unreviewed regions or complete detector labels."""
    if review_method not in METHODS:
        raise ValueError('review method must be model_assisted or synthetic')
    manifest, out = Path(manifest), Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'output must be a new directory: {out}')
    cohort, rows, plans, snapshots = _prepare(manifest, videos, review_method)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the name exclusively; no dataset assets are visible until atomic publication.
    out.mkdir(mode=0o700)
    stage = None
    try:
        stage = Path(tempfile.mkdtemp(prefix='.'+out.name+'-', dir=out.parent))
        images = stage/'images'
        images.mkdir()
        for source, plan in sorted(plans.items()):
            pending = set(plan['evidence'])
            with VideoReader(plan['video']) as reader:
                for idx, _, image in _source_frames(reader, plan['pts'], check_dimensions=True):
                    if idx not in pending:
                        continue
                    if _digest(image[:, :, ::-1].tobytes()) != plan['evidence'][idx]:
                        raise ValueError(f'original native frame RGB differs at frame {idx}')
                    for record, filename in plan['actions'][idx]:
                        _write_crop(images, image, record, filename)
                    pending.remove(idx)
                    if not pending:
                        break
            if pending:
                raise ValueError('original decode ended before required source frames')
            if _sha256(plan['video']) != source:
                raise ValueError('original video changed during export')
        if any(path.read_bytes() != payload for path, (payload, _) in snapshots.items()):
            raise ValueError('cohort inputs changed during export')
        counts = cohort['methods'][review_method]
        dataset = dict(schema_version=1, kind='reviewed_foreground_crops',
                       manifest_sha256=cohort['manifest_sha256'], review_method=review_method,
                       clock='session_seconds_zero_at_first_source_pts',
                       timestamp_mode='ffprobe_frame_pts_no_fallback',
                       exported_regions=len(rows), source_count=len(plans),
                       skipped_conflicting=counts['conflicting'], skipped_unreviewed=counts['unreviewed'],
                       unique_proposals=cohort['unique_proposals'], regions=rows,
                       crop_content='Unmodified native half-open bounding rectangles; no component mask applied.',
                       limitations='Raw reviewed box crops, including explicit uncertain verdicts; '
                                   'not complete detector labels, prop identity truth or event labels.')
        (stage/'manifest.json').write_text(json.dumps(dataset, indent=2, sort_keys=True, allow_nan=False)+'\n')
        os.replace(stage, out)
        return dataset
    except BaseException:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)
        # The owned reservation is still empty if publication did not occur.
        try:
            out.rmdir()
        except OSError:
            pass  # Never remove files another writer added to the reserved directory.
        raise
