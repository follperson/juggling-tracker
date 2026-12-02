"""Collect source-bound foreground judgements across multiple inspections."""
from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

from juggletrack.eval.foreground_reviews import (
    METHODS, VERDICTS, _integer, _number, _read, _summarize_inspection,
)


def _input_path(directory, name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError('expected a report or review filename')
    return directory / name


def _seed_key(inspection):
    seed = inspection.get('seed')
    if not isinstance(seed, dict) or not inspection['frames']:
        raise ValueError('inspection requires a source seed and frame rows')
    frame = _integer(seed.get('frame_idx'), 'seed frame')
    t = _number(seed.get('t'), 'seed time', 0)
    xywh = tuple(_number(seed.get(k), f'seed {k}', 0) for k in ('x', 'y', 'w', 'h'))
    first = inspection['frames'][0]
    if (max(xywh) > 1 or min(xywh[2:]) <= 0 or first['frame_idx'] != frame
            or first.get('status') != 'seed' or abs(t-first['t']) > .002):
        raise ValueError('seed differs from initial source frame or has invalid bounds')
    center = first.get('center_px')
    if (not isinstance(center, list) or len(center) != 2
            or any(abs(_number(pixel, 'seed center')-size*coord) > 1e-6
                   for pixel, size, coord in zip(center, (inspection['width'], inspection['height']), xywh))):
        raise ValueError('seed center differs from inspection')
    return (frame, *xywh)


def _method_counts(proposals):
    result = {}
    for method in METHODS:
        statuses = Counter()
        verdicts = Counter()
        for proposal in proposals:
            feedback = proposal['judgements'][method]
            statuses[feedback['status']] += 1
            if feedback['status'] == 'reviewed':
                verdicts[feedback['verdicts'][0]] += 1
        result[method] = dict(reviewed=statuses['reviewed'], unreviewed=statuses['unreviewed'],
                              conflicting=statuses['conflicting'],
                              verdict_counts={v: verdicts[v] for v in VERDICTS})
    return result


def _track_outcome(inspection, source_frames, path):
    source = inspection['source_sha256']
    frames = inspection['frames']
    final = frames[-1]
    preview = final.get('foreground_preview')
    if any('foreground_preview' in row or str(row.get('status')).startswith('abstained')
           for row in frames[:-1]):
        raise ValueError(f'{path}: inspection has rows after a stop')
    if (final.get('status') == 'abstained_no_pixel_component') != (preview is not None):
        raise ValueError(f'{path}: missing or misplaced foreground preview')
    outcome = preview['status'] if preview is not None else final.get('status')
    if preview is None and outcome not in ('seed', 'observed', 'abstained_ambiguous_components',
                                           'abstained_clock_gap'):
        raise ValueError(f'{path}: unknown track outcome {outcome!r}')

    for index, row in enumerate(frames):
        if index and (row['frame_idx'] != frames[index-1]['frame_idx']+1
                      or row['t'] <= frames[index-1]['t']):
            raise ValueError(f'{path}: inspection frames must follow the original video in order')
        if index and index < len(frames)-1 and row.get('status') != 'observed':
            raise ValueError(f'{path}: invalid intermediate track row')
        rgb = row.get('frame_rgb_sha256')
        clock_gap = row.get('status') == 'abstained_clock_gap'
        if (rgb is not None or not clock_gap) and (not isinstance(rgb, str) or not re.fullmatch('[0-9a-f]{64}', rgb)):
            raise ValueError(f'{path}: missing native frame RGB digest')
        key = (source, row['frame_idx'])
        old_rgb, old_t = source_frames.get(key, (None, row['t']))
        if old_t != row['t'] or (old_rgb is not None and rgb is not None and old_rgb != rgb):
            raise ValueError(f'{path}: native pixels or time differ for the same source frame')
        source_frames[key] = (rgb if rgb is not None else old_rgb, row['t'])

    return final, preview, outcome


def _collect_proposals(unique, report, summary, inspection, seed, final, preview):
    source, digest = summary['source_sha256'], summary['tracker_report_sha256']
    judgements = {(r['frame_idx'], r['proposal_index'], r['review_method']): r
                  for r in summary['reviews']}
    for index, proposal in enumerate(preview['proposals'] if preview else []):
        frame = final['frame_idx']
        # A judgement identifies the ball selected by the seed. Two seeds
        # may refer to different balls on the very same stopped-frame pixels.
        key = (source, seed, frame, tuple(proposal['box_px']), tuple(proposal['center_px']),
               proposal['area_px'], proposal['prediction_distance_px'], proposal['segmentation'])
        item = unique.setdefault(key, dict(source_sha256=source, seed_frame=seed[0],
            seed_xywh=list(seed[1:]), seed_source_pts_s=inspection['frames'][0]['t']+inspection['source_pts_offset_s'],
            seed_frame_rgb_sha256=inspection['frames'][0]['frame_rgb_sha256'],
            frame_idx=frame, source_pts_s=final['t']+inspection['source_pts_offset_s'],
            frame_rgb_sha256=final['frame_rgb_sha256'], proposal=proposal, references={},
            judgements=defaultdict(set)))
        ref = item['references'].setdefault((digest, index), dict(report=report['report'],
            tracker_report_sha256=digest, proposal_index=index, review_files={}))
        for provenance in METHODS:
            review = judgements.get((frame, index, provenance))
            if review:
                item['judgements'][provenance].update(review['verdicts'])
                files = ref['review_files'].get(provenance, [])
                ref['review_files'][provenance] = sorted(set(files).union(review['review_files']))


def summarize_foreground_cohort(manifest: Path, *, read=None) -> dict:
    """Verify each judgement against its original report, resolving manifest-relative paths.

    The optional reader lets an exporter hold one parsed snapshot of every declared input.
    """
    read = _read if read is None else read
    raw, config = read(manifest)
    entries = config.get('inspections')
    if (type(config.get('schema_version')) is not int or config['schema_version'] != 1
            or not isinstance(entries, list) or not entries):
        raise ValueError('expected a version 1 manifest with a nonempty inspections list')

    sources, source_frames, unique, reports = {}, {}, {}, {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get('reviews'), list):
            raise ValueError('each inspection needs a report filename and a reviews list')
        path = _input_path(manifest.parent, entry.get('report'))
        review_names = {_input_path(manifest.parent, name): name for name in entry['reviews']}
        data, inspection = read(path)
        summary = _summarize_inspection(data, inspection, list(review_names), read=read)
        for review in summary['reviews']:
            review['review_files'] = [review_names[Path(file)] for file in review['review_files']]
        method = inspection.get('method')
        if not isinstance(method, str) or not method.endswith('_foreground_preview'):
            raise ValueError(f'{path}: rerun inspection with --preview-foreground')
        seed = _seed_key(inspection)
        source, digest = summary['source_sha256'], summary['tracker_report_sha256']
        offset = inspection['source_pts_offset_s']
        binding = (summary['width'], summary['height'], offset)
        if source in sources and sources[source] != binding:
            raise ValueError(f'{path}: source dimensions or time offset differ across reports')
        sources[source] = binding

        final, preview, outcome = _track_outcome(inspection, source_frames, path)
        report = reports.setdefault(digest, dict(report=entry['report'], source_sha256=source,
                                    tracker_report_sha256=digest, method=method, seed_frame=seed[0],
                                    last_frame=final['frame_idx'], outcome=outcome,
                                    displayed=summary['total_proposals_in_report'],
                                    viable=summary['total_viable_proposals']))
        _collect_proposals(unique, report, summary, inspection, seed, final, preview)

    proposals_by_source = defaultdict(list)
    for key in sorted(unique):
        item = unique[key]
        for method in METHODS:
            verdicts = sorted(item['judgements'][method])
            status = 'conflicting' if len(verdicts) > 1 else 'reviewed' if verdicts else 'unreviewed'
            item['judgements'][method] = dict(status=status, verdicts=verdicts)
        item['references'] = list(item['references'].values())
        proposals_by_source[item['source_sha256']].append(item)

    recordings = []
    reports_by_source = defaultdict(list)
    for report in reports.values():
        reports_by_source[report['source_sha256']].append(report)
    for source in sorted(sources):
        source_reports = reports_by_source[source]
        proposals = proposals_by_source[source]
        width, height, offset = sources[source]
        recordings.append(dict(source_sha256=source, width=width, height=height,
            source_pts_offset_s=offset, inspection_count=len(source_reports),
            outcomes=dict(Counter(r['outcome'] for r in source_reports)),
            unique_proposals=len(proposals), methods=_method_counts(proposals),
            inspections=source_reports, proposals=proposals))
    return dict(schema_version=1, kind='foreground_review_cohort',
                manifest_sha256=hashlib.sha256(raw).hexdigest(),
                manifest_entries=len(entries), unique_inspections=len(reports),
                source_count=len(sources), sources_with_proposals=sum(bool(r['proposals']) for r in recordings),
                displayed_proposal_instances=sum(r['displayed'] for r in reports.values()),
                unique_proposals=len(unique), methods=_method_counts(unique.values()), sources=recordings)
