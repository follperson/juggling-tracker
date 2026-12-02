"""Verify individual foreground-preview judgements against one exact inspection."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

VERDICTS = ('ball_isolated', 'ball_mixed_with_background',
            'different_object_or_no_target', 'uncertain')
METHODS = ('model_assisted', 'synthetic')
_GEOMETRY = ('box_px', 'area_px', 'center_px', 'prediction_distance_px', 'segmentation')


def _read(path: Path) -> tuple[bytes, dict]:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f'{path}: duplicate JSON key {key}')
            result[key] = value
        return result

    def finite(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'{path}: nonfinite number')
        if isinstance(value, dict):
            for item in value.values():
                finite(item)
        elif isinstance(value, list):
            for item in value:
                finite(item)

    payload = path.read_bytes()
    try:
        value = json.loads(payload, object_pairs_hook=pairs)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f'{path}: invalid JSON') from exc
    if not isinstance(value, dict):
        raise ValueError(f'{path}: expected JSON object')
    finite(value)
    return payload, value


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def _number(value, name, minimum=None):
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f'{name} must be a finite number')
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be >= {minimum}')
    return value


def _geometry(proposal, width, height):
    if not isinstance(proposal, dict) or any(k not in proposal for k in _GEOMETRY):
        raise ValueError('proposal geometry missing')
    box, center = proposal['box_px'], proposal['center_px']
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError('invalid proposal box')
    for x in box:
        _integer(x, 'box coordinate')
    if not (box[0] < box[2] <= width and box[1] < box[3] <= height):
        raise ValueError('proposal box outside source')
    if not isinstance(center, list) or len(center) != 2:
        raise ValueError('invalid proposal center')
    for x in center:
        _number(x, 'center coordinate')
    if not (box[0] <= center[0] < box[2] and box[1] <= center[1] < box[3]):
        raise ValueError('proposal center outside box')
    area = _integer(proposal['area_px'], 'proposal area', 1)
    if area > (box[2]-box[0])*(box[3]-box[1]):
        raise ValueError('proposal area exceeds box')
    _number(proposal['prediction_distance_px'], 'prediction distance', 0)
    if proposal['segmentation'] != 'fixed_seed_foreground_annulus':
        raise ValueError('unknown foreground segmentation')
    return {key: proposal[key] for key in _GEOMETRY}


def summarize_foreground_reviews(report: Path, reviews: list[Path]) -> dict:
    """Reject mismatched feedback; summarize unique judgements by provenance.

    Conflicting verdicts for the same frame/proposal/method remain visible but
    contribute to no single-verdict count. This evaluates preview proposals only;
    it makes no prop-identity, tracking, catch or event inference.
    """
    return _summarize_inspection(*_read(report), reviews)


def _summarize_inspection(payload: bytes, inspection: dict, reviews: list[Path], *, read=None) -> dict:
    read = _read if read is None else read
    digest = hashlib.sha256(payload).hexdigest()
    if (type(inspection.get('schema_version')) is not int
            or inspection['schema_version'] != 1
            or inspection.get('purpose') != 'experimental_pixel_track_not_catch_events'):
        raise ValueError('not an inspection report')
    source = inspection.get('source_sha256')
    if not isinstance(source, str) or re.fullmatch('[0-9a-f]{64}', source) is None:
        raise ValueError('invalid source SHA')
    width = _integer(inspection.get('width'), 'width', 1)
    height = _integer(inspection.get('height'), 'height', 1)
    offset = _number(inspection.get('source_pts_offset_s'), 'source PTS offset')
    if (inspection.get('clock') != 'session_seconds_zero_at_first_source_pts'
            or inspection.get('timestamp_mode') != 'ffprobe_frame_pts_no_fallback'):
        raise ValueError('inspection requires native source PTS')
    if not isinstance(inspection.get('frames'), list):
        raise ValueError('inspection frames missing')
    proposals = {}
    seen = set()
    viable = 0
    for row in inspection['frames']:
        if not isinstance(row, dict):
            raise ValueError('invalid inspection frame')
        frame = _integer(row.get('frame_idx'), 'frame index')
        if frame in seen:
            raise ValueError('duplicate inspection frame')
        seen.add(frame)
        t = _number(row.get('t'), 'frame session PTS', 0)
        native_pts = _number(t+offset, 'native frame PTS')
        preview = row.get('foreground_preview')
        if preview is None:
            continue
        if (row.get('status') != 'abstained_no_pixel_component'
                or row.get('center_px') is not None or not isinstance(preview, dict)):
            raise ValueError('foreground preview requires a stopped frame')
        total = _integer(preview.get('total'), 'preview total')
        items = preview.get('proposals')
        if (not isinstance(items, list) or len(items) != min(3, total)
                or preview.get('status') not in ('proposals', 'no_viable_proposal',
                                                'insufficient_background', 'empty_search')
                or (preview['status'] == 'proposals') != bool(total)):
            raise ValueError('invalid foreground preview count or status')
        viable += total
        for index, item in enumerate(items):
            proposals[frame, index] = (native_pts, _geometry(item, width, height))

    grouped = defaultdict(lambda: {'verdicts': set(), 'review_files': []})
    for path in reviews:
        _, review = read(path)
        if (type(review.get('schema_version')) is not int or review['schema_version'] != 1
                or review.get('kind') != 'foreground_proposal_review'):
            raise ValueError(f'{path}: not a foreground proposal review')
        for key, expected in [('tracker_report_sha256', digest), ('source_sha256', source),
                              ('clock', inspection['clock']),
                              ('timestamp_mode', inspection['timestamp_mode'])]:
            if review.get(key) != expected:
                raise ValueError(f'{path}: {key} differs from inspection report')
        if (_integer(review.get('width'), 'review width', 1) != width
                or _integer(review.get('height'), 'review height', 1) != height):
            raise ValueError(f'{path}: source dimensions differ')
        frame = _integer(review.get('frame_idx'), 'review frame index')
        index = _integer(review.get('proposal_index'), 'proposal index')
        if (frame, index) not in proposals:
            raise ValueError(f'{path}: proposal absent from stopped frame')
        pts, geometry = proposals[frame, index]
        review_pts = _number(review.get('source_pts_s'), 'review native source PTS')
        review_offset = _number(review.get('source_pts_offset_s'), 'review source PTS offset')
        if abs(review_pts-pts) > 1e-6 or review_offset != offset:
            raise ValueError(f'{path}: source PTS differs')
        if _geometry(review.get('proposal'), width, height) != geometry:
            raise ValueError(f'{path}: proposal geometry differs')
        method, verdict = review.get('review_method'), review.get('verdict')
        if method not in METHODS or verdict not in VERDICTS:
            raise ValueError(f'{path}: unknown review method or verdict')
        group = grouped[frame, index, method]
        group['verdicts'].add(verdict)
        group['review_files'].append(str(path))

    records = [dict(frame_idx=frame, proposal_index=index, review_method=method,
                    verdicts=sorted(group['verdicts']), conflict=len(group['verdicts']) > 1,
                    review_files=group['review_files'])
               for (frame, index, method), group in sorted(grouped.items())]
    methods = {}
    for method in METHODS:
        rows = [r for r in records if r['review_method'] == method]
        counts = Counter(r['verdicts'][0] for r in rows if not r['conflict'])
        conflicts = sum(r['conflict'] for r in rows)
        methods[method] = dict(
            unique_reviewed=len(rows), unreviewed=len(proposals)-len(rows),
            conflicts=conflicts, eligible_single_verdict=len(rows)-conflicts,
            duplicate_files=sum(len(r['review_files'])-len(r['verdicts']) for r in rows),
            verdict_counts={verdict: counts[verdict] for verdict in VERDICTS})
    return dict(schema_version=1, kind='foreground_proposal_review_summary',
                tracker_report_sha256=digest, source_sha256=source, width=width, height=height,
                total_proposals_in_report=len(proposals), total_viable_proposals=viable,
                review_file_count=len(reviews), methods=methods, reviews=records)
