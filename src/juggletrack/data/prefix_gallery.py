"""Private, offline source-frame review of content-bound prefix proposals."""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import re
import shutil
from pathlib import Path

from juggletrack.data.native_frames import export_native_frames
from juggletrack.data.review import _source_frame_pts, _write_source_review_page
from juggletrack.pipeline.prefix_review import PrefixReview, _digest
from juggletrack.pipeline.source_binding import sha256_file


def export_prefix_review(video: Path, report: Path, out: Path, *, before: float = .8,
                         after: float = .7, max_frames: int = 120,
                         parent_video: Path | None = None,
                         sample_receipt: Path | None = None) -> dict:
    """Export consecutive originals around contact, plus the separate issue frame.

    No image is annotated, resized or subsampled. Reviewed decisions are carried
    through explicitly; new reports start with every candidate unreviewed.
    """
    video, report, out = map(Path, (video, report, out))
    if (any(type(t) not in (int, float) or not math.isfinite(t) or t < 0
            for t in (before, after)) or type(max_frames) is not int or max_frames < 1):
        raise ValueError('require finite nonnegative windows and a positive frame cap')
    if (parent_video is None) != (sample_receipt is None):
        raise ValueError('supply both parent_video and sample_receipt')
    raw = report.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError('require a complete reconcile-prefix report')
    source_hash = sha256_file(video)
    try:
        inputs = data['inputs']
        hashes = dict(video=inputs['source_sha256'],
                      primary=inputs['primary']['detections_sha256'],
                      proposals=inputs['proposals']['detections_sha256'])
        if 'baseline_session' in data:
            hashes['baseline_session'] = data['baseline_session']['sha256']
        if any(not isinstance(v, str) or re.fullmatch('[a-f0-9]{64}', v) is None
               for v in hashes.values()):
            raise ValueError('prefix report input hashes must be SHA256 hex strings')
        review = PrefixReview.model_validate(data['prefix_review'])
        candidates = data['prefix_candidates']
        if (inputs['source_sha256'] != source_hash or review.input_id != _digest(hashes)
                or not isinstance(candidates, list)):
            raise ValueError('prefix report source SHA256 or input_id disagrees with inputs')
        ids = [r['candidate_id'] for r in candidates]
        if len(set(ids)) != len(ids):
            raise ValueError('duplicate candidate in prefix report')
        outcomes = {r.candidate_id: r.outcome for r in review.decisions}
        if len(outcomes) != len(review.decisions) or set(outcomes) != set(ids):
            raise ValueError('prefix decisions must name every candidate exactly once')
        for row in candidates:
            if (row['source'] != 'supplemental_prefix' or row.get('authoritative_baseline')
                    or row['candidate_id'] != _digest([review.input_id, row['fit'], row['evidence']])
                    or row['review_outcome'] != outcomes[row['candidate_id']]):
                raise ValueError('prefix candidate identity or outcome disagrees with report')
        if review.review_method is None and any(v != 'unreviewed' for v in outcomes.values()):
            raise ValueError('reviewed outcomes require review_method')
    except (KeyError, TypeError) as exc:
        raise ValueError('require a complete reconcile-prefix report') from exc
    pts = _source_frame_pts(video)
    times = [p - pts[0] for p in pts]
    epoch = inputs.get('first_source_pts_s')
    if (type(inputs.get('frames')) is not int or inputs['frames'] != len(pts)
            or type(epoch) not in (int, float) or not math.isfinite(epoch)
            or abs(epoch-pts[0]) > 1e-6):
        raise ValueError('prefix report disagrees with native source clock')
    mapping = None
    export_video, export_hash, offset = video, source_hash, 0.
    export_times = times
    receipt_raw = None
    if parent_video is not None:
        from juggletrack.data.parent_source import verify_parent_source

        receipt_raw = Path(sample_receipt).read_bytes()
        mapping = verify_parent_source(video, sample_receipt, parent_video)
        export_video, export_hash = Path(parent_video), mapping.source_sha256
        offset = mapping.source_session_offset_s
        export_times = [f.source_t for f in mapping.frames]
    windows = []
    for row in candidates:
        contact, issued, frame = row.get('estimated_event_t'), row.get('issued_t'), row.get('issued_frame')
        if (any(type(t) not in (int, float) or not math.isfinite(t) for t in (contact, issued))
                or not 0 <= contact <= issued <= times[-1] + 1e-6
                or type(frame) is not int or not 0 <= frame < len(times)
                or abs(times[frame]-issued) > 1e-6):
            raise ValueError('prefix candidate has invalid contact or native issue clock')
        fit = row['fit']
        if not isinstance(fit, dict):
            raise ValueError('prefix candidate needs an observed fit object')
        span = [fit.get('t_start'), fit.get('t_end')]
        if (any(type(t) not in (int, float) or not math.isfinite(t) for t in span)
                or not 0 <= span[0] <= span[1] <= issued+1e-6):
            raise ValueError('prefix candidate needs finite ordered observed fit times')
        if not isinstance(row.get('evidence'), dict):
            raise ValueError('prefix candidate needs an evidence object')
        support_frames = row['evidence'].get('supplemental_frames', [])
        if (not isinstance(support_frames, list)
                or any(type(i) is not int or not 0 <= i < len(times) for i in support_frames)):
            raise ValueError('candidate support must name valid sampled frame indices')
        target = contact + offset
        export_frame = mapping.sampled_frames[frame].source_frame_idx if mapping else frame
        first = bisect.bisect_left(export_times, target-before-1e-9)
        last = bisect.bisect_right(export_times, target+after+1e-9)-1
        if first > last:
            raise ValueError('no source frame in contact window; increase before/after')
        selected = set(range(first, last+1)) | {export_frame}
        if len(selected) > max_frames:
            raise ValueError('candidate window exceeds max_frames; shorten it or increase the cap')
        windows.append((first, last, export_frame))
    # Exclusive creation also refuses symlinks, existing reviews and input paths.
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    try:
        selected = set()
        for first, last, issue in windows:
            selected.update(range(first, last+1))
            selected.add(issue)
        export_pts = [f.source_pts_s for f in mapping.frames] if mapping else pts
        shared = export_native_frames(export_video, out / 'frames', selected,
                                      source_pts=export_pts, expected_sha256=export_hash)
        entries = []
        for i, (row, (first, last, issued_frame)) in enumerate(zip(candidates, windows)):
            folder = f'candidate-{i+1:03d}'
            (out / folder).mkdir(mode=0o700)
            selected = sorted(set(range(first, last+1)) | {issued_frame})
            target = row['estimated_event_t']+offset
            frames = [{**shared['frames'][idx],
                       'image': '../frames/'+shared['frames'][idx]['image'],
                       'offset_s': export_times[idx]-target} for idx in selected]
            nearest = min(frames, key=lambda f: abs(f['offset_s']))['frame_idx']
            extras = [issued_frame] if not first <= issued_frame <= last else []
            native = dict(schema_version=1, source_sha256=export_hash,
                          clock='session_seconds_zero_at_first_source_pts',
                          timestamp_mode='ffprobe_frame_pts_no_fallback',
                          source_pts_offset_s=export_pts[0],
                          frame_index='zero_based_decoded_source', nearest_frame_idx=nearest,
                          target_t=target, target_source_pts_s=target+export_pts[0],
                          before_s=None, after_s=None, width=shared['width'], height=shared['height'],
                          selection_mode='inclusive_decoded_frame_range',
                          requested_frames=[first, last], frames=frames)
            if extras:
                native['included_frames'] = extras
            (out / folder / 'manifest.json').write_text(
                json.dumps(native, indent=2, allow_nan=False)+'\n')
            _write_source_review_page(out / folder, native)
            support = set((row.get('evidence') or {}).get('supplemental_frames', []))
            for f in native['frames']:
                sample_idx = (mapping.frames[f['frame_idx']].sample_frame_idx
                              if mapping else f['frame_idx'])
                f.update(sample_frame_idx=sample_idx,
                         sample_t=f['t']-offset,
                         sample_observation=sample_idx is not None,
                         candidate_support=sample_idx in support)
            entries.append(dict(candidate=row, directory=folder, context_frames=[first, last],
                                review_contact_t=row['estimated_event_t']+offset,
                                review_issue_t=row['issued_t']+offset,
                                review_issue_frame=issued_frame,
                                frames=native['frames']))
        manifest = dict(schema_version=1, kind='prefix_native_source_review',
                        source_sha256=export_hash, report_source_sha256=source_hash,
                        parent_source=mapping is not None,
                        source_session_offset_s=offset, report_sha256=hashlib.sha256(raw).hexdigest(),
                        source_pts_offset_s=(mapping.source_first_pts_s if mapping else pts[0]),
                        before_s=before, after_s=after,
                        review=review.model_dump(), candidates=entries)
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
        template = Path(__file__).with_name('prefix_gallery.html').read_text()
        (out / 'index.html').write_text(template.replace('<!--DATA-->',
            json.dumps(manifest, allow_nan=False).replace('<', '\\u003c')))
        if sha256_file(video) != source_hash or report.read_bytes() != raw:
            raise ValueError('review input changed during export')
        if mapping is not None and (sha256_file(export_video) != export_hash
                or Path(sample_receipt).read_bytes() != receipt_raw):
            raise ValueError('parent source or receipt changed during export')
        return manifest
    except BaseException:
        shutil.rmtree(out)
        raise
