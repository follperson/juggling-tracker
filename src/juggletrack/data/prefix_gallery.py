"""Private, offline source-frame review of content-bound prefix proposals."""
from __future__ import annotations

import bisect
import hashlib
import re
import json
import math
import shutil
from pathlib import Path

from juggletrack.data.review import _source_frame_pts, export_source_review
from juggletrack.pipeline.prefix_review import PrefixReview, _digest
from juggletrack.pipeline.source_binding import sha256_file


def export_prefix_review(video: Path, report: Path, out: Path, *, before: float = .8,
                         after: float = .7, max_frames: int = 120) -> dict:
    """Export consecutive originals around contact, plus the separate issue frame.

    No image is annotated, resized or subsampled. Reviewed decisions are carried
    through explicitly; new reports start with every candidate unreviewed.
    """
    video, report, out = map(Path, (video, report, out))
    if (any(type(t) not in (int, float) or not math.isfinite(t) or t < 0
            for t in (before, after)) or type(max_frames) is not int or max_frames < 1):
        raise ValueError('require finite nonnegative windows and a positive frame cap')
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
    if inputs.get('frames') != len(pts) or abs(inputs.get('first_source_pts_s', math.inf)-pts[0]) > 1e-6:
        raise ValueError('prefix report disagrees with native source clock')
    windows = []
    for row in candidates:
        contact, issued, frame = row.get('estimated_event_t'), row.get('issued_t'), row.get('issued_frame')
        if (any(type(t) not in (int, float) or not math.isfinite(t) for t in (contact, issued))
                or not 0 <= contact <= issued <= times[-1] + 1e-6
                or type(frame) is not int or not 0 <= frame < len(times)
                or abs(times[frame]-issued) > 1e-6):
            raise ValueError('prefix candidate has invalid contact or native issue clock')
        first = bisect.bisect_left(times, contact-before-1e-9)
        last = bisect.bisect_right(times, contact+after+1e-9)-1
        if first > last:
            raise ValueError('no source frame in contact window; increase before/after')
        windows.append((first, last, frame))
    # Exclusive creation also refuses symlinks, existing reviews and input paths.
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    try:
        entries = []
        for i, (row, (first, last, issued_frame)) in enumerate(zip(candidates, windows)):
            folder = f'candidate-{i+1:03d}'
            native = export_source_review(video, out / folder, frames=(first, last),
                                          include_frames=(issued_frame,), max_frames=max_frames)
            if native['source_sha256'] != source_hash:
                raise ValueError('source changed during export')
            entries.append(dict(candidate=row, directory=folder, context_frames=[first, last],
                                frames=native['frames']))
        manifest = dict(schema_version=1, kind='prefix_native_source_review',
                        source_sha256=source_hash, report_sha256=hashlib.sha256(raw).hexdigest(),
                        source_pts_offset_s=pts[0], before_s=before, after_s=after,
                        review=review.model_dump(), candidates=entries)
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
        template = Path(__file__).with_name('prefix_gallery.html').read_text()
        (out / 'index.html').write_text(template.replace('<!--DATA-->',
            json.dumps(manifest, allow_nan=False).replace('<', '\\u003c')))
        if sha256_file(video) != source_hash or report.read_bytes() != raw:
            raise ValueError('review input changed during export')
        return manifest
    except BaseException:
        shutil.rmtree(out)
        raise
