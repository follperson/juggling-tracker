"""Source-only packages for reviewing physical-loss trial boundaries."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

from juggletrack.data.review import export_source_review
from juggletrack.eval.drop_warning import _checked_source_marks, _checked_trials


def strict_json_object(raw: bytes, *, label: str) -> dict:
    """Parse one JSON object, rejecting duplicate keys and nonfinite numbers."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'duplicate JSON key: {key}')
            result[key] = value
        return result

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f'nonfinite JSON number: {value}')
        return number

    try:
        value = json.loads(raw, object_pairs_hook=unique, parse_float=finite_float,
                           parse_constant=finite_float)
    except ValueError as exc:
        raise ValueError(f'{label}: {exc}') from exc
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be a JSON object')
    return value


def _validated_review(review: dict, source_hash: str, pts: list[float], size: list[int]) -> None:
    if type(review.get('schema_version')) is not int or review['schema_version'] != 1:
        raise ValueError('resume review requires schema_version 1')
    if review.get('source_sha256') != source_hash:
        raise ValueError('resume review source SHA-256 does not match the video')
    if review.get('review_method') not in ('human', 'model_assisted'):
        raise ValueError('resume review_method must be human or model_assisted')
    if 'use' in review and (not isinstance(review['use'], str) or not review['use'].strip()):
        raise ValueError('resume use must be a nonempty string when present')
    if 'source_size' in review and (not isinstance(review['source_size'], list)
            or any(type(v) is not int for v in review['source_size'])
            or review['source_size'] != size):
        raise ValueError('resume source dimensions disagree with decoded video')
    for key, expected in (('source_width_px', size[0]), ('source_height_px', size[1]),
                          ('source_frame_count', len(pts))):
        if key in review and (type(review[key]) is not int or review[key] != expected):
            raise ValueError(f'resume {key} disagrees with decoded video')
    if 'full_source_pts_s' in review and review['full_source_pts_s'] != pts:
        raise ValueError('resume source timestamps disagree with video')
    trials = review.get('trials')
    if not isinstance(trials, list):
        raise ValueError('resume trials must be a list')
    # Empty drafts are valid packages. Every nonempty review is validated against
    # the entire video, including trials and marks outside this export window.
    if trials:
        _checked_trials(pts, trials)
        _checked_source_marks(trials, size, len(pts))


def export_warning_review(video: Path, out: Path, *, frames: tuple[int, int],
                          resume: Path | None = None, max_frames: int = 120,
                          review_method: str = 'human') -> dict:
    """Export consecutive original pixels and a self-contained offline trial editor.

    No detector or saved engine output participates in selecting or labeling frames.
    An existing review retains its full-source trials and provenance on resume.
    """
    video, out = Path(video), Path(out)
    if review_method not in ('human', 'model_assisted'):
        raise ValueError('review_method must be human or model_assisted')
    if (len(frames) != 2 or any(type(f) is not int or f < 0 for f in frames)
            or frames[1] < frames[0]):
        raise ValueError('frames require an inclusive nonnegative FIRST LAST range')
    if type(max_frames) is not int or max_frames < 1:
        raise ValueError('max_frames must be a positive integer')
    if frames[1] - frames[0] + 1 > max_frames:
        raise ValueError('frame range exceeds max_frames; shorten it or increase the cap')
    # Reject the final symlink (including dangling links) before exclusive creation.
    # Existing workspace parents may legitimately resolve through symlinks.
    if out.is_symlink():
        raise ValueError('output directory must not be a symlink')
    if out.exists():
        raise ValueError('output must be a new directory')
    raw = Path(resume).read_bytes() if resume is not None else None
    review = strict_json_object(raw, label='resume review') if raw is not None else None

    source_frame_count = 0
    size = []

    def validate_source(source_hash, pts, dimensions):
        nonlocal review, source_frame_count, size
        if (len(pts) < 2 or any(type(t) not in (int, float) or not math.isfinite(t) for t in pts)
                or any(b <= a for a, b in zip(pts, pts[1:]))):
            raise ValueError('native PTS must be finite and strictly increasing (at least two frames)')
        source_frame_count = len(pts)
        size = list(dimensions)
        if review is None:
            review = dict(schema_version=1, source_sha256=source_hash,
                          review_method=review_method, trials=[])
        _validated_review(review, source_hash, pts, size)
        if review_method == 'model_assisted':
            review['review_method'] = review_method
        review['source_size'] = size
        review['source_frame_count'] = source_frame_count

    # Exclusive creation and callback validation precede pixel writes. The source
    # exporter binds metadata and decode with its own pre/post hashes and owns
    # cleanup when validation or decoding fails.
    manifest = export_source_review(video, out, frames=frames, max_frames=max_frames,
                                    source_validator=validate_source)
    try:
        manifest.update(kind='warning_trial_source_review', source_frame_count=source_frame_count,
                        source_size=size,
                        resume_sha256=hashlib.sha256(raw).hexdigest() if raw is not None else None)
        payload = dict(manifest=manifest, review=review)
        # Escaping '<' prevents an annotation containing </script> from ending the
        # application/json element. U+2028/U+2029 are escaped by ensure_ascii.
        encoded = json.dumps(payload, allow_nan=False).replace('<', '\\u003c')
        template = Path(__file__).with_name('warning_review.html').read_text(encoding='utf-8')
        if template.count('__WARNING_REVIEW_DATA__') != 1:
            raise ValueError('warning review page must contain one data placeholder')
        (out / 'index.html').write_text(template.replace('__WARNING_REVIEW_DATA__', encoded),
                                       encoding='utf-8')
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n',
                                          encoding='utf-8')
        (out / 'review.json').write_text(json.dumps(review, indent=2, allow_nan=False) + '\n',
                                        encoding='utf-8')
        if resume is not None and Path(resume).read_bytes() != raw:
            raise ValueError('resume review changed during export')
        return manifest
    except BaseException:
        shutil.rmtree(out)
        raise
