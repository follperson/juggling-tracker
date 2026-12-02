"""Fixed coordinate cue comparison on predeclared source-reviewed frame cohorts.

Overlapping ball-frame targets require distinct, source-marked receiving-hand identities.
"""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from juggletrack.data.review import _source_frame_pts
from juggletrack.eval.focal_track import VISIBLE_STATES, _checked_review
from juggletrack.eval.reception_separation import separation_trace
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.video.reader import VideoReader

CUES = ('downward_separating', 'baseline_ball_down', 'ball_only_down')
NATIVE_PTS_TOLERANCE_S = 1e-6


class _Case(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)
    video: str = Field(min_length=1)
    manifest: str = Field(min_length=1)
    review: str = Field(min_length=1)
    session: str = Field(min_length=1)
    split: Literal['development', 'holdout']
    ball_error_px: float | None = Field(default=None, ge=0)
    palm_error_px: float | None = Field(default=None, ge=0)

    @field_validator('session')
    @classmethod
    def normalized_session(cls, value):
        value = unicodedata.normalize('NFC', ' '.join(value.split()).casefold())
        if not value:
            raise ValueError('session must name a recording session group')
        return value


class _Study(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    schema_version: Literal[1]
    cases: list[_Case] = Field(min_length=1)

    @field_validator('schema_version', mode='before')
    @classmethod
    def integer_version(cls, value):
        if type(value) is not int:
            raise ValueError('schema_version must be integer 1')
        return value


def _parse_study(payload, study_path):
    try:
        return _Study.model_validate_json(payload)
    except ValidationError as exc:
        for error in exc.errors():
            location = error['loc']
            if len(location) >= 2 and location[0] == 'cases' and isinstance(location[1], int):
                index = location[1]
                case = json.loads(payload)['cases'][index]
                label = case.get('review') if isinstance(case, dict) else None
                label = ((study_path.parent / label).resolve() if isinstance(label, str)
                         else '<missing review path>')
                raise ValueError(f'case {index + 1} review {label}: {exc}') from exc
        raise


def _summary(rows):
    result = {}
    for cue in CUES:
        result[cue] = {}
        for state in ('held', 'falling'):
            selected = [row[cue] for row in rows if row['reference_state'] == state]
            assessed = sum(value is not None for value in selected)
            result[cue][state] = dict(
                targets=len(selected), assessed=assessed,
                abstentions=len(selected) - assessed,
                flagged=sum(value is True for value in selected),
                unflagged=sum(value is False for value in selected))
    return result


def _file_identity(path):
    """Detect replacement/content metadata changes without treating reads as writes."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _verify_native_source(video, review, video_digests, sources, signatures):
    """Hash each path once and verify reviewed dimensions/PTS against its native source."""
    if video not in video_digests:
        signature = signatures[video] = _file_identity(video)
        video_digests[video] = sha256_file(video)
        if _file_identity(video) != signature:
            raise ValueError('source changed during hashing')
    digest = video_digests[video]
    if digest != review.source_sha256:
        raise ValueError('video SHA256 differs from review source')
    if digest not in sources:
        signature = _file_identity(video)
        pts = _source_frame_pts(video)
        with VideoReader(video) as reader:
            width, height = reader.info.width, reader.info.height
        if _file_identity(video) != signature:
            raise ValueError('source changed during source verification')
        sources[digest] = dict(pts=pts, width=width, height=height)
    source = sources[digest]
    if (source['width'], source['height']) != (review.width, review.height):
        raise ValueError('review dimensions differ from displayed source dimensions')
    pts = source['pts']
    if abs(pts[0] - review.source_pts_offset_s) > NATIVE_PTS_TOLERANCE_S:
        raise ValueError('review source PTS epoch differs from native source')
    for frame in review.frames:
        if (frame.frame_idx >= len(pts)
                or abs(pts[frame.frame_idx]-frame.source_pts_s) > NATIVE_PTS_TOLERANCE_S):
            raise ValueError(f'review native PTS differs at frame {frame.frame_idx}')
    return digest


def _distinct_ball_targets(left, right):
    if left['focal_id'] == right['focal_id']:
        return False
    if {left['hand'], right['hand']} != {'screen_left', 'screen_right'}:
        return False
    radii = left['error_px'], right['error_px']
    if any(radius is None or not math.isfinite(radius) or radius <= 0 for radius in radii):
        return False
    return math.dist(left['center_px'], right['center_px']) > sum(radii)


def _register_targets(review, ball_error_px, previous_frames, context):
    """Count each focal ball-frame once; require positive spatial evidence for overlaps."""
    for frame in review.frames:
        if frame.state not in ('held', 'falling'):
            continue
        target = dict(focal_id=review.focal_id, hand=review.receiving_hand,
                      center_px=(frame.center.x * review.width, frame.center.y * review.height),
                      error_px=ball_error_px, context=context)
        previous_targets = previous_frames.setdefault(frame.frame_idx, [])
        for previous in previous_targets:
            if not _distinct_ball_targets(previous, target):
                raise ValueError(
                    f'overlapping same-source scored target frames require distinct focal IDs, '
                    f'opposite known receiving hands, positive finite ball error radii and '
                    f'disjoint native-pixel uncertainty discs; frame {frame.frame_idx} '
                    f'conflicts with {previous["context"]}')
        previous_targets.append(target)


def _score_case(index, case, video, manifest, labels, review, hashes):
    """Build source-pixel inputs and retain the existing per-frame cue report."""
    digest = review.source_sha256

    def point(center, error):
        return (dict(x_px=center.x*review.width, y_px=center.y*review.height,
                     error_px=error) if center is not None else None)

    document = dict(schema_version=1, source_sha256=digest, width=review.width,
                    height=review.height, clock=review.clock, focal_id=review.focal_id,
                    source_pts_offset_s=review.source_pts_offset_s, frames=[
        dict(frame_idx=f.frame_idx, t=f.t, source_pts_s=f.source_pts_s,
             ball=point(f.center if f.state in VISIBLE_STATES else None, case.ball_error_px),
             palm=point(f.palm.center if review.receiving_hand != 'unknown' else None,
                        case.palm_error_px)) for f in review.frames])
    trace = separation_trace(document)
    # A stationary exact origin makes the existing fixed baseline depend only
    # on observed ball coordinates and their bounds. Its independent history
    # survives missing/unknown hands; uncertain ball coordinates still reset it.
    ball_document = dict(document, frames=[dict(f, palm=dict(x_px=0., y_px=0., error_px=0.))
                                           for f in document['frames']])
    ball_trace = separation_trace(ball_document)
    coordinate_hash = hashlib.sha256(json.dumps(document, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    rows = []
    for mark, coordinate, row, ball_row in zip(
            review.frames, document['frames'], trace['frames'], ball_trace['frames'], strict=True):
        row.update(case_index=index, source_sha256=digest, session=case.session,
                   split=case.split, focal_id=review.focal_id, reference_state=mark.state,
                   target=mark.state in ('held', 'falling'),
                   receiving_hand=review.receiving_hand, palm_state=mark.palm.state,
                   manifest_sha256=hashes[manifest], review_sha256=hashes[labels],
                   coordinates_sha256=coordinate_hash,
                   ball=coordinate['ball'], palm=coordinate['palm'],
                   ball_only_down=ball_row['baseline_ball_down'],
                   ball_only_status=ball_row['status'],
                   ball_only_anchor_frame=ball_row['anchor_frame'],
                   ball_only_anchor_t=ball_row.get('anchor_t'),
                   ball_only_down_lower_px=ball_row['ball_down_lower_px'])
        rows.append(row)
    return dict(case_index=index, video=str(video), manifest=str(manifest),
        review=str(labels), source_sha256=digest, session=case.session, split=case.split,
        focal_id=review.focal_id, review_method=review.review_method,
        width=review.width, height=review.height, clock=review.clock,
        source_pts_offset_s=review.source_pts_offset_s, rule=trace['rule'],
        manifest_sha256=hashes[manifest], review_sha256=hashes[labels],
        coordinates_sha256=coordinate_hash, ball_error_px=case.ball_error_px,
        palm_error_px=case.palm_error_px, summary=_summary(rows), frames=rows)


def reception_benchmark(study_path: Path, *, out: Path | None = None) -> dict:
    """Read each review once, bind original native PTS, then run the unchanged cues.

    A null bound abstains. Held is negative and falling positive; airborne and
    other states never enter target denominators. Definite airborne positions
    remain eligible causal history. baseline_ball_down uses paired availability;
    ball_only_down has its own ball-only history and ignores palm availability.
    This measures frame cues, not event accuracy.
    """
    study_path = Path(study_path).resolve()
    payload = study_path.read_bytes()
    study = _parse_study(payload, study_path)
    inputs = {study_path}
    resolved = []
    for case in study.cases:
        paths = [(study_path.parent / getattr(case, name)).resolve()
                 for name in ('video', 'manifest', 'review')]
        inputs.update(paths)
        resolved.append((case, *paths))
    if out is not None:
        out = Path(out)
        if out.exists() or out.is_symlink():
            raise ValueError('output must be a new file')
        if out.resolve() in inputs:
            raise ValueError('output must not overwrite an input')

    snapshots, video_digests, sources, signatures = {}, {}, {}, {}
    splits, session_splits, source_sessions, scored_frames = {}, {}, {}, {}
    reviewed_inputs = set()
    results, rows_by_recording, video_contexts = [], {}, {}
    rows_by_split = {split: [] for split in ('development', 'holdout')}
    for index, (case, video, manifest, labels) in enumerate(resolved):
        context = f'case {index + 1} review {labels}'
        video_contexts.setdefault(video, context)
        try:
            _, review, hashes = _checked_review(manifest, labels, snapshots=snapshots)
            if review.schema_version != 2 or review.review_method not in ('human', 'model_assisted'):
                raise ValueError('require version 2 real human or model_assisted paired reviews')
            digest = _verify_native_source(video, review, video_digests, sources, signatures)
            if splits.setdefault(digest, case.split) != case.split:
                raise ValueError('same source recording cannot cross splits')
            if session_splits.setdefault(case.session, case.split) != case.split:
                raise ValueError('same session group cannot cross splits')
            if source_sessions.setdefault(digest, case.session) != case.session:
                raise ValueError('same source recording must use one session group')
            if hashes[labels] in reviewed_inputs:
                raise ValueError('exact duplicate reviewed input is forbidden, including zero-target reviews')
            reviewed_inputs.add(hashes[labels])
            _register_targets(review, case.ball_error_px, scored_frames.setdefault(digest, {}),
                              context)

            result = _score_case(index, case, video, manifest, labels, review, hashes)
            results.append(result)
            rows_by_recording.setdefault(digest, []).extend(result['frames'])
            rows_by_split[case.split].extend(result['frames'])
        except (ValueError, OSError) as exc:
            raise ValueError(f'{context}: {exc}') from exc
    for video, signature in signatures.items():
        try:
            if _file_identity(video) != signature:
                raise ValueError('source changed during benchmark')
        except (ValueError, OSError) as exc:
            raise ValueError(f'{video_contexts[video]}: {exc}') from exc
    return dict(schema_version=1, purpose='predeclared_frame_cue_comparison_not_event_accuracy',
        metric_unit='reviewed_ball_frame',
        native_pts_tolerance_s=NATIVE_PTS_TOLERANCE_S,
        study_sha256=hashlib.sha256(payload).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cue_script_sha256=hashlib.sha256(Path(__file__).with_name('reception_separation.py').read_bytes()).hexdigest(),
        rule={k: v for k, v in results[-1]['rule'].items() if k != 'threshold_px'},
        reference=dict(negative='held', positive='falling', other_states='not_targets'),
        cue_semantics=dict(
            downward_separating='Relative radial growth and downward separation; paired ball/palm history.',
            baseline_ball_down='Ball downward displacement; same paired availability/history as relative cue.',
            ball_only_down='Ball downward displacement; independent ball-only history, ignores palm/hand availability.'),
        overlap_policy='Gallery context may overlap. Same-source target frames may score distinct '
                       'focals only with opposite known receiving hands, positive finite declared '
                       'ball error radii and disjoint native-pixel uncertainty discs (distance > '
                       'sum of radii). Reject aliases, repeated focal ball-frames and exact duplicate inputs.',
        limitations='Uncalibrated manual coordinate bounds; correlated frames and selected reviews. '
                    'Split labels are declarations, not proof of independent untouched data. '
                    'No event or generalization accuracy claim; no counts changed.',
        by_split={split: _summary(rows) for split, rows in rows_by_split.items()},
        by_recording={sha: dict(split=splits[sha],
            sessions=[source_sessions[sha]], summary=_summary(rows_by_recording[sha]))
            for sha in sources},
        cases=results)
