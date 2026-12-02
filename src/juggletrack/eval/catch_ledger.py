"""Read source-bound confirmation ledgers and compare their observed fitted geometry."""
from __future__ import annotations

from collections import defaultdict
import json
import math
import re

from pydantic import ValidationError

from juggletrack.detect.registered import BallProfile


GEOMETRY = ('t_start', 't_end', 'ay', 'by', 'cy', 'bx', 'cx')
CLOCK_TOLERANCE = 1e-5
COLOR_METADATA = ('color_enrollment', 'live_recovery_profiles', 'live_recovery_after',
                  'live_recovery_clock')


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_clock_mapping(rows):
    """Require a common epoch and a consistent, strictly ordered native frame map."""
    frames = defaultdict(list)
    offsets = []
    for row in rows:
        frames[row['frame_idx']].append(row['source_pts_s'])
        offsets.append(row['source_pts_s'] - row['state_t'])
    if offsets and max(offsets) - min(offsets) > CLOCK_TOLERANCE:
        raise ValueError('incompatible source-relative/native clocks')
    previous_pts = None
    for frame, pts in sorted(frames.items()):
        if max(pts) - min(pts) > CLOCK_TOLERANCE:
            raise ValueError(f'issue frame {frame}: conflicting native PTS')
        if previous_pts is not None and min(pts) <= previous_pts:
            raise ValueError('different issue frames require strictly increasing native PTS')
        previous_pts = max(pts)


def valid_profile(profile):
    try:
        BallProfile.model_validate(profile)
    except ValidationError:
        return False
    return True


def portable_metadata(value):
    """Keep saved evidence, excluding source/path-only machine metadata."""
    if isinstance(value, dict):
        return {k: portable_metadata(v) for k, v in value.items()
                if k not in ('source', 'path', 'paths') and not k.endswith(('_path', '_paths'))}
    if isinstance(value, list):
        return [portable_metadata(v) for v in value]
    return value


def color_signature(data, block):
    # The outer enrollment receipt adds source and detector provenance to the
    # copy inside catch_events. Their shared fields describe the same enrollment.
    provenance = {}
    for key in COLOR_METADATA:
        outer = portable_metadata(data.get(key))
        inner = portable_metadata(block.get(key))
        if key in data and key in block:
            if key == 'color_enrollment' and isinstance(outer, dict) and isinstance(inner, dict):
                if any(outer.get(k) != v for k, v in inner.items()):
                    return None
            elif outer != inner:
                return None
        provenance[key] = outer if key in data else inner
    profiles, enrollment = provenance['live_recovery_profiles'], provenance['color_enrollment']
    has_profiles = isinstance(profiles, list) and bool(profiles) and all(map(valid_profile, profiles))
    if profiles is not None and not has_profiles:
        return None
    if enrollment is not None:
        if (not isinstance(enrollment, dict) or type(enrollment.get('schema_version')) is not int
                or enrollment['schema_version'] != 1 or enrollment.get('status') != 'active'
                or enrollment.get('kind') != 'streaming_prefix_flight_appearance_bank'
                or enrollment.get('clock') != 'live_source_relative_seconds'
                or not finite(enrollment.get('before')) or enrollment['before'] < 0
                or not finite(enrollment.get('activation_t'))
                or enrollment['activation_t'] < enrollment['before']
                or not isinstance(enrollment.get('profiles'), list) or not enrollment['profiles']
                or not isinstance(enrollment.get('samples'), list) or not enrollment['samples']):
            return None
        for sample in enrollment['samples']:
            if (not isinstance(sample, dict) or not valid_profile(sample.get('profile'))
                    or type(sample.get('frame_idx')) is not int or sample['frame_idx'] < 0
                    or not finite(sample.get('t')) or sample['t'] < 0):
                return None
        for item in enrollment['profiles']:
            if (not isinstance(item, dict) or not valid_profile(item.get('profile'))
                    or not isinstance(item.get('sample_indices'), list) or not item['sample_indices']
                    or any(type(i) is not int or not 0 <= i < len(enrollment['samples'])
                           for i in item['sample_indices'])):
                return None
    elif not has_profiles:
        return None
    if has_profiles and (not finite(provenance['live_recovery_after'])
                         or provenance['live_recovery_after'] < 0
                         or provenance['live_recovery_clock'] != 'live_source_relative_seconds'):
        return None
    try:
        return json.dumps(provenance, sort_keys=True, allow_nan=False)
    except (ValueError, TypeError):
        return None


def geometry_key(fit: dict) -> tuple:
    return tuple(fit[name] for name in GEOMETRY)


def color_context(data: dict) -> tuple[bool, str | None]:
    block = data['catch_events']
    has_color = (any(k in data or k in block for k in COLOR_METADATA)
                 or 'color_enrollment_status' in data or 'supplemental_cohorts_completed' in data)
    return has_color, color_signature(data, block) if has_color else None


def evidence_key(row: dict, *, has_color: bool, color_key: str | None) -> tuple[str, str | None]:
    """Return a comparable evidence source or the reason this row cannot be matched."""
    evidence = row.get('evidence_source')
    if row.get('fit') is None:
        return '', 'missing_fit'
    if (has_color or 'evidence_source' in row) and not isinstance(evidence, str):
        return '', 'missing_color_provenance'
    if evidence not in (None, 'primary', 'registered_color_cohort'):
        return '', 'unknown_evidence_source'
    if evidence == 'registered_color_cohort' and color_key is None:
        return '', 'missing_color_provenance'
    return evidence or 'primary', None


def parse_ledger(raw: bytes, *, native_pts: list[float] | None = None) -> dict:
    """Read a complete saved ledger, optionally binding its clocks to decoded source frames."""
    data = json.loads(raw)
    block = data.get('catch_events') if isinstance(data, dict) else None
    if (not isinstance(block, dict) or type(block.get('schema_version')) is not int
            or block['schema_version'] != 1 or not isinstance(block.get('config'), dict)
            or not isinstance(block.get('source'), str) or not block['source']
            or not isinstance(block.get('source_sha256'), str)
            or not re.fullmatch('[0-9a-f]{64}', block['source_sha256'])
            or not isinstance(block.get('confirmations'), list)):
        raise ValueError('require schema 1 catch_events with source SHA256, source, config and ledger')
    rows = block['confirmations']
    if type(data.get('catches_total')) is not int or data['catches_total'] != len(rows):
        raise ValueError('catches_total must equal complete confirmation ledger length')
    if not finite(data.get('t')) or data['t'] < 0:
        raise ValueError('require finite nonnegative close-out t')
    if native_pts is not None:
        if not native_pts or not any(
            abs(t - native_pts[0] - data['t']) <= CLOCK_TOLERANCE for t in native_pts
        ):
            raise ValueError('live close-out time disagrees with native source clock')
    previous_frame, previous_t, finalized = -1, -1, False
    for index, row in enumerate(rows, 1):
        if (not isinstance(row, dict) or type(row.get('frame_idx')) is not int
                or row['frame_idx'] < 0 or row['frame_idx'] < previous_frame
                or row.get('clock_mode') != 'file_pts'
                or ((native_pts is None or 'source_pts_mode' in row)
                    and row.get('source_pts_mode') != 'ffprobe_native_frame_pts')
                or row.get('phase') not in ('feed', 'finalize')
                or (finalized and row['phase'] != 'finalize')
                or any(not finite(row.get(k)) for k in
                       ('state_t', 'source_pts_s', 'estimated_event_t', 'x', 'hand_line_y'))
                or not max(0, previous_t) <= row['state_t'] <= data['t'] + 1e-9
                or row['estimated_event_t'] < 0 or not 0 <= row['x'] <= 1
                or not 0 <= row['hand_line_y'] <= 1
                or (row['phase'] == 'finalize' and abs(row['state_t'] - data['t']) > 1e-9)):
            raise ValueError(f'confirmation {index}: invalid native issue clocks, phase or position')
        if native_pts is not None:
            frame_idx = row['frame_idx']
            if (frame_idx >= len(native_pts)
                    or abs(row['source_pts_s'] - native_pts[frame_idx]) > CLOCK_TOLERANCE
                    or abs(row['state_t'] - (native_pts[frame_idx] - native_pts[0])) > CLOCK_TOLERANCE):
                raise ValueError(f'confirmation {index}: disagrees with native source clock')
        if 'source_session_t' in row and (not finite(row['source_session_t'])
                or abs(row['source_session_t'] - row['state_t']) > CLOCK_TOLERANCE):
            raise ValueError(f'confirmation {index}: inconsistent source_session_t')
        fit = row.get('fit')
        # Missing fits are explicit unmatchable evidence; malformed fits are rejected.
        if fit is not None:
            if (not isinstance(fit, dict) or any(not finite(fit.get(k)) for k in GEOMETRY)
                    or type(fit.get('id')) is not int or type(fit.get('n_points')) is not int
                    or fit['n_points'] < 1 or not finite(fit.get('rmse')) or fit['rmse'] < 0
                    or not 0 <= fit['t_start'] <= fit['t_end'] <= row['state_t'] + 1e-9):
                raise ValueError(f'confirmation {index}: malformed fitted arc')
        previous_frame, previous_t = row['frame_idx'], row['state_t']
        finalized = row['phase'] == 'finalize'
    validate_clock_mapping(rows)
    return data
