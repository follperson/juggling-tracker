#!/usr/bin/env python3
"""Compare the fitted trajectories and issue times in two saved live catch ledgers."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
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


def load_ledger(path):
    data = json.loads(Path(path).read_text())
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
    previous_frame, previous_t, finalized = -1, -1, False
    for index, row in enumerate(rows, 1):
        if (not isinstance(row, dict) or type(row.get('frame_idx')) is not int
                or row['frame_idx'] < 0 or row['frame_idx'] < previous_frame
                or row.get('clock_mode') != 'file_pts'
                or row.get('source_pts_mode') != 'ffprobe_native_frame_pts'
                or row.get('phase') not in ('feed', 'finalize')
                or (finalized and row['phase'] != 'finalize')
                or any(not finite(row.get(k)) for k in
                       ('state_t', 'source_pts_s', 'estimated_event_t', 'x', 'hand_line_y'))
                or not max(0, previous_t) <= row['state_t'] <= data['t'] + 1e-9
                or row['estimated_event_t'] < 0 or not 0 <= row['x'] <= 1
                or not 0 <= row['hand_line_y'] <= 1
                or (row['phase'] == 'finalize' and abs(row['state_t'] - data['t']) > 1e-9)):
            raise ValueError(f'confirmation {index}: invalid native issue clocks, phase or position')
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


def compare(old, new):
    a, b = old['catch_events'], new['catch_events']
    if a['source_sha256'] != b['source_sha256']:
        raise ValueError('incompatible source SHA256')
    if abs(old['t'] - new['t']) > 1e-9:
        raise ValueError('incomparable close-out timestamps (different processed horizons)')
    validate_clock_mapping(a['confirmations'] + b['confirmations'])
    groups = [defaultdict(list), defaultdict(list)]
    unavailable = [[], []]
    for side, (data, block) in enumerate(((old, a), (new, b))):
        color = (any(k in data or k in block for k in COLOR_METADATA)
                 or 'color_enrollment_status' in data or 'supplemental_cohorts_completed' in data)
        color_key = color_signature(data, block)
        for index, row in enumerate(block['confirmations'], 1):
            reason = None
            evidence = row.get('evidence_source')
            if row.get('fit') is None:
                reason = 'missing_fit'
            elif (color or 'evidence_source' in row) and not isinstance(evidence, str):
                reason = 'missing_color_provenance'
            elif evidence not in (None, 'primary', 'registered_color_cohort'):
                reason = 'unknown_evidence_source'
            elif evidence == 'registered_color_cohort' and color_key is None:
                reason = 'missing_color_provenance'
            if reason:
                unavailable[side].append(dict(index=index, reason=reason))
                continue
            geometry = tuple(row['fit'][k] for k in GEOMETRY)
            key = (geometry, evidence or 'primary',
                   color_key if evidence == 'registered_color_cohort' else None)
            groups[side][key].append(index)
    retained, ambiguous, unmatched = [], [], [[], []]
    retained_count = 0
    for key in dict.fromkeys([*groups[0], *groups[1]]):
        left, right = groups[0].get(key, []), groups[1].get(key, [])
        if not left or not right:
            unmatched[0].extend(left)
            unmatched[1].extend(right)
        elif len(left) == len(right) == 1:
            x, y = a['confirmations'][left[0]-1], b['confirmations'][right[0]-1]
            issue_keys = ('frame_idx', 'state_t', 'source_pts_s', 'phase')
            retained.append(dict(old_index=left[0], new_index=right[0],
                                 issue_changed=any(x[k] != y[k] for k in issue_keys),
                                 old_issue={k: x[k] for k in issue_keys},
                                 new_issue={k: y[k] for k in issue_keys}))
            retained_count += 1
        else:
            count = min(len(left), len(right))
            retained_count += count
            ambiguous.append(dict(old_indices=left, new_indices=right, retained_count=count,
                                  unmatched_old_count=len(left)-count,
                                  unmatched_new_count=len(right)-count))
    for side in (0, 1):
        unmatched[side].extend(r['index'] for r in unavailable[side])
        unmatched[side].sort()
    return dict(schema_version=1, source_sha256=a['source_sha256'], close_out_t=old['t'],
                old_count=len(a['confirmations']), new_count=len(b['confirmations']),
                retained_geometry_count=retained_count, uniquely_retained=retained,
                ambiguous_repeated_geometries=ambiguous,
                unmatched_old_indices=unmatched[0], unmatched_new_indices=unmatched[1],
                unmatched_old_count=len(a['confirmations'])-retained_count,
                unmatched_new_count=len(b['confirmations'])-retained_count,
                unmatchable_old=unavailable[0], unmatchable_new=unavailable[1],
                interpretation='Exact matches share fitted coefficients and observed time bounds. '
                'A refit can describe the same physical flight. Repeated fits retain multiplicity. '
                'Use the original video to judge an unmatched catch.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old', type=Path)
    parser.add_argument('new', type=Path)
    args = parser.parse_args()
    try:
        result = compare(load_ledger(args.old), load_ledger(args.new))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
