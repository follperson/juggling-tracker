#!/usr/bin/env python3
"""Compare the fitted trajectories and issue times in two saved live catch ledgers."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from juggletrack.eval.catch_ledger import (
    color_context, evidence_key, geometry_key, parse_ledger, validate_clock_mapping,
)


def load_ledger(path):
    return parse_ledger(Path(path).read_bytes())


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
        has_color, color_key = color_context(data)
        for index, row in enumerate(block['confirmations'], 1):
            evidence, reason = evidence_key(row, has_color=has_color, color_key=color_key)
            if reason:
                unavailable[side].append(dict(index=index, reason=reason))
                continue
            key = (geometry_key(row['fit']), evidence,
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
