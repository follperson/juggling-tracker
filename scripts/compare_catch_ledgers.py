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


def _clock_row(index, row):
    fit = row.get('fit')
    return dict(index=index, estimated_event_t=row['estimated_event_t'],
                frame_idx=row['frame_idx'], phase=row['phase'],
                source_pts_s=row['source_pts_s'], state_t=row['state_t'],
                observed_interval_s=[fit['t_start'], fit['t_end']] if fit else None)


def _repeated_feed_issues(old, new, ambiguous):
    """Compare estimates at identical counter updates without resolving fit identity."""
    def by_issue(rows, indices):
        groups = defaultdict(list)
        for index in indices:
            row = rows[index - 1]
            if row['phase'] == 'feed':
                groups[row['frame_idx'], row['state_t'], row['source_pts_s']].append(index)
        return groups

    comparisons = []
    # Each group already shares exact geometry and compatible evidence.
    for group in ambiguous:
        left = by_issue(old, group['old_indices'])
        right = by_issue(new, group['new_indices'])
        for key, indices in left.items():
            candidates = right.get(key, [])
            if len(indices) != 1 or len(candidates) != 1:
                continue
            i, j = indices[0], candidates[0]
            a, b = old[i - 1], new[j - 1]
            comparisons.append(dict(
                old_index=i, new_index=j, old=_clock_row(i, a), new=_clock_row(j, b),
                estimate_delta_s=b['estimated_event_t'] - a['estimated_event_t'],
            ))
    return sorted(comparisons, key=lambda row: row['old_index'])


def _timing_review(old, new, retained, intervals):
    """Keep timing leads separate from the exact geometry regression counts."""
    links = {r['old_index']: (r['new_index'], 'exact_geometry') for r in retained}
    # Test uniqueness before removing exact matches. Two simultaneous fits
    # can otherwise leave a seemingly unique but ambiguous interval behind.
    for key, left in intervals[0].items():
        right = intervals[1].get(key, [])
        if len(left) == len(right) == 1 and left[0] not in links:
            links[left[0]] = (right[0], 'same_interval')

    pairs = []
    for i, (j, basis) in sorted(links.items()):
        a, b = old[i-1], new[j-1]
        both_live = a['phase'] == b['phase'] == 'feed'
        pairs.append(dict(
            old_index=i, new_index=j, basis=basis,
            old=_clock_row(i, a), new=_clock_row(j, b),
            estimate_delta_s=b['estimated_event_t'] - a['estimated_event_t'],
            issue_delta_s=b['source_pts_s'] - a['source_pts_s'] if both_live else None,
        ))
    linked_new = {j for j, _ in links.values()}
    remaining_old = [_clock_row(i, row) for i, row in enumerate(old, 1) if i not in links]
    remaining_new = [_clock_row(j, row) for j, row in enumerate(new, 1) if j not in linked_new]
    return dict(
        pairs=pairs,
        unpaired_old_indices=[r['index'] for r in remaining_old],
        unpaired_new_indices=[r['index'] for r in remaining_new],
        unpaired_old=remaining_old, unpaired_new=remaining_new,
        interpretation='Seconds, new minus old. Only feed confirmations have live issue times. '
        'Same-interval pairs share observed time bounds and evidence context. '
        'They remain unmatched by geometry and need video review for physical identity.',
    )


def compare(old, new):
    a, b = old['catch_events'], new['catch_events']
    if a['source_sha256'] != b['source_sha256']:
        raise ValueError('incompatible source SHA256')
    if abs(old['t'] - new['t']) > 1e-9:
        raise ValueError('incomparable close-out timestamps (different processed horizons)')
    validate_clock_mapping(a['confirmations'] + b['confirmations'])
    groups = [defaultdict(list), defaultdict(list)]
    intervals = [defaultdict(list), defaultdict(list)]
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
            fit = row['fit']
            intervals[side][(fit['t_start'], fit['t_end'], *key[1:])].append(index)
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
    timing = _timing_review(a['confirmations'], b['confirmations'], retained, intervals)
    timing['repeated_feed_issues'] = _repeated_feed_issues(
        a['confirmations'], b['confirmations'], ambiguous)
    return dict(schema_version=1, source_sha256=a['source_sha256'], close_out_t=old['t'],
                old_count=len(a['confirmations']), new_count=len(b['confirmations']),
                retained_geometry_count=retained_count, uniquely_retained=retained,
                ambiguous_repeated_geometries=ambiguous,
                unmatched_old_indices=unmatched[0], unmatched_new_indices=unmatched[1],
                unmatched_old_count=len(a['confirmations'])-retained_count,
                unmatched_new_count=len(b['confirmations'])-retained_count,
                unmatchable_old=unavailable[0], unmatchable_new=unavailable[1],
                timing_review=timing,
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
