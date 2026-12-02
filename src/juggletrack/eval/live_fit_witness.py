"""Exact fitted-geometry witnesses from a content-bound native live replay ledger."""
from __future__ import annotations

from collections import defaultdict
import hashlib
from pathlib import Path

from juggletrack.eval.catch_ledger import color_context, evidence_key, geometry_key, parse_ledger


def annotate_live_fits(candidates: list[dict], path: Path, digest: str,
                       pts: list[float]) -> dict:
    """Validate the complete ledger, then annotate only exact observed fits.

    Legacy ledgers may omit source_pts_mode/source_session_t. Their clocks still
    have to agree with the actual source frame map; declared modes cannot conflict.
    """
    raw = path.read_bytes()
    data = parse_ledger(raw, native_pts=pts)
    block = data['catch_events']
    if block['source_sha256'] != digest:
        raise ValueError('live session source SHA256 differs from this video')
    rows = block['confirmations']
    close = data['t']
    groups = defaultdict(list)
    unavailable = []
    has_color, color_key = color_context(data)
    for index, row in enumerate(rows, 1):
        evidence, reason = evidence_key(row, has_color=has_color, color_key=color_key)
        if not evidence:
            unavailable.append(dict(confirmation_index=index, reason=reason))
            continue
        groups[geometry_key(row['fit'])].append(dict(
            confirmation_index=index, frame_idx=row['frame_idx'], phase=row['phase'],
            state_t=row['state_t'], source_pts_s=row['source_pts_s'],
            estimated_event_t=row['estimated_event_t'], evidence_source=evidence,
            fit_id=row['fit']['id']))
    bound = set()
    for candidate in candidates:
        matches = groups.get(geometry_key(candidate['arc']), [])
        candidate['live_confirmations'] = matches
        candidate['live_confirmation_ambiguity'] = len(matches) > 1
        bound.update(r['confirmation_index'] for r in matches)
    # Stable ordering does not change window anchors, candidate IDs or deduplication.
    def review_order(candidate):
        confirmations = candidate['live_confirmations']
        during_replay = any(issue['phase'] == 'feed' for issue in confirmations)
        return not during_replay, not confirmations

    candidates.sort(key=review_order)
    omitted = [dict(confirmation_index=r['confirmation_index'], reason='no_eligible_candidate_geometry')
               for group in groups.values() for r in group if r['confirmation_index'] not in bound]
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest(),
                source_sha256=digest, source=block['source'], config=block['config'],
                session_provenance={key: data[key] for key in
                    ('catch_matching', 'color_enrollment', 'live_recovery_profiles',
                     'live_recovery_after', 'live_recovery_clock', 'throws_and_runs_scope')
                    if key in data},
                replay_provenance={key: value for key, value in block.items()
                                   if key not in ('confirmations', 'confirmation_timing', 'config')},
                close_out_t=close, source_duration_s=pts[-1] - pts[0],
                processed_horizon=('partial_source' if close < pts[-1] - pts[0] - 1e-5
                                   else 'full_source'), confirmation_count=len(rows),
                confirmation_index_mode='one_based_confirmation_order',
                matched_confirmation_indices=sorted(bound),
                omitted_confirmations=sorted(omitted, key=lambda r: r['confirmation_index']),
                unbound_confirmations=unavailable,
                limitation='A match identifies the same fitted path during the processed interval. '
                'Check the source frames for hand retention. Repeated confirmations can refer '
                'to one flight. A finalize row was recorded when processing ended.')
