"""Content-bound authoritative live ledgers for experimental prefix replay."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from juggletrack.pipeline.realtime import RealtimeConfig
from juggletrack.types import Arc


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def apply_baseline_session(report: dict, path: Path, *, source_sha256: str,
                           detections_sha256: str, source_pts: list[float]) -> dict:
    """Preserve an authoritative ledger; abstain if raw replay cannot reproduce it.

    Hashes and native timestamps are supplied by the caller's single input read.
    Validation is linear in ledger size and never rehashes the video per catch.
    """
    raw = path.read_bytes()
    data = json.loads(raw)
    block = data.get('catch_events') if isinstance(data, dict) else None
    if (not isinstance(block, dict) or type(block.get('schema_version')) is not int
            or block['schema_version'] != 1 or not isinstance(block.get('source'), str)
            or not block['source'] or not isinstance(block.get('config'), dict)
            or not isinstance(block.get('confirmations'), list)):
        raise ValueError('baseline session needs a schema 1 catch ledger and config')
    if (block.get('source_sha256') != source_sha256
            or block.get('detections_sha256') != detections_sha256):
        raise ValueError('baseline session source or detector SHA256 disagrees with replay inputs')
    config = RealtimeConfig.model_validate(block['config'])
    if (config.catch_matching != 'persistent'
            or data.get('catch_matching', 'persistent') != 'persistent'):
        raise ValueError('baseline session must use persistent catch matching')
    rows = block['confirmations']
    if type(data.get('catches_total')) is not int or data['catches_total'] != len(rows):
        raise ValueError('baseline session count disagrees with its complete catch ledger')
    for key, value in data.items():
        if key.endswith('_total') and (type(value) is not int or value < 0):
            raise ValueError('baseline session totals must be nonnegative integers')
    final_t = data.get('t')
    if (not _finite(final_t) or final_t < 0
            or not any(abs(t-source_pts[0]-final_t) <= 1e-5 for t in source_pts)):
        raise ValueError('baseline final state time disagrees with native source clock')
    previous_frame = -1
    finalized = False
    normalized = []
    for row in rows:
        if (not isinstance(row, dict) or type(row.get('frame_idx')) is not int
                or not previous_frame <= row['frame_idx'] < len(source_pts)
                or row.get('clock_mode') != 'file_pts'
                or row.get('source_pts_mode') != 'ffprobe_native_frame_pts'
                or row.get('phase') not in ('feed', 'finalize')
                or (finalized and row['phase'] != 'finalize')
                or any(not _finite(row.get(k)) for k in
                       ('estimated_event_t', 'x', 'hand_line_y', 'state_t', 'source_pts_s'))
                or row['estimated_event_t'] < 0 or not 0 <= row['x'] <= 1
                or not 0 <= row['hand_line_y'] <= 1):
            raise ValueError('baseline confirmation needs finite clocks, native frame and valid phase')
        frame = row['frame_idx']
        if (abs(source_pts[frame]-row['source_pts_s']) > 1e-5
                or abs(source_pts[frame]-source_pts[0]-row['state_t']) > 1e-5
                or row['state_t'] > final_t+1e-5
                or (row['phase'] == 'finalize' and abs(row['state_t']-final_t) > 1e-5)):
            raise ValueError('baseline confirmation disagrees with native issue frame or final state')
        arc = Arc.model_validate(row.get('fit'), strict=True)
        if (not all(_finite(v) for v in arc.model_dump().values())
                or not 0 <= arc.t_start <= arc.t_end <= row['state_t']+1e-9
                or arc.n_points < 1 or arc.rmse < 0):
            raise ValueError('baseline confirmation has invalid fitted arc')
        normalized.append({**row, 'issued_t': row['state_t'], 'issued_frame': frame,
                           'source': row.get('source', 'primary'),
                           'authoritative_baseline': True, 'ledger_origin': 'baseline_session'})
        previous_frame = frame
        finalized = row['phase'] == 'finalize'

    raw_rows = [r for r in report['confirmations'] if r['source'] == 'primary']

    def same_confirmation(raw_row, saved_row):
        if (raw_row['issued_frame'], raw_row['phase']) != (saved_row['issued_frame'], saved_row['phase']):
            return False
        # ffprobe and OpenCV can represent the same native timestamp a few ULPs apart.
        return (all(abs(raw_row[k] - saved_row[k]) <= 1e-9
                    for k in ('estimated_event_t', 'x', 'hand_line_y', 'issued_t'))
                and raw_row['fit'].keys() == saved_row['fit'].keys()
                and all(abs(v - saved_row['fit'][k]) <= 1e-9 for k, v in raw_row['fit'].items()))

    matches = (len(raw_rows) == len(normalized)
               and all(same_confirmation(a, b) for a, b in zip(raw_rows, normalized))
               and config == RealtimeConfig(catch_matching='persistent')
               and all(r.get('evidence_source', 'primary') == 'primary' for r in rows))
    candidates = [r for r in report['confirmations'] if r['source'] != 'primary']
    report['raw_primary_replay'] = dict(state=report['primary_state'], confirmations=raw_rows)
    report['baseline_session'] = dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest(),
                                      catch_events=block, raw_primary_sequence_matches=matches,
                                      prefix_abstention_reason=None if matches else
                                      'raw_primary_replay_differs_from_authoritative_baseline')
    report['primary_state'] = {k: v for k, v in data.items() if k != 'catch_events'}
    report['primary_state_origin'] = 'authoritative_baseline_session'
    report['withheld_baseline_mismatch'] = [] if matches else candidates
    report['confirmations'] = normalized + (candidates if matches else [])
    report['supplemental_catches_total'] = len(candidates) if matches else 0
    report['catches_total'] = len(report['confirmations'])
    return report
