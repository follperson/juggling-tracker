"""Link a live-issued inference to later source-reviewed same-prop escape."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from statistics import median

from juggletrack.data.live_catch_review import _checked_confirmation
from juggletrack.data.review import _source_frame_pts
from juggletrack.eval.catch_ledger import parse_ledger
from juggletrack.eval.focal_track import _checked_review
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.types import Arc
from juggletrack.video.reader import VideoReader


def review_live_failed_reception(video: Path, ledger: Path, manifest: Path, labels: Path,
                                 *, catch_index: int, radius_px: float) -> dict:
    """Keep the confirmation ledger intact; publish a separate reviewed outcome.

    Identity comes from reviewed incoming centers inside the issued fit's span,
    never contact-time proximity or a reused rolling-window arc ID. Falling marks
    must follow the incoming flight without intervening held marks. This reports
    retrospective evidence availability, not a validated automatic veto.
    """
    if not math.isfinite(radius_px) or radius_px <= 0:
        raise ValueError('radius_px must be finite and positive')
    data, event, _, pts, ledger_hash, source_hash = _checked_confirmation(
        video, ledger, catch_index)
    if event['phase'] != 'feed':
        raise ValueError('selected confirmation was finalized, never issued in the live HUD')
    with VideoReader(video) as reader:
        dimensions = (reader.info.width, reader.info.height)
    gallery, review, hashes, airborne, falling = _checked_failure_review(
        manifest, labels, source_hash, pts, dimensions)
    matches = _descending_matches(data['catch_events']['confirmations'], airborne,
                                  gallery, radius_px)
    if [row['catch_index'] for row in matches] != [catch_index]:
        raise ValueError('review must uniquely match selected issued fit by descending source centers')
    # Both falling marks are required: the first is an onset, not enough evidence
    # for this review rule by itself. Neither represents an automatic online cue.
    available = falling[1]
    issue_t = pts[event['frame_idx']] - pts[0]
    result = dict(schema_version=1, kind='live_failed_reception_source_review',
                  source_sha256=source_hash, ledger_sha256=ledger_hash,
                  evidence_inputs=dict(video=str(video.resolve()), ledger=str(ledger.resolve()),
                      gallery_manifest=str(manifest.resolve()), focal_review=str(labels.resolve())),
                  manifest_sha256=hashes[manifest], review_sha256=hashes[labels],
                  focal_id=review.focal_id, review_method=review.review_method,
                  radius_px=radius_px, identity_match=matches[0],
                  original_confirmations=data['catch_events'],
                  original_confirmed_count=len(data['catch_events']['confirmations']),
                  original_report_counts={k: data[k] for k in
                      ('catches_total', 'primary_catches_total', 'supplemental_catches_total',
                       'suppressed_primary_catches_total') if k in data},
                  reviewed_unretained_confirmation_indices=[catch_index],
                  selected_confirmation=event, issue_source_t=issue_t,
                  first_falling_frame=falling[0].frame_idx,
                  review_evidence_available_frame=available.frame_idx,
                  review_evidence_available_t=available.t,
                  review_evidence_minus_issue_s=available.t - issue_t,
                  review_evidence_available_by_issue=available.t <= issue_t,
                  limitation='Retrospective same-prop source review; availability is when the '
                             'second reviewed falling source frame exists, not an automatic '
                             'detector decision. Original confirmed counts remain unchanged.')
    if sha256_file(video) != source_hash or sha256_file(ledger) != ledger_hash:
        raise ValueError('source or ledger changed during review')
    return result


def _checked_failure_review(manifest, labels, source_hash, pts, dimensions):
    gallery, review, hashes = _checked_review(manifest, labels)
    if review.review_method not in ('human', 'model_assisted'):
        raise ValueError('require human or model_assisted source review')
    if (gallery.source_sha256 != source_hash or gallery.source_pts_offset_s != pts[0]
            or any(f.frame_idx >= len(pts) or abs(f.source_pts_s - pts[f.frame_idx]) > 1e-6
                   for f in gallery.frames)):
        raise ValueError('review differs from original source bytes or native clock')
    if (gallery.width, gallery.height) != dimensions:
        raise ValueError('review dimensions differ from native source display dimensions')
    airborne = [f for f in review.frames if f.state == 'airborne']
    falling = [f for f in review.frames if f.state == 'falling']
    if (len(airborne) < 3 or len(falling) < 2 or airborne[-1].t >= falling[0].t
            or any(f.state == 'held' and airborne[0].t <= f.t <= falling[-1].t
                   for f in review.frames)):
        raise ValueError('require three incoming airborne marks then two falling marks '
                         'of the same prop with no intervening retention')
    return gallery, review, hashes, airborne, falling


def _descending_matches(confirmations, airborne, gallery, radius_px, *, allow_missing=False):
    matches = []
    for index, candidate in enumerate(confirmations, 1):
        if not isinstance(candidate, dict):
            raise ValueError('recorded confirmations must be objects')
        if allow_missing and candidate.get('fit') is None:
            continue
        arc = Arc.model_validate(candidate.get('fit'))
        if (not all(math.isfinite(v) for v in arc.model_dump().values())
                or not 0 <= arc.t_start <= arc.t_end or arc.n_points < 1 or arc.rmse < 0):
            raise ValueError('recorded confirmation contains an invalid fitted span')
        rows = []
        for mark in airborne:
            if (arc.t_start <= mark.t <= arc.t_end
                    and 2 * arc.ay * (mark.t - arc.t_start) + arc.by > 0):
                error = math.hypot((arc.x_at(mark.t) - mark.center.x) * gallery.width,
                                   (arc.y_at(mark.t) - mark.center.y) * gallery.height)
                if math.isfinite(error):
                    rows.append(dict(frame_idx=mark.frame_idx, error_px=error))
        if (sum(r['error_px'] <= radius_px for r in rows) >= 3
                and median(r['error_px'] for r in rows) <= radius_px):
            matches.append(dict(catch_index=index, witnesses=rows,
                                median_error_px=median(r['error_px'] for r in rows)))
    return matches


def review_live_failed_receptions(video: Path, ledger: Path,
                                  windows: list[tuple[Path, Path]], *,
                                  radius_px: float = 20.) -> dict:
    """Subtract uniquely source-reviewed escapes once from a complete saved ledger.

    Confirmation indices always refer to original recording order. A partial
    set of reviews corrects only those confirmations; all others remain unreviewed.
    """
    if not windows:
        raise ValueError('supply at least one failed-review manifest and labels pair')
    if not math.isfinite(radius_px) or radius_px <= 0:
        raise ValueError('radius_px must be finite and positive')
    source_stat, ledger_stat = video.stat(), ledger.stat()
    raw = ledger.read_bytes()
    pts = _source_frame_pts(video)
    data = parse_ledger(raw, native_pts=pts)
    source_hash = sha256_file(video)
    block = data['catch_events']
    if block['source_sha256'] != source_hash:
        raise ValueError('source SHA256 does not match catch ledger')
    with VideoReader(video) as reader:
        dimensions = (reader.info.width, reader.info.height)
    removed = set()
    decisions = []
    for manifest, labels in windows:
        gallery, review, hashes, airborne, falling = _checked_failure_review(
            manifest, labels, source_hash, pts, dimensions)
        matches = _descending_matches(block['confirmations'], airborne, gallery,
                                      radius_px, allow_missing=True)
        # A missing fit is unknown geometry, not a failed geometry match. Its
        # observed span cannot extend beyond its native issue state. Nothing
        # else (estimated contact, x or reused arc ID) safely excludes identity.
        unknown = [i for i, row in enumerate(block['confirmations'], 1)
                   if row.get('fit') is None
                   and sum(mark.t <= row['state_t'] + 1e-9 for mark in airborne) >= 3]
        decision = dict(focal_id=review.focal_id, review_method=review.review_method,
                        evidence_inputs=dict(gallery_manifest=str(manifest.resolve()),
                                             focal_review=str(labels.resolve())),
                        manifest_sha256=hashes[manifest], review_sha256=hashes[labels],
                        identity_matches=matches,
                        reviewed_source_frames=[dict(frame_idx=f.frame_idx, t=f.t,
                                                     source_pts_s=f.source_pts_s)
                                                for f in gallery.frames],
                        candidate_confirmation_indices=[m['catch_index'] for m in matches],
                        unresolved_geometry_confirmation_indices=unknown,
                        identity_source_horizon_t=data['t'],
                        post_session_airborne_frames=[f.frame_idx for f in airborne
                                                     if f.t > data['t'] + 1e-9],
                        first_falling_frame=falling[0].frame_idx,
                        review_evidence_available_frame=falling[1].frame_idx,
                        review_evidence_available_t=falling[1].t,
                        removed_confirmation_index=None)
        if len(matches) > 1:
            decision['status'] = 'ambiguous_confirmation'
        elif unknown:
            decision['status'] = 'unresolved_confirmation_geometry'
        elif not matches:
            decision['status'] = 'no_matching_confirmation'
        else:
            index = matches[0]['catch_index']
            event = block['confirmations'][index - 1]
            source_t = pts[event['frame_idx']] - pts[0]
            decision.update(confirmation_index=index, confirmation_phase=event['phase'],
                            hud_issued=event['phase'] == 'feed')
            if event['phase'] == 'feed':
                decision.update(issue_source_t=source_t,
                                review_evidence_minus_issue_s=falling[1].t - source_t,
                                review_evidence_available_by_issue=falling[1].t <= source_t)
            else:
                # Finalize rows count in the saved session, but this frame is
                # the last processed source position, never a live HUD issue.
                decision.update(close_out_source_t=source_t,
                                close_out_frame=event['frame_idx'])
            if index in removed:
                decision['status'] = 'already_reviewed'
            else:
                removed.add(index)
                decision.update(status='removed_after_review', removed_confirmation_index=index)
        decisions.append(decision)
    stable_fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
    if any(getattr(after, key) != getattr(before, key)
           for before, after in ((source_stat, video.stat()), (ledger_stat, ledger.stat()))
           for key in stable_fields):
        raise ValueError('source or ledger changed during review')
    kept = [i for i in range(1, len(block['confirmations']) + 1) if i not in removed]
    return dict(schema_version=1, kind='reviewed_live_failed_receptions',
                source_sha256=source_hash, ledger_sha256=hashlib.sha256(raw).hexdigest(),
                evidence_inputs=dict(video=str(video.resolve()), ledger=str(ledger.resolve())),
                source_clock=dict(mode='ffprobe_native_frame_pts', source_pts_offset_s=pts[0],
                                  native_frame_count=len(pts), native_source_end_t=pts[-1] - pts[0],
                                  ledger_close_out_t=data['t'],
                                  partial_source=data['t'] < pts[-1] - pts[0] - 1e-5),
                radius_px=radius_px, decisions=decisions,
                original_confirmations=block, original_report_counts={k: data[k] for k in
                    ('catches_total', 'primary_catches_total', 'supplemental_catches_total',
                     'suppressed_primary_catches_total') if k in data},
                original_confirmed_count=len(block['confirmations']),
                reviewed_confirmed_count=len(kept),
                original_hud_feed_count=sum(row['phase'] == 'feed'
                                            for row in block['confirmations']),
                reviewed_hud_feed_count=sum(block['confirmations'][i - 1]['phase'] == 'feed'
                                            for i in kept),
                removed_confirmation_indices=sorted(removed), kept_confirmation_indices=kept,
                finalized_confirmation_indices=[i for i, row in enumerate(block['confirmations'], 1)
                                                if row['phase'] == 'finalize'],
                limitation='Partial retrospective source review; unreviewed confirmations remain. '
                           'Totals include finalize confirmations, which were never issued in the live HUD. '
                           'Original counters and confirmation ledger remain unchanged; '
                           'this is not an automatic detector decision.')
