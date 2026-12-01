"""Link a live-issued inference to later source-reviewed same-prop escape."""
from __future__ import annotations

import math
from pathlib import Path
from statistics import median

from juggletrack.data.live_catch_review import _checked_confirmation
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
    gallery, review, hashes = _checked_review(manifest, labels)
    if review.review_method not in ('human', 'model_assisted'):
        raise ValueError('require human or model_assisted source review')
    if (gallery.source_sha256 != source_hash or gallery.source_pts_offset_s != pts[0]
            or any(f.frame_idx >= len(pts) or abs(f.source_pts_s - pts[f.frame_idx]) > 1e-6
                   for f in gallery.frames)):
        raise ValueError('review differs from original source bytes or native clock')
    with VideoReader(video) as reader:
        if (gallery.width, gallery.height) != (reader.info.width, reader.info.height):
            raise ValueError('review dimensions differ from native source display dimensions')
    airborne = [f for f in review.frames if f.state == 'airborne']
    falling = [f for f in review.frames if f.state == 'falling']
    if (len(airborne) < 3 or len(falling) < 2 or airborne[-1].t >= falling[0].t
            or any(f.state == 'held' and airborne[0].t <= f.t <= falling[-1].t
                   for f in review.frames)):
        raise ValueError('require three incoming airborne marks then two falling marks '
                         'of the same prop with no intervening retention')
    matches = []
    for index, candidate in enumerate(data['catch_events']['confirmations'], 1):
        if not isinstance(candidate, dict):
            raise ValueError('recorded confirmations must be objects')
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
