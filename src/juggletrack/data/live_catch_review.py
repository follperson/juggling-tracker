"""Inspect an issued live catch against content-bound original source frames."""
from __future__ import annotations

import bisect
import hashlib
import html
import json
import math
import re
import shutil
from pathlib import Path

from juggletrack.data.review import _source_frame_pts, export_source_review
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.types import Arc


def _finite(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def export_live_catch_review(video: Path, ledger: Path, out: Path, *, catch_index: int,
                             around: str = 'contact', before: float = .3,
                             after: float = .5, max_frames: int = 120) -> dict:
    """Export every native frame in a time window, plus the real issue frame.

    Catch indices are one-based confirmation order, not sorted event time. Original
    PNGs remain unmodified; the separate viewer overlays the fit only on its span.
    """
    video, ledger, out = Path(video), Path(ledger), Path(out)
    if (type(catch_index) is not int or catch_index < 1
            or around not in ('contact', 'issue')
            or not all(_finite(t) and t >= 0 for t in (before, after))
            or type(max_frames) is not int or max_frames < 1):
        raise ValueError('require a positive catch index, contact/issue target and finite windows')
    data, event, arc, pts, ledger_hash, source_hash = _checked_confirmation(
        video, ledger, catch_index)
    issue_frame = event['frame_idx']
    source_t = pts[issue_frame] - pts[0]
    target = event['estimated_event_t'] if around == 'contact' else source_t
    times = [p - pts[0] for p in pts]
    if target > times[-1] + 1e-9:
        raise ValueError('selected target is outside native source; choose --around issue')
    first = bisect.bisect_left(times, target - before - 1e-9)
    last = bisect.bisect_right(times, target + after + 1e-9) - 1
    if first > last:
        raise ValueError('no source frame in target window; increase before/after')
    manifest = export_source_review(video, out, frames=(first, last),
                                    include_frames=(issue_frame,), max_frames=max_frames)
    try:
        if manifest['source_sha256'] != source_hash:
            raise ValueError('source changed during export')
        issue = next(r for r in manifest['frames'] if r['frame_idx'] == issue_frame)
        if (abs(issue['source_pts_s'] - event['source_pts_s']) > 1e-5
                or abs(issue['t'] - source_t) > 1e-5):
            raise ValueError('exported issue frame disagrees with native clock')
        for row in manifest['frames']:
            t = row['t']
            inside = arc.t_start - 1e-9 <= t <= arc.t_end + 1e-9
            row.update(selected_arc_center=(dict(x=arc.x_at(t), y=arc.y_at(t))
                                            if inside else None),
                       selected_arc_status=('within_observed_fit_span' if inside else
                                            'outside_observed_fit_span_no_extrapolation'),
                       is_issue_frame=row['frame_idx'] == issue_frame,
                       offset_from_estimated_event_s=t - event['estimated_event_t'],
                       offset_from_issue_source_s=t - source_t,
                       image_sha256=sha256_file(out / row['image']))
        manifest.update(kind='live_catch_native_source_review', catch_index=catch_index,
                        catch_index_mode='one_based_confirmation_order', ledger_sha256=ledger_hash,
                        confirmation=event, config=data['catch_events']['config'], selected_arc=arc.model_dump(),
                        around=around, review_target_t=target, issue_source_t=source_t,
                        confirmation_delay_s=source_t - event['estimated_event_t'],
                        limitation='An issued catch and fit are engine inferences, not reviewed contact or retention. '
                                   'Fit marks appear only within the observed span, never extrapolated. '
                                   'Finalize is not a live HUD issue; its frame is the last processed source frame.')
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
        (out / 'index.html').rename(out / 'source-review.html')
        (out / 'index.html').write_text(_page(manifest))
        if sha256_file(ledger) != ledger_hash or sha256_file(video) != source_hash:
            raise ValueError('review input changed during export')
        return manifest
    except BaseException:
        shutil.rmtree(out)
        raise


def _checked_confirmation(video: Path, ledger: Path, catch_index: int):
    """Validate a recorded confirmation against the original native source clock."""
    if type(catch_index) is not int or catch_index < 1:
        raise ValueError('require a positive one-based catch index')
    raw = ledger.read_bytes()
    ledger_hash = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError('malformed live session JSON') from exc
    block = data.get('catch_events') if isinstance(data, dict) else None
    if (not isinstance(block, dict) or type(block.get('schema_version')) is not int
            or block['schema_version'] != 1 or not isinstance(block.get('config'), dict)
            or not isinstance(block.get('source'), str) or not block['source']
            or not isinstance(block.get('source_sha256'), str)
            or re.fullmatch(r'[0-9a-f]{64}', block['source_sha256']) is None
            or not isinstance(block.get('confirmations'), list)):
        raise ValueError('catch_events needs schema 1, source SHA256, source, config and confirmations')
    if catch_index > len(block['confirmations']):
        raise ValueError('catch index is outside recorded confirmations (one-based)')
    event = block['confirmations'][catch_index - 1]
    if (not isinstance(event, dict) or type(event.get('frame_idx')) is not int
            or event['frame_idx'] < 0 or event.get('clock_mode') != 'file_pts'
            or event.get('phase') not in ('feed', 'finalize')
            or any(not _finite(event.get(k)) for k in
                   ('estimated_event_t', 'x', 'hand_line_y', 'state_t', 'source_pts_s'))
            or event['estimated_event_t'] < 0 or not 0 <= event['x'] <= 1
            or not 0 <= event['hand_line_y'] <= 1):
        raise ValueError('confirmation requires finite file clocks, native frame and normalized position')
    try:
        arc = Arc.model_validate(event.get('fit'))
    except ValueError as exc:
        raise ValueError('confirmation fitted arc is invalid') from exc
    if (not all(_finite(v) for v in arc.model_dump().values())
            or not 0 <= arc.t_start <= arc.t_end <= event['state_t'] + 1e-9
            or arc.n_points < 1 or arc.rmse < 0):
        raise ValueError('confirmation fitted arc needs finite values and an observed ordered span')
    source_hash = sha256_file(video)
    if source_hash != block['source_sha256']:
        raise ValueError('source SHA256 does not match catch ledger')
    pts = _source_frame_pts(video)
    issue_frame = event['frame_idx']
    if issue_frame >= len(pts):
        raise ValueError('confirmation frame index is outside native source')
    source_t = pts[issue_frame] - pts[0]
    if abs(event['source_pts_s'] - pts[issue_frame]) > 1e-5:
        raise ValueError('confirmation source PTS disagrees with native frame index')
    # Finalization retains the last processed source position, including early
    # quit/max-frames. It does not manufacture a frame at a future horizon.
    if abs(event['state_t'] - source_t) > 1e-5:
        raise ValueError('confirmation state time disagrees with native source session time')
    return data, event, arc, pts, ledger_hash, source_hash


def _page(manifest: dict) -> str:
    e = manifest['confirmation']
    finalizing = e['phase'] == 'finalize'
    position_label = 'last processed source frame' if finalizing else 'actual issue source frame'
    card_label = 'LAST PROCESSED FRAME' if finalizing else 'ACTUAL ISSUE FRAME'
    w, h = manifest['width'], manifest['height']
    cards = []
    for r in manifest['frames']:
        center = r['selected_arc_center']
        fit = (f'<circle cx="{center["x"] * w}" cy="{center["y"] * h}" r="8"/>'
               if center is not None else '')
        cards.append(f'<figure id="frame-{r["frame_idx"]}"><figcaption>'
                     f'{card_label + " · " if r["is_issue_frame"] else ""}'
                     f'Frame {r["frame_idx"]} · native PTS {r["source_pts_s"]:.6f}s · '
                     f'session {r["t"]:.6f}s · estimated contact offset '
                     f'{r["offset_from_estimated_event_s"]:+.6f}s · '
                     f'{r["selected_arc_status"]}</figcaption><div class="stage">'
                     f'<img src="{r["image"]}" loading="lazy" alt="Unmodified native source frame">'
                     f'<svg viewBox="0 0 {w} {h}"><line x1="0" x2="{w}" '
                     f'y1="{e["hand_line_y"] * h}" y2="{e["hand_line_y"] * h}"/>{fit}'
                     f'</svg></div><a href="{r["image"]}">Open original PNG</a></figure>')
    phase = ('finalize · never issued in the live HUD' if e['phase'] == 'finalize' else 'feed')
    return f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Live catch source review</title>
<style>body{{font:16px system-ui;background:#171717;color:#eee;margin:24px}}a{{color:#a8d5ff}}
figure{{max-width:850px;margin:24px 0}}figcaption{{padding:8px 0}}.stage{{position:relative}}
img{{display:block;width:100%}}svg{{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}}
circle{{stroke:#ff6e61;fill:none;stroke-width:4}}line{{stroke:#ffcc55;stroke-width:2}}
#marks:not(:checked)~main svg{{display:none}}</style>
<h1>Live catch {manifest['catch_index']} · {html.escape(phase)}</h1>
<p>Estimated contact {e['estimated_event_t']:.6f}s / x {e['x']:.6f}; {position_label}
{e['frame_idx']} / session {manifest['issue_source_t']:.6f}s / native PTS {e['source_pts_s']:.6f}s.
Engine state {e['state_t']:.6f}s; source issue delay {manifest['confirmation_delay_s']:.6f}s.</p>
<p>{html.escape(manifest['limitation'])} Red: fitted center. Yellow: issue hand line.</p>
<p><a href="source-review.html">Source-only reviewer</a> · <a href="manifest.json">Exact clocks, fit and hashes</a> ·
<a href="#frame-{e['frame_idx']}">Jump to {position_label}</a></p>
<input id="marks" type="checkbox" checked><label for="marks">Show fit and issue hand line</label>
<main>{''.join(cards)}</main></html>'''
