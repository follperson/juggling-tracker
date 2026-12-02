"""Source-bound review of drop hypotheses or intervals, without inferring source truth."""
from __future__ import annotations

import hashlib
import html
import json
import math
import shutil
from pathlib import Path

import cv2

from juggletrack.data.review import export_source_review, _source_frame_pts
from juggletrack.data.drop_interval_timeline import (
    validate_file_position as _validate_file_position, validate_timeline_binding,
    summarize_interval_timeline, interval_timeline_html,
)
from juggletrack.pipeline.offline import parse_detections_jsonl
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.types import Arc, SessionResult


def export_drop_audit(video: Path, analysis: Path | None, detections: Path, out: Path, *,
                      drop_index: int | None = None, frames: tuple[int, int],
                      provisional_timeline: Path | None = None,
                      provisional_episode: int | None = None,
                      max_frames: int = 120, interval: bool = False,
                      live_timeline: Path | None = None) -> dict:
    """Reuse exact source export; add proposals and, when selected, an observed-span fit.

    The original PNGs are never annotated. JSONL rows are not confidence-filtered.
    Require a content-bound analysis/stream/video combination, not a filename guess.
    """
    analysis_raw = analysis.read_bytes() if analysis is not None else None
    analysis_hash = hashlib.sha256(analysis_raw).hexdigest() if analysis_raw is not None else None
    detections_raw = detections.read_bytes()
    detections_hash = hashlib.sha256(detections_raw).hexdigest()
    session = SessionResult.model_validate_json(analysis_raw) if analysis_raw is not None else None
    meta = session.meta if session is not None else None
    bound_source_hash = meta.get('detector_source_sha256') if meta is not None else None
    provisional = provisional_episode is not None
    if (provisional != (provisional_timeline is not None)
            or sum((provisional, drop_index is not None, interval)) != 1):
        raise ValueError('choose exactly one of --drop-index, --provisional-episode or --interval')
    if live_timeline is not None and not interval:
        raise ValueError('--live-timeline requires --interval')
    timeline_path = provisional_timeline if provisional else live_timeline
    timeline_raw = timeline_hash = None
    timeline = None
    if timeline_path is not None:
        timeline_raw = timeline_path.read_bytes()
        timeline_hash = hashlib.sha256(timeline_raw).hexdigest()
        try:
            timeline = json.loads(timeline_raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f'malformed or unbound provisional timeline: {exc}') from exc
        if not isinstance(timeline, dict):
            raise ValueError('malformed or unbound provisional timeline: expected a JSON object')
        if bound_source_hash is None:
            bound_source_hash = timeline.get('source_sha256')
    if not isinstance(bound_source_hash, str) or len(bound_source_hash) != 64:
        raise ValueError('malformed or unbound source: no content-bound source SHA256')
    if (meta is not None and (meta.get('detector_binding_version') != 1
            or meta.get('detector_detections_filename') != detections.name
            or meta.get('detector_detections_sha256') != detections_hash
            or meta.get('detector_source_sha256') != bound_source_hash)):
        raise ValueError('analysis/raw stream/video content binding missing or mismatched')
    if live_timeline is not None:
        validate_timeline_binding(timeline, bound_source_hash, detections_hash,
                                  require_all_file_clocks=True)
    drop = None
    episode = issue = closure = arc = None
    if provisional:
        if (not isinstance(timeline, dict) or timeline.get('schema_version') != 1
                or not isinstance(timeline.get('provisional'), dict)):
            raise ValueError('malformed or unbound provisional timeline: schema/provisional block missing')
        validate_timeline_binding(timeline, bound_source_hash, detections_hash)
        episode_rows = timeline['provisional'].get('episodes', [])
        transitions = timeline['provisional'].get('transitions', [])
        if (not isinstance(episode_rows, list) or not isinstance(transitions, list)
                or any(not isinstance(e, dict) for e in episode_rows)
                or any(not isinstance(r, dict) for r in transitions)):
            raise ValueError('malformed or unbound provisional timeline: invalid lifecycle rows')
        episodes = [e for e in episode_rows
                    if e.get('id') == provisional_episode]
        valid_status = ('start', 'update', 'retract', 'confirm', 'expire')
        if len(episodes) != 1 or episodes[0].get('status') not in valid_status:
            raise ValueError('episode status is not an active or terminal provisional lifecycle state')
        episode = episodes[0]
        starts = [r for r in transitions if r.get('episode_id') == provisional_episode
                  and r.get('action') == 'start']
        closes = [r for r in transitions if r.get('episode_id') == provisional_episode
                  and r.get('action') in ('retract', 'confirm', 'expire')]
        if len(starts) != 1 or len(closes) > 1:
            raise ValueError('episode needs one first-issued start and at most one closure')
        issue = starts[0]
        closure = closes[0] if closes else None
        if ((episode['status'] in ('start', 'update') and closure is not None)
                or (episode['status'] in ('retract', 'confirm', 'expire')
                    and (closure is None or closure.get('action') != episode['status']))):
            raise ValueError('episode status and lifecycle closure disagree')
        _validate_file_position(issue)
        candidate = issue.get('candidate')
        support = candidate.get('support') if isinstance(candidate, dict) else None
        if issue.get('phase') != 'feed' or not isinstance(support, dict):
            raise ValueError('timeline first issue lacks a native file-clock fitted arc')
        if closure is not None:
            _validate_file_position(closure)
            allowed = {'retract': ('feed',), 'confirm': ('feed', 'finalize'),
                       'expire': ('finalize',)}[closure['action']]
            if (closure.get('phase') not in allowed
                    or any(closure[k] < issue[k] for k in ('frame_idx', 'state_t', 'source_pts_s'))):
                raise ValueError('timeline closure phase or order is invalid')
            if (closure['action'] == 'confirm'
                    and closure.get('finalized_only') is not (closure['phase'] == 'finalize')):
                raise ValueError('timeline confirmation phase and finalized_only flag disagree')
        try:
            arc = Arc(id=int(candidate['local_arc_id']), t_start=float(support['t_start']),
                      t_end=float(support['t_end']), ay=float(support['ay']),
                      by=float(support['by']), cy=float(support['cy']),
                      bx=float(support['bx']), cx=float(support['cx']),
                      n_points=int(support['n_points']), rmse=float(support['rmse']))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('timeline first issue fitted arc is invalid') from exc
        if arc.t_end > issue['state_t'] + 1e-9:
            raise ValueError('timeline first-issued fit extends past the issue time')
        title_text = f'Provisional episode {provisional_episode} · {episode["status"]}'
    elif interval:
        if session is None:
            raise ValueError('interval mode requires an analysis JSON')
        if any(not math.isfinite(d.t) or not math.isfinite(d.x) for d in session.drops):
            raise ValueError('recorded drop values must be finite')
        title_text = f'Source interval · frames {frames[0]}–{frames[1]}'
    else:
        if session is None:
            raise ValueError('recorded-drop mode requires an analysis JSON')
        if isinstance(drop_index, bool) or drop_index is None or not 0 <= drop_index < len(session.drops):
            raise ValueError('drop_index is outside recorded drops')
        drop = session.drops[drop_index]
        if not math.isfinite(drop.t) or not math.isfinite(drop.x):
            raise ValueError('recorded drop values must be finite')
        matches = [a for a in session.arcs if a.id == drop.arc_id]
        if len(matches) != 1:
            raise ValueError('recorded drop must identify exactly one fitted arc')
        arc = matches[0]
        title_text = f'Recorded drop {drop_index} · arc {drop.arc_id} · {drop.t:.6f}s'
    if arc is not None and not all(math.isfinite(v) for v in
               [arc.t_start, arc.t_end, arc.ay, arc.by, arc.cy, arc.bx, arc.cx, arc.rmse]):
        raise ValueError('selected arc values must be finite')
    if arc is not None and not 0 <= arc.t_start <= arc.t_end:
        raise ValueError('selected arc span must be ordered and nonnegative')
    by_frame: dict[int, list] = {}
    for d in parse_detections_jsonl(detections_raw.splitlines(), detections):
        if (d.frame_idx < 0 or d.t < 0
                or not 0 <= d.x <= 1 or not 0 <= d.y <= 1
                or not 0 <= d.w <= 1 or not 0 <= d.h <= 1
                or not 0 <= d.confidence <= 1):
            raise ValueError('raw detector row has invalid normalized coordinates/confidence/clock')
        by_frame.setdefault(d.frame_idx, []).append(d)
    # The underlying exporter creates a new directory exclusively and owns cleanup
    # on its failures. Never remove a preexisting output after an export rejection.
    manifest = export_source_review(video, out, frames=frames, max_frames=max_frames,
                                    include_frames=((issue['frame_idx'],) if issue else ()))
    try:
        if manifest['source_sha256'] != bound_source_hash:
            raise ValueError('native source hash does not match content binding')
        if (meta is not None and (meta.get('width') != manifest['width']
                or meta.get('height') != manifest['height'])):
            raise ValueError('analysis/source dimensions disagree')
        w, h = manifest['width'], manifest['height']
        if issue is not None:
            issue_frame = issue['frame_idx']
            issue_row = next((r for r in manifest['frames'] if r['frame_idx'] == issue_frame), None)
            if issue_row is None:
                raise ValueError('native source exporter omitted the issue frame')
            if (abs(issue_row['source_pts_s'] - issue['source_pts_s']) > 1e-5
                    or abs(issue_row['t'] - issue['state_t']) > 1e-5):
                raise ValueError('timeline issue clock disagrees with native source PTS/session time')
        for row in manifest['frames']:
            proposals = by_frame.get(row['frame_idx'], [])
            if any(abs(d.t-row['t']) > 1e-5 for d in proposals):
                raise ValueError(f'raw detector/native PTS disagree at frame {row["frame_idx"]}')
            t = row['t']
            inside = arc is not None and arc.t_start-1e-9 <= t <= arc.t_end+1e-9
            fit_t = min(max(t, arc.t_start), arc.t_end) if arc is not None else None
            row.update(raw_box_count=len(proposals),
                       raw_boxes=[d.model_dump() for d in proposals],
                       selected_arc_center=(dict(x=arc.x_at(fit_t), y=arc.y_at(fit_t)) if inside else None),
                       selected_arc_status='no_arc_selected_interval_audit' if interval else
                       'within_observed_fit_span' if inside else
                       'outside_observed_fit_span_no_extrapolation',
                       image_sha256=sha256_file(out/row['image']))
            image = cv2.imread(str(out/row['image']))
            row['frame_rgb_sha256'] = hashlib.sha256(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB).tobytes()).hexdigest()
        live_evidence = (summarize_interval_timeline(
            timeline, _source_frame_pts(video), frames[0], frames[1])
            if live_timeline is not None else None)
        interval_drops = ([dict(recorded_drop_index=i, **d.model_dump())
                           for i, d in enumerate(session.drops)
                           if manifest['frames'][0]['t']-1e-9 <= d.t
                           <= manifest['frames'][-1]['t']+1e-9]
                          if interval else None)
        interval_summary = (dict(
            evidence_scope=('offline_analysis_and_bound_live_trace' if live_evidence is not None
                            else 'offline_analysis_only_no_live_trace'),
            event_selection='estimated_drop_t_in_inclusive_native_session_time_bracket',
            boundary_tolerance_s=1e-9,
            first_frame_idx=manifest['frames'][0]['frame_idx'],
            last_frame_idx=manifest['frames'][-1]['frame_idx'],
            first_t=manifest['frames'][0]['t'], last_t=manifest['frames'][-1]['t'],
            first_source_pts_s=manifest['frames'][0]['source_pts_s'],
            last_source_pts_s=manifest['frames'][-1]['source_pts_s'],
            frames_with_proposals=sum(r['raw_box_count'] > 0 for r in manifest['frames']),
            frames_without_proposals=sum(r['raw_box_count'] == 0 for r in manifest['frames']),
            raw_proposal_count=sum(r['raw_box_count'] for r in manifest['frames']),
        ) if interval else None)
        manifest.update(kind=('interval_native_source_audit' if interval else
                              'provisional_episode_native_source_audit' if provisional else
                              'recorded_drop_native_source_audit'),
                        analysis_sha256=analysis_hash, detections_sha256=detections_hash,
                        detector_source_binding='verified_detector_source',
                        recorded_drop_index=drop_index,
                        recorded_drop=drop.model_dump() if drop is not None else None,
                        provisional_timeline_sha256=timeline_hash if provisional else None,
                        provisional_episode=episode, provisional_issue=issue,
                        provisional_closure=closure,
                        closure_time=closure.get('state_t') if closure else None,
                        lifecycle_status=episode.get('status') if episode else None,
                        selected_arc=arc.model_dump() if arc is not None else None,
                        live_timeline_sha256=timeline_hash if live_timeline is not None else None,
                        interval_live_evidence=live_evidence,
                        interval_summary=interval_summary,
                        interval_recorded_drops=interval_drops,
                        interval_recorded_drop_count=(len(interval_drops) if interval else None),
                        limitation=('This interval was selected independently of emitted drops. '
                        'Offline event counts use estimated drop time; see interval_live_evidence '
                        'for separately supplied live samples and issue times. '
                        'Events are selected by estimated drop time, not issue/availability time. '
                        'Recorded drops in the interval are engine inferences; zero recorded drops '
                        'does not establish zero physical losses. No physical outcome is assigned. '
                        'Boxes are raw detector proposals, not ball or support truth.' if interval else
                        'Boxes are raw detector proposals, not ball or support truth. '
                        'The episode lifecycle is an engine timeline, not reviewed physical outcome. '
                        'Fit centers appear only within their observed span; no extrapolation.'
                        if provisional else
                        'Boxes are raw detector proposals, not ball or support truth. '
                        'Fit centers appear only within their observed span; no extrapolation. '
                        'A recorded drop is an inference, not a reviewed source outcome.'))
        if ((analysis is not None and sha256_file(analysis) != analysis_hash)
                or sha256_file(detections) != detections_hash):
            raise ValueError('audit input changed during export')
        (out/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
        # Keep the original source-only labeling viewer as a separate destination.
        (out/'index.html').rename(out/'source-review.html')
        cards = []
        for row in manifest['frames']:
            marks = []
            for d in row['raw_boxes']:
                x, y, bw, bh = d['x']*w, d['y']*h, d['w']*w, d['h']*h
                marks.append(f'<rect x="{x-bw/2}" y="{y-bh/2}" width="{bw}" '
                             f'height="{bh}"/><text x="{x}" y="{y}">'
                             f'{d["confidence"]:.3f}</text>')
            center = row['selected_arc_center']
            fit = (f'<circle cx="{center["x"]*w}" cy="{center["y"]*h}" '
                   f'r="{max(6, h*.008)}"/>' if center is not None else '')
            issue_marker = ('FIRST ISSUE · ' if issue is not None
                            and row['frame_idx'] == issue['frame_idx'] else '')
            fit_status = '' if interval else f' · {row["selected_arc_status"]}'
            cards.append(f'<figure id="frame-{row["frame_idx"]}"><figcaption>'
                         f'{issue_marker}'
                         f'Frame {row["frame_idx"]} · source PTS {row["source_pts_s"]:.6f}s · '
                         f'session {row["t"]:.6f}s · {row["raw_box_count"]} raw proposals'
                         f'{" (NO RAW BOXES)" if not row["raw_box_count"] else ""}'
                         f'{fit_status}</figcaption><div class="stage">'
                         f'<img src="{row["image"]}" alt="Unmodified native frame">'
                         f'<svg class="annotations" viewBox="0 0 {w} {h}">'
                         f'<g class="raw">{"".join(marks)}</g><g class="fit">{fit}</g>'
                         f'</svg></div><a href="{row["image"]}">Open original PNG</a></figure>')
        title = html.escape(title_text)
        trace_note = ' No live timeline was supplied.' if live_evidence is None else ''
        lifecycle_note = (f'<p>The offline analysis placed {len(interval_drops)} drop estimates '
                          f'in these frames. The detector saved {interval_summary["raw_proposal_count"]} '
                          f'boxes across {interval_summary["frames_with_proposals"]} of '
                          f'{len(manifest["frames"])} frames.{trace_note}</p>'
                          if interval else '')
        if interval and interval_drops:
            lifecycle_note += '<ul>' + ''.join(
                f'<li>Recorded drop {d["recorded_drop_index"]}: estimated event '
                f'{d["t"]:.6f}s, arc {d["arc_id"]}</li>' for d in interval_drops) + '</ul>'
        if live_evidence is not None:
            lifecycle_note += interval_timeline_html(live_evidence)
        if provisional:
            finalized_note = (' · finalized-only; never in HUD'
                              if closure and closure['action'] == 'confirm'
                              and closure['phase'] == 'finalize' else '')
            closure_label = (f'{closure["action"]} at {closure["state_t"]:.6f}s '
                             f'({closure["phase"]}{finalized_note})'
                             if closure else 'no closure recorded')
            lifecycle_note = (f'<p>Timeline status: {html.escape(episode["status"])} · '
                              f'{html.escape(closure_label)} · first issued at '
                              f'frame {issue["frame_idx"]} / source PTS '
                              f'{issue["source_pts_s"]:.6f}s. This does not establish '
                              'actual retention or loss.</p>')
        description = ('Green boxes show detector proposals and their confidence. '
                       'Use the original frames to judge whether the ball was caught or fell.'
                       if interval else
                       'Green boxes: raw detector proposals and confidence, not source truth. '
                       'Red circle: selected fitted arc center within its observed span only, never extrapolated. '
                       + ('First-issued live candidate fit; lifecycle status and closure time describe '
                          'the timeline only, with no claim of actual retention.' if provisional
                          else 'Recorded drops are inferences, not reviewed source outcomes.'))
        toggle_label = 'Show detector proposals' if interval else 'Show proposals and fit'
        page = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Drop source audit</title>
<style>body{{font:16px system-ui;background:#171717;color:#eee;margin:24px}}a{{color:#a8d5ff}}
figure{{margin:24px 0;max-width:850px}}.stage{{position:relative}}img{{display:block;width:100%}}
table{{border-collapse:collapse}}th,td{{padding:8px;text-align:left;border-bottom:1px solid #555}}
svg{{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}}
.raw rect{{stroke:#55ff88;stroke-width:3;fill:none}}.raw text{{fill:#55ff88;font-size:20px}}
.fit circle{{stroke:#ff6e61;stroke-width:4;fill:none}}
#marks:not(:checked)~main .annotations{{display:none}}figcaption{{padding:8px 0}}
</style><h1>{title}</h1><p>{description}</p>
{lifecycle_note}
<p><a href="source-review.html">Review originals without predictions</a> ·
<a href="manifest.json">Source, analysis, stream and image hashes; exact frame data</a></p>
<input id="marks" type="checkbox" checked><label for="marks">{toggle_label}</label>
<main>{''.join(cards)}</main></html>'''
        (out/'index.html').write_text(page)
        if ((analysis is not None and sha256_file(analysis) != analysis_hash)
                or sha256_file(detections) != detections_hash
                or (live_timeline is not None and sha256_file(video) != bound_source_hash)
                or (timeline_path is not None and hashlib.sha256(timeline_path.read_bytes()).hexdigest()
                    != timeline_hash)):
            raise ValueError('audit input changed during export')
        return manifest
    except BaseException:
        shutil.rmtree(out)
        raise
