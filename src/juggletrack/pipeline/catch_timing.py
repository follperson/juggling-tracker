"""Source-clock diagnostics of issued catches, without changing their ledger."""
from __future__ import annotations

import math
from statistics import median


def _finite(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def summarize_catch_timing(confirmations: list[dict]) -> dict:
    """Keep signed estimate-to-issue delays separate from finalization.

    Native source time is relative to the first decoded frame. Comparing it
    with the engine's time prevents an FPS fallback or backend clock drift
    from silently becoming a source-clock latency measurement.
    """
    rows = []
    for index, event in enumerate(confirmations, 1):
        source_t = event.get('source_session_t')
        state_t = event.get('state_t')
        estimated_t = event.get('estimated_event_t')
        if event.get('phase') == 'finalize':
            status = 'finalize_not_live_issue'
        elif event.get('phase') != 'feed':
            status = 'unknown_phase'
        elif (event.get('clock_mode') != 'file_pts'
              or event.get('source_pts_mode') != 'ffprobe_native_frame_pts'
              or not all(_finite(v) for v in (source_t, state_t, estimated_t))):
            status = 'source_clock_unavailable'
        elif abs(source_t - state_t) > 1e-5:
            status = 'source_engine_clock_mismatch'
        else:
            status = 'source_clock_checked'
        rows.append(dict(catch_index=index, status=status,
                         source_confirmation_delay_s=(source_t - estimated_t
                             if status == 'source_clock_checked' else None)))
    delays = [r['source_confirmation_delay_s'] for r in rows
              if r['source_confirmation_delay_s'] is not None]
    slowest = max((r for r in rows if r['source_confirmation_delay_s'] is not None),
                  key=lambda r: r['source_confirmation_delay_s'], default=None)
    return dict(
        clock='native_source_seconds_zero_at_first_frame',
        qualification='Signed delay from fitted catch estimate to feed confirmation source frame; '
                      'not physical contact ground truth, wall-clock processing latency or HUD render time. '
                      'Finalize confirmations never appeared in the live HUD and are excluded. '
                      'Negative delays retain estimates later than their issue frame.',
        confirmations=rows, measured_feed_count=len(delays),
        excluded_count=len(rows) - len(delays),
        negative_delay_count=sum(d < 0 for d in delays),
        min_s=min(delays) if delays else None,
        median_s=median(delays) if delays else None,
        max_s=max(delays) if delays else None,
        max_delay_catch_index=slowest['catch_index'] if slowest else None,
        max_delay_tie_break='first_in_one_based_confirmation_order',
    )
