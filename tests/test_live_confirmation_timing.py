from copy import deepcopy

import pytest

from juggletrack.pipeline.catch_timing import summarize_catch_timing


def confirmation(**changes):
    return dict(phase='feed', source_session_t=4., state_t=4., estimated_event_t=1.,
                clock_mode='file_pts', source_pts_mode='ffprobe_native_frame_pts') | changes


def test_signed_delays_and_finalize_exclusion_do_not_modify_the_ledger():
    events = [confirmation(), confirmation(estimated_event_t=5.),
              confirmation(phase='finalize', estimated_event_t=0.)]
    original = deepcopy(events)
    report = summarize_catch_timing(events)
    assert events == original
    assert report['measured_feed_count'] == 2
    assert report['excluded_count'] == 1
    assert report['negative_delay_count'] == 1
    assert (report['min_s'], report['median_s'], report['max_s']) == (-1., 1., 3.)
    assert report['max_delay_catch_index'] == 1
    assert report['confirmations'][-1] == dict(catch_index=3,
        status='finalize_not_live_issue', source_confirmation_delay_s=None)


@pytest.mark.parametrize('changes,status', [
    ({'source_session_t': None}, 'source_clock_unavailable'),
    ({'source_session_t': float('nan')}, 'source_clock_unavailable'),
    ({'clock_mode': 'file_fps_fallback_rebased'}, 'source_clock_unavailable'),
    ({'clock_mode': 'webcam_relative_monotonic'}, 'source_clock_unavailable'),
    ({'source_pts_mode': 'unavailable_unverified'}, 'source_clock_unavailable'),
    ({'state_t': 4.1}, 'source_engine_clock_mismatch'),
])
def test_unavailable_or_mismatched_clocks_cannot_fabricate_a_latency(changes, status):
    report = summarize_catch_timing([confirmation(**changes)])
    assert report['confirmations'][0]['status'] == status
    assert report['confirmations'][0]['source_confirmation_delay_s'] is None
    assert report['measured_feed_count'] == 0
    assert report['min_s'] is report['median_s'] is report['max_s'] is None


def test_empty_report_has_no_latency():
    assert summarize_catch_timing([])['median_s'] is None
    assert summarize_catch_timing([])['max_delay_catch_index'] is None


def test_slowest_feed_index_is_one_based_confirmation_order_with_first_tie():
    events = [confirmation(phase='finalize'), confirmation(), confirmation()]
    assert summarize_catch_timing(events)['max_delay_catch_index'] == 2
