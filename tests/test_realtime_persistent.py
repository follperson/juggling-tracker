"""Narrow retention policy: regular cascades, prior support and original clocks."""
from juggletrack.pipeline.realtime import RealtimeAnalyzer, RealtimeConfig
from juggletrack.types import Arc, CatchEvent


def observation(t, x=.7, arc_id=1):
    arc = Arc(id=arc_id, t_start=t-1, t_end=t, ay=1, by=-1,
              cy=.7, bx=0, cx=x, n_points=30, rmse=.005)
    return CatchEvent(t=t, x=x, arc_id=arc_id), arc


def cycle(rt, now, pairs=(), horizon=None, drops=None):
    rt._now = now
    rt._source_frame += 1
    return rt._confirm_persistent_catches(
        [e for e, a in pairs], [a for e, a in pairs], .7,
        now-rt.cfg.freeze_s if horizon is None else horizon, drops=drops,
    )


def established():
    rt = RealtimeAnalyzer(RealtimeConfig(catch_matching='persistent'))
    pairs = [observation(t, .3 if t % 2 else .7, t) for t in range(1, 7)]
    assert len(cycle(rt, 7.6, pairs)) == 6
    return rt


def test_two_distinct_frames_and_regular_history_recover_vanished_candidate():
    rt = established()
    e, a = observation(7., .3)
    assert cycle(rt, 7.7, [(e, a)]) == []
    assert cycle(rt, 7.8, [(e, a)]) == []
    issued = cycle(rt, 8.6)
    assert len(issued) == 1
    assert issued[0].event is e
    assert issued[0].arc is a
    assert issued[0].hand_line == .7
    assert cycle(rt, 8.7) == []


def test_one_frame_is_insufficient_even_with_regular_history():
    rt = established()
    assert cycle(rt, 7.7, [observation(7., .3)]) == []
    assert cycle(rt, 8.6) == []


def test_finalize_same_source_frame_is_not_second_witness():
    rt = established()
    e, a = observation(7., .3)
    cycle(rt, 7.7, [(e, a)])
    rt._confirm_persistent_catches([e], [a], .7, 8.7)
    assert rt._pending_catches[0].witnesses == 1


def test_current_resolved_estimate_wins_over_earlier_pending_estimate():
    rt = established()
    early, a = observation(7., .3)
    cycle(rt, 7.7, [(early, a)])
    resolved = early.model_copy(update={'t': 7.2})
    issued = cycle(rt, 8.8, [(resolved, a)])
    assert [o.event.t for o in issued] == [7.2]
    assert 7. not in rt._confirmed['catch']


def test_no_regular_history_does_not_promote_vanished_candidate():
    rt = RealtimeAnalyzer(RealtimeConfig(catch_matching='persistent'))
    pair = observation(7.)
    cycle(rt, 7.7, [pair])
    cycle(rt, 7.8, [pair])
    assert cycle(rt, 8.6) == []


def test_mixed_geometry_and_non_alternating_history_do_not_authorize():
    rt = established()
    e, a = observation(7., .3)
    a = a.model_copy(update={'ay': 2.})
    cycle(rt, 7.7, [(e, a)])
    cycle(rt, 7.8, [(e, a)])
    assert cycle(rt, 8.6) == []
    rt = established()
    rt._persistent_recent = [o._replace(event=o.event.model_copy(update={'x': .5}))
                             for o in rt._persistent_recent]
    cycle(rt, 7.7, [observation(7., .3)])
    cycle(rt, 7.8, [observation(7., .3)])
    assert cycle(rt, 8.6) == []


def test_irregular_cadence_does_not_authorize():
    rt = established()
    last = rt._persistent_recent[-1]
    rt._persistent_recent[-1] = last._replace(event=last.event.model_copy(update={'t': 6.8}))
    cycle(rt, 7.7, [observation(7., .3)])
    cycle(rt, 7.8, [observation(7., .3)])
    assert cycle(rt, 8.6) == []


def test_retained_fit_survives_reused_current_local_arc_id():
    rt = established()
    pair = observation(7., .3, 1)
    cycle(rt, 7.7, [pair])
    cycle(rt, 7.8, [pair])
    other = observation(8., .7, 1)
    issued = cycle(rt, 8.6, [other])
    assert [o.event.t for o in issued] == [7.]
    assert issued[0].arc is pair[1]


def test_equal_time_and_coexisting_current_events_keep_append_order():
    rt = RealtimeAnalyzer(RealtimeConfig(catch_matching='persistent'))
    pairs = [observation(2., .3, 8), observation(2., .7, 9)]
    issued = cycle(rt, 4., pairs)
    assert [o.event.arc_id for o in issued] == [8, 9]
    assert rt._confirmed['catch'] == [2., 2.]


def test_pending_expires_and_finalize_does_not_invent_future_observations():
    rt = established()
    pair = observation(7., .3)
    cycle(rt, 7.7, [pair])
    cycle(rt, 7.8, [pair])
    assert cycle(rt, 16.) == []
    assert rt._pending_catches == []
    rt = established()
    cycle(rt, 7.7, [pair])
    cycle(rt, 7.8, [pair])
    # Finalization's relaxed horizon cannot prematurely promote vanished data.
    assert rt._confirm_persistent_catches([], [], .7, 8.8) == []
    rt.finalize()
    assert rt._pending_catches == []


def test_dark_pause_cannot_borrow_stale_run_but_restart_can_establish_support():
    rt = established()
    pair = observation(9., .3)
    cycle(rt, 9.7, [pair])
    cycle(rt, 9.8, [pair])
    assert cycle(rt, 10.6) == []
    # Ordinary resolved events still count on restart; a new sequence of six
    # establishes its own rhythm before another vanished catch is authorized.
    restarted = [observation(t, .3 if t % 2 else .7, t) for t in range(11, 17)]
    assert len(cycle(rt, 17.6, restarted)) == 6
    pair = observation(17., .3)
    cycle(rt, 17.7, [pair])
    cycle(rt, 17.8, [pair])
    assert [o.event.t for o in cycle(rt, 18.6)] == [17.]


def test_wrong_next_side_and_offbeat_candidate_do_not_borrow_support():
    for t, x in [(7., .7), (7.5, .3)]:
        rt = established()
        pair = observation(t, x)
        cycle(rt, t+.7, [pair])
        cycle(rt, t+.8, [pair])
        assert cycle(rt, t+1.6) == []


def test_new_same_flight_drop_latches_veto_after_candidate_disappears():
    from juggletrack.types import DropEvent
    rt = established()
    e, a = observation(7., .3)
    cycle(rt, 7.7, [(e, a)])
    cycle(rt, 7.8, [(e, a)])
    continued = a.model_copy(update={'t_end': 7.2})
    drop = DropEvent(t=7., x=.3, arc_id=continued.id, signals=['floor_descent'])
    rt._now = 7.9
    rt._confirm_persistent_catches([], [continued], .7, 6.4, drops=[drop])
    assert rt._pending_catches[0].contradicted
    assert cycle(rt, 8.6) == []  # Current drop list is now empty.


def test_original_below_hand_detection_vetoes_without_drop_candidate():
    from juggletrack.types import Detection
    rt = established()
    e, a = observation(7., .3)
    cycle(rt, 7.7, [(e, a)])
    cycle(rt, 7.8, [(e, a)])
    continued = a.model_copy(update={'t_end': 7.2})
    rt._buffer = [Detection(frame_idx=216, t=7.2, x=.3, y=continued.y_at(7.2))]
    rt._now = 7.9
    rt._confirm_persistent_catches([], [continued], .7, 6.4)
    assert rt._pending_catches[0].contradicted
    assert cycle(rt, 8.6) == []


def test_neighboring_drop_cannot_veto_true_pending_catch():
    from juggletrack.types import DropEvent
    rt = established()
    e, a = observation(7., .3)
    cycle(rt, 7.7, [(e, a)])
    cycle(rt, 7.8, [(e, a)])
    unrelated = a.model_copy(update={'id': 20, 'cx': .7, 't_end': 7.2})
    drop = DropEvent(t=7., x=.7, arc_id=20, signals=['floor_descent'])
    rt._now = 7.9
    rt._confirm_persistent_catches([], [unrelated], .7, 6.4, drops=[drop])
    assert not rt._pending_catches[0].contradicted
    assert [o.event.t for o in cycle(rt, 8.6)] == [7.]


def test_moving_hand_without_new_observed_support_cannot_veto():
    from juggletrack.types import DropEvent
    rt = established()
    e, a = observation(7., .3)
    cycle(rt, 7.7, [(e, a)])
    cycle(rt, 7.8, [(e, a)])
    drop = DropEvent(t=7., x=.3, arc_id=a.id, signals=['floor_descent'])
    rt._now = 7.9
    rt._confirm_persistent_catches([], [a], .5, 6.4, drops=[drop])
    assert not rt._pending_catches[0].contradicted
    assert [o.event.t for o in cycle(rt, 8.6)] == [7.]


def test_fit_extrapolation_without_raw_below_hand_witness_does_not_veto():
    rt = established()
    e, a = observation(7., .3)
    cycle(rt, 7.7, [(e, a)])
    cycle(rt, 7.8, [(e, a)])
    continued = a.model_copy(update={'t_end': 7.2})
    rt._now = 7.9
    rt._confirm_persistent_catches([], [continued], .7, 6.4)
    assert not rt._pending_catches[0].contradicted
    assert [o.event.t for o in cycle(rt, 8.6)] == [7.]


def test_truncated_refit_is_not_new_negative_evidence():
    from juggletrack.types import DropEvent
    rt = established()
    e, a = observation(7., .3)
    rt._now = 14.6  # left guard is7.1; both cached/new arc start6.0.
    continued = a.model_copy(update={'t_end': 7.2})
    from juggletrack.pipeline.realtime import _CatchObservation
    retained = _CatchObservation(e, a, .7, 1, 7.8, witnesses=2)
    assert not rt._retained_flight_contradicted(
        retained, [continued], [DropEvent(t=7., x=.3, arc_id=1, signals=['floor_descent'])],
    )


def mark_slip(rt, arc, now):
    from juggletrack.types import DropEvent

    rt._now = now
    rt._source_frame += 1
    lost = arc.model_copy(update=dict(id=42, missed_fall_t=arc.t_end+.3,
                                     missed_fall_x=arc.cx, missed_fall_y=.94))
    drop = DropEvent(t=arc.t_end, x=arc.cx, arc_id=lost.id,
                     signals=["tracked_descent", "free_fall"])
    return rt._confirm_persistent_catches([], [lost], .7, now-rt.cfg.freeze_s, drops=[drop])


def test_free_fall_survives_a_window_that_loses_the_tail_but_not_the_fit():
    rt = established()
    e, a = observation(7., .3)
    assert mark_slip(rt, a, 8.6) == []
    rt.preview_catches = True
    assert cycle(rt, 8.7, [(e, a)], horizon=6.9) == []
    assert cycle(rt, 8.8, [(e, a)], horizon=6.9) == []
    assert rt.pending_catch_times == ()
    assert cycle(rt, 8.9, [(e, a)]) == []
    neighbor = observation(7., .7, arc_id=42)
    issued = cycle(rt, 9., [(e, a), neighbor])
    assert [o.arc for o in issued] == [neighbor[1]]
    cycle(rt, 16.)
    assert not rt._slipped_fits


def test_early_descent_cannot_override_a_later_catch():
    rt = established()
    e, a = observation(7., .3)
    assert mark_slip(rt, a, 7.9) == []
    assert [o.arc for o in cycle(rt, 8.7, [(e, a)])] == [a]


def test_verified_low_save_overrides_a_slip_under_video_rules(monkeypatch):
    # Live uses rule 2. A return is authoritative only under video rules.
    monkeypatch.setattr("juggletrack.pipeline.realtime.EVENT_RULES", 3)
    rt = established()
    e, a = observation(7., .3)
    assert mark_slip(rt, a, 8.6) == []
    saved = a.model_copy(update=dict(returned_to_hand_t=7.5))
    assert [o.arc for o in cycle(rt, 8.7, [(e, saved)])] == [saved]
