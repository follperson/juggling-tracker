import pytest

from juggletrack.pipeline import realtime
from juggletrack.pipeline.realtime import RealtimeAnalyzer, RealtimeConfig
from juggletrack.sim import simulate_cascade
from juggletrack.types import Arc, DropEvent, Run, SessionResult
from tests.test_realtime import _two_run_stream, frames_of, shift, stream_dets


def test_records_attribute_confirmations_to_two_separated_runs():
    detections = _two_run_stream(gap_s=3.0)
    analyzer = RealtimeAnalyzer()
    states = stream_dets(detections, analyzer)

    assert states[-1].runs_completed == 2
    assert len(analyzer.run_records) == 2
    first, second = analyzer.run_records
    assert first.end_reason == "close"
    assert second.end_reason == "finalize"
    assert first.start_t < first.end_t < second.start_t < second.end_t
    assert first.catches > 0 and second.catches > 0
    assert first.throws > 0 and second.throws > 0
    assert first.drops == second.drops == 0
    assert sum(r.catches for r in analyzer.run_records) == states[-1].catches_total
    # A refit puts the first launch just before each estimated run start.
    assert [r.throws for r in analyzer.run_records] == [9, 9]
    assert states[-1].throws_total == 20


def test_narrow_gap_debounce_keeps_one_record_and_counts_each_catch_once():
    detections = _two_run_stream(gap_s=1.0)
    analyzer = RealtimeAnalyzer()
    states = stream_dets(detections, analyzer)

    assert states[-1].runs_completed == 1
    assert len(analyzer.run_records) == 1
    record = analyzer.run_records[0]
    assert record.end_reason == "finalize"
    assert record.catches == states[-1].catches_total
    assert record.throws == states[-1].throws_total - 1
    assert record.drops == states[-1].drops_total


def test_finalize_closes_open_run_once_without_changing_frame_state_schema():
    detections = _two_run_stream(gap_s=3.0)
    analyzer = RealtimeAnalyzer()
    states = stream_dets(detections, analyzer)
    records = tuple(analyzer.run_records)

    assert [r.end_reason for r in records] == ["close", "finalize"]
    # The stream helper's last state is the finalization state. Its schema
    # stays per-frame counters and current-window data, without a history list.
    assert "run_records" not in states[-1].model_fields_set
    assert analyzer.finalize() == states[-1]
    assert tuple(analyzer.run_records) == records


def test_backdated_open_does_not_reuse_confirmations_or_rewrite_closed_streak():
    analyzer = RealtimeAnalyzer()
    analyzer._run_start = 0.0
    analyzer._now = 4.0
    analyzer._confirmed["catch"].extend([1.0, 2.0])
    analyzer._close_run("close")
    first = analyzer.run_records
    analyzer._run_start = 1.5
    analyzer._now = 6.0
    analyzer._confirmed["catch"].extend([1.2, 5.0])
    assert analyzer.current_streak == 1
    analyzer._close_run("finalize")
    assert analyzer.current_streak == 0
    assert [r.catches for r in first] == [2]
    assert [r.catches for r in analyzer.run_records] == [2, 1]


def _feed(analyzer, detections, until):
    """Feed frames through ``until`` seconds, empty ones past the last detection."""
    by_frame = dict(enumerate(dets for _, dets in frames_of(detections)))
    return [analyzer.feed(by_frame.get(i, []), i / 30) for i in range(int(until * 30) + 1)]


def _last_throw_dropped(n_throws=12, start_s=0):
    sim = simulate_cascade(n_throws=n_throws, drop_at_throw=n_throws - 1)
    return shift(sim.detections, start_s, start_s * 30)


@pytest.mark.parametrize("matching", ["flight", "time", "persistent", "shared"])
@pytest.mark.parametrize("n_throws", [12, 16])
def test_streak_that_ends_on_a_drop_records_the_drop(matching, n_throws):
    analyzer = RealtimeAnalyzer(RealtimeConfig(catch_matching=matching))
    states = _feed(analyzer, _last_throw_dropped(n_throws), until=15.0)

    closed = next(s for s in states if s.runs_completed)
    assert closed.drops_total == 0, "fixture must confirm the drop after the close"
    record, = analyzer.run_records
    assert record.end_reason == "close" and record.end_t == closed.t
    assert record.drops == states[-1].drops_total == 1
    assert analyzer.finalize().drops_total == 1
    assert analyzer.run_records == (record,)


def test_drop_waits_for_finalize_when_practice_stops_right_after_the_close():
    analyzer = RealtimeAnalyzer(RealtimeConfig(drop_freeze_s=4.0))
    states = _feed(analyzer, _last_throw_dropped(), until=9.5)
    record, = analyzer.run_records
    assert (states[-1].drops_total, record.drops) == (0, 0)

    assert analyzer.finalize().drops_total == 1
    assert analyzer.run_records == (record.model_copy(update={"drops": 1}),)


@pytest.mark.parametrize("stop_s", [13.0, 30.0])
@pytest.mark.parametrize("second_drops", [False, True])
def test_drop_confirmed_during_the_next_streak_stays_with_its_own(second_drops, stop_s):
    second = (_last_throw_dropped(start_s=9) if second_drops
              else shift(simulate_cascade(n_throws=12).detections, 9, 270))
    analyzer = RealtimeAnalyzer(RealtimeConfig(drop_freeze_s=5.5))
    states = _feed(analyzer, _last_throw_dropped() + second, until=stop_s)
    reported = [s for s in states if s.drops_total]
    if reported:
        assert reported[0].run_active and reported[0].runs_completed == 1
    final = analyzer.finalize()

    expected = [1, int(second_drops and stop_s > 16)]
    assert [r.drops for r in analyzer.run_records] == expected
    assert final.drops_total == sum(expected)


def _replay_script(monkeypatch, script, until):
    """Feed empty frames while each window analysis reports scripted runs and drops.

    ``script`` maps the current time to run intervals and drop times.
    """
    analyzer = RealtimeAnalyzer()

    def analysis(*_args, **_kwargs):
        runs, drops = script(analyzer._now)
        return SessionResult(
            runs=[Run(start_t=a, end_t=b, catches=0, throws=0) for a, b in runs],
            drops=[DropEvent(t=t, x=0.5, arc_id=None) for t in drops],
        )

    monkeypatch.setattr(realtime, "analyze_detections", analysis)
    states = [analyzer.feed([], i / 30) for i in range(int(until * 30) + 1)]
    return analyzer, states


def test_drop_already_in_a_saved_streak_is_not_counted_by_a_backdated_one(monkeypatch):
    def script(now):
        return [(1.0, min(now, 5.0))] if now < 9.0 else [(4.0, now)], [4.9] if now > 4.9 else []

    analyzer, states = _replay_script(monkeypatch, script, until=12.0)
    assert states[-1].run_active and states[-1].runs_completed == 1
    assert analyzer.finalize().drops_total == 1
    first, second = analyzer.run_records
    assert first.start_t < second.start_t < 4.9 < first.end_t
    assert (first.drops, second.drops) == (1, 0)


@pytest.mark.parametrize("drop_t, expected", [(4.9, [1, 0]), (5.3, [0, 1]), (6.5, [0, 1])])
def test_backdated_streak_takes_only_drops_after_the_last_one_went_quiet(
    monkeypatch, drop_t, expected,
):
    """The first streak's last flight lands at 5.0. The next one is open when the drop arrives."""
    def script(now):
        return ([(1.0, min(now, 5.0))] if now < 7.3 else [(4.0, now)],
                [drop_t] if now > 9.2 else [])

    analyzer, states = _replay_script(monkeypatch, script, until=12.0)
    confirmed = next(s for s in states if s.drops_total)
    assert confirmed.run_active and confirmed.runs_completed == 1
    analyzer.finalize()
    first, second = analyzer.run_records
    assert first.start_t < second.start_t < drop_t < first.end_t
    assert [first.drops, second.drops] == expected


def test_drop_between_streaks_stays_in_the_session_total_only(monkeypatch):
    def script(now):
        return [(1.0, min(now, 5.0))] if now < 11.0 else [(10.0, now)], [8.5] if now > 8.5 else []

    analyzer, _ = _replay_script(monkeypatch, script, until=14.0)
    assert analyzer.finalize().drops_total == 1
    first, second = analyzer.run_records
    assert first.end_t < 8.5 < second.start_t
    assert (first.drops, second.drops) == (0, 0)


def test_drop_first_seen_as_the_next_streak_closes_goes_to_the_earlier_one(monkeypatch):
    def script(now):
        return ([(1.0, min(now, 5.0))] if now < 9.0 else [(9.0, min(now, 10.0))],
                [4.9] if now > 12.1 else [])

    analyzer, states = _replay_script(monkeypatch, script, until=14.0)
    close = next(i for i, s in enumerate(states) if s.runs_completed == 2)
    assert (states[close - 1].drops_total, states[close].drops_total) == (0, 1)
    assert [r.drops for r in analyzer.run_records] == [1, 0]


@pytest.mark.parametrize("second_run, drop_t, expected", [
    ((6.2, 6.5), 6.9, [0, 1]),  # in the silence of both
    ((4.0, 7.0), 4.9, [1, 0]),  # before the silence of both
])
def test_drop_found_after_two_overlapping_streaks_closed(monkeypatch, second_run, drop_t, expected):
    def script(now):
        return [(1.0, min(now, 5.0))] if now < 7.2 else [second_run], [drop_t] if now > 9.5 else []

    analyzer, states = _replay_script(monkeypatch, script, until=13.0)
    first, second = analyzer.run_records
    assert second.start_t < drop_t < first.end_t < second.end_t < 9.5
    assert states[-1].drops_total == 1
    assert [first.drops, second.drops] == expected


def _noisy_short_streak():
    """Eight throws whose last four landings a window first finds after the streak closed."""
    return simulate_cascade(n_throws=8, noise=0.008, dropout=0.25, seed=8)


def test_catches_confirmed_after_the_close_reach_the_streak():
    analyzer = RealtimeAnalyzer()
    by_frame = dict(enumerate(dets for _, dets in frames_of(_noisy_short_streak().detections)))
    history = []
    for i in range(330):
        state = analyzer.feed(by_frame.get(i, []), i / 30)
        records = analyzer.run_records
        saved = sum(r.catches for r in records)
        assert saved + analyzer.current_streak == state.catches_total
        if records and records[0] not in history:
            history.append(records[0])

    at_close, *later = history
    assert at_close.catches == 2
    assert [r.catches for r in later] == [6]
    assert (later[0].start_t, later[0].end_t) == (at_close.start_t, at_close.end_t)
    assert later[0].throws > at_close.throws
    assert at_close.last_catch_t < later[0].last_catch_t < 5.0 < later[0].end_t
    assert analyzer.finalize().catches_total == 6
    assert [r.catches for r in analyzer.run_records] == [6]


HAND = 0.65


def _flight(i, launch, landing, seen_from=None, seen_until=None, height=0.3):
    """A fitted flight between the hands, detected from its launch until it lands by default."""
    start = launch if seen_from is None else seen_from
    apex, half = (launch + landing) / 2, (landing - launch) / 2
    ay = height / half**2
    return Arc(
        id=i, t_start=start, t_end=landing if seen_until is None else seen_until,
        ay=ay, by=2 * ay * (start - apex), cy=HAND - height + ay * (start - apex) ** 2,
        bx=(0.2 if i % 2 else -0.2) / (landing - launch), cx=0.4 if i % 2 else 0.6,
        n_points=12, rmse=0.002,
    )


def _replay_flights(monkeypatch, visible, until, analyzer=None, parallel=(), hand=lambda now: HAND):
    """Analyze scripted flights. ``visible`` gives those a window at the current time finds.

    ``parallel`` are flights that every window rejects as duplicates.
    """
    analyzer = analyzer or RealtimeAnalyzer()

    def analyze(*_args, rejected_parallel=None, **_options):
        if rejected_parallel is not None:
            rejected_parallel.extend(parallel)
        return SessionResult(
            arcs=[a for a in visible(analyzer._now) if a.t_end <= analyzer._now],
            hand_line_y=hand(analyzer._now), meta={"t_last": analyzer._now},
        )

    monkeypatch.setattr(realtime, "analyze_detections", analyze)
    for i in range(int(until * 30) + 1):
        analyzer.feed([], i / 30)
    return analyzer


def test_streak_starts_when_its_first_ball_is_seen_not_at_a_fitted_launch_before_it(monkeypatch):
    """The first flight was seen only as it fell, and its fit rises from before the recording."""
    flights = [_flight(0, -2.5, 1.5, seen_from=0.9)] + [
        _flight(i, 0.6 + 0.45 * i, 1.6 + 0.45 * i) for i in range(1, 7)
    ]
    analyzer = _replay_flights(monkeypatch, lambda now: flights, until=8.0)

    record, = analyzer.run_records
    assert record.start_t == pytest.approx(0.9)
    assert record.last_catch_t == pytest.approx(4.3)
    assert (record.catches, record.throws) == (7, 7)


def test_new_streak_does_not_start_with_the_flights_of_the_last_one(monkeypatch):
    """A window joins the last flights of the closed streak to the first ones of the next."""
    first = [_flight(i, 1 + 0.5 * i, 2 + 0.5 * i) for i in range(5)]
    second = [_flight(10 + i, 6.5 + 1.2 * i, 7.5 + 1.2 * i) for i in range(4)]
    analyzer = _replay_flights(
        monkeypatch, lambda now: first if now < 7.5 else first[-2:] + second, until=15.0,
    )

    closed, following = analyzer.run_records
    assert closed.start_t == pytest.approx(1.0)
    assert following.start_t == pytest.approx(6.5)
    assert (closed.catches, following.catches) == (5, 4)
    assert (closed.throws, following.throws) == (5, 4)


def test_late_catch_goes_to_its_own_streak_while_the_next_one_is_open(monkeypatch):
    """The last landing of the first streak is found only after the second one opened."""
    first = [_flight(i, 1 + 0.5 * i, 2 + 0.5 * i) for i in range(5)]
    second = [_flight(10 + i, 6.1 + i, 7.1 + i) for i in range(4)]
    shown = []

    def visible(now):
        shown.append((analyzer.current_streak, [r.catches for r in analyzer.run_records]))
        return (first if now > 9.5 else first[:-1]) + second

    analyzer = RealtimeAnalyzer()
    _replay_flights(monkeypatch, visible, until=15.0, analyzer=analyzer)

    late = next(i for i, (_, saved) in enumerate(shown) if saved == [5])
    assert shown[late - 1] == (1, [4])
    assert shown[late] == (1, [5])
    assert [(r.catches, r.throws) for r in analyzer.run_records] == [(5, 5), (4, 4)]


@pytest.mark.parametrize("matching", ["flight", "time", "persistent", "shared"])
def test_throw_just_before_the_close_starts_the_next_streak(monkeypatch, matching):
    """The next streak opens only once its first balls have landed, after that throw was confirmed."""
    first = [_flight(i, 1 + 0.5 * i, 2 + 0.5 * i) for i in range(5)]
    second = [_flight(10 + i, 5.6 + 0.9 * i, 6.6 + 0.9 * i) for i in range(5)]
    analyzer = RealtimeAnalyzer(RealtimeConfig(catch_matching=matching))
    _replay_flights(monkeypatch, lambda now: first + second if now < 9 else first[-2:] + second,
                    until=15.0, analyzer=analyzer)

    closed, following = analyzer.run_records
    assert closed.end_t > following.start_t == pytest.approx(5.6)
    assert [(r.catches, r.throws) for r in (closed, following)] == [(5, 5), (5, 5)]


@pytest.mark.parametrize("matching", ["flight", "time", "persistent", "shared"])
def test_first_throw_fitted_into_the_last_streak_stays_with_its_own(monkeypatch, matching):
    """The first ball of the second streak is seen only as it falls. Its fit rises during the first."""
    first = [_flight(i, 1 + 0.5 * i, 2 + 0.5 * i) for i in range(5)]
    second = [_flight(10, 2.8, 8.2, seen_from=7.6)] + [
        _flight(10 + i, 7.5 + 0.6 * i, 8.5 + 0.6 * i) for i in range(1, 5)
    ]
    analyzer = RealtimeAnalyzer(RealtimeConfig(catch_matching=matching))
    _replay_flights(monkeypatch, lambda now: first + second, until=15.0, analyzer=analyzer)

    assert [(r.catches, r.throws) for r in analyzer.run_records] == [(5, 5), (5, 5)]


@pytest.mark.parametrize("last_ball, found, catches, last_catch_t", [
    (_flight(5, 4.2, 4.9), 6.7, 6, 4.9),  # caught in the silence, found after the close
    (_flight(5, 4.1, 5.1, seen_until=4.7), 0, 5, 4.0),  # lost in flight, seen at once
])
def test_new_streak_does_not_start_with_the_last_ball_of_the_one_before(
    monkeypatch, last_ball, found, catches, last_catch_t,
):
    first = [_flight(i, 1 + 0.5 * i, 2 + 0.5 * i) for i in range(5)]
    second = [_flight(10 + i, 6.5 + 1.2 * i, 7.5 + 1.2 * i) for i in range(4)]

    def visible(now):
        if now > 7.5:
            return [first[-1], last_ball, *second]
        return [*first, last_ball] if now > found else first

    closed, following = _replay_flights(monkeypatch, visible, until=15.0).run_records
    assert (closed.catches, closed.last_catch_t) == (catches, pytest.approx(last_catch_t))
    assert (following.catches, following.start_t) == (4, pytest.approx(6.5))


def test_new_streak_does_not_start_before_the_one_it_follows(monkeypatch):
    """The first streak is lost at once, so its silence is counted from before its start."""
    first = [_flight(i, 1.8 + 0.1 * i, 2.5 + 0.1 * i) for i in range(3)]
    second = [_flight(10, 1.7, 3.9)] + [_flight(10 + i, 3.5 + 0.5 * i, 4.5 + 0.5 * i) for i in range(1, 6)]
    closed, following = _replay_flights(
        monkeypatch, lambda now: first if now < 3 else second if now > 6 else [], until=11.0,
    ).run_records
    assert closed.end_t - 2 < 1.7 < closed.start_t == pytest.approx(1.8)
    assert following.start_t == pytest.approx(4.0)


def test_landing_recovered_at_the_close_stays_in_the_closing_streak(monkeypatch):
    first = [_flight(i, 1 + 0.5 * i, 2 + 0.5 * i) for i in range(5)]
    second = [_flight(10 + i, 6.5 + 0.5 * i, 7.5 + 0.5 * i) for i in range(4)]
    analyzer = RealtimeAnalyzer(RealtimeConfig(catch_matching="paired"))
    analyzer.check_parallel = lambda _session, flight: flight
    _replay_flights(monkeypatch, lambda now: first + second, until=12.0, analyzer=analyzer,
                    parallel=[_flight(20, 3.4, 4.4)])

    closed, following = analyzer.run_records
    assert (closed.catches, closed.last_catch_t) == (6, pytest.approx(4.4))
    assert (following.catches, following.start_t) == (4, pytest.approx(6.5))
    assert analyzer.finalize().catches_total == 10


def test_start_stays_when_one_window_joins_an_earlier_toss(monkeypatch):
    """One window loses most flights. The longer gaps between the rest let the toss join them."""
    toss = _flight(50, 1.2, 2.1)
    streak = [_flight(i, 5.6 + 0.8 * i, 6.6 + 0.8 * i) for i in range(8)]
    record, = _replay_flights(
        monkeypatch, lambda now: [toss, streak[0], streak[2]] if 8.6 < now < 8.7 else [toss, *streak],
        until=15.0,
    ).run_records
    assert record.start_t == pytest.approx(5.6)
    assert (record.catches, record.throws) == (8, 8)


def test_first_ball_seen_just_after_it_passed_the_hands_keeps_its_catch(monkeypatch):
    flights = [_flight(0, 1.4, 2.0, seen_from=2.01, seen_until=2.17, height=0.06)] + [
        _flight(i, 1.75 + 0.3 * i, 2.35 + 0.3 * i, height=0.06) for i in range(1, 8)
    ]
    record, = _replay_flights(monkeypatch, lambda now: flights, until=9.0).run_records
    assert record.start_t == pytest.approx(2.0)
    assert (record.catches, record.throws) == (8, 8)


@pytest.mark.parametrize("hands_rise", [0.0, 0.002, -0.002])
def test_first_ball_seen_just_after_it_passed_the_hands_keeps_its_drop(monkeypatch, hands_rise):
    missed = _flight(0, 1.4, 2.0, seen_from=2.01, seen_until=2.17, height=0.06)
    missed = missed.model_copy(update={"missed_fall_t": 2.45})
    flights = [missed] + [
        _flight(i, 1.75 + 0.3 * i, 2.35 + 0.3 * i, height=0.06) for i in range(1, 8)
    ]
    record, = _replay_flights(monkeypatch, lambda now: flights, until=9.0,
                              hand=lambda now: HAND - hands_rise * now).run_records
    assert record.start_t == pytest.approx(2.01, abs=0.001)
    assert (record.catches, record.throws, record.drops) == (7, 8, 1)


def test_late_catch_from_the_middle_of_a_streak_does_not_move_its_last_catch(monkeypatch):
    flights = [_flight(i, 1 + 0.5 * i, 2 + 0.5 * i) for i in range(6)]
    analyzer = _replay_flights(
        monkeypatch, lambda now: flights if now > 8 else flights[:3] + flights[4:], until=7.9,
    )
    at_close, = analyzer.run_records
    for i in range(int(7.9 * 30) + 1, 300):
        analyzer.feed([], i / 30)

    record, = analyzer.run_records
    assert (at_close.catches, record.catches) == (5, 6)
    assert record.last_catch_t == at_close.last_catch_t == pytest.approx(4.5)
