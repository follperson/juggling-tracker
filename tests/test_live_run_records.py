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


def _flight(i, launch, landing, seen_from=None):
    """A fitted flight between the hands, detected from ``seen_from`` until it lands."""
    start = launch if seen_from is None else seen_from
    apex, half = (launch + landing) / 2, (landing - launch) / 2
    ay = 0.3 / half**2
    return Arc(
        id=i, t_start=start, t_end=landing, ay=ay, by=2 * ay * (start - apex),
        cy=HAND - 0.3 + ay * (start - apex) ** 2,
        bx=(0.2 if i % 2 else -0.2) / (landing - launch), cx=0.4 if i % 2 else 0.6,
        n_points=12, rmse=0.002,
    )


def _replay_flights(monkeypatch, visible, until, analyzer=None):
    """Analyze scripted flights. ``visible`` gives those a window at the current time finds."""
    analyzer = analyzer or RealtimeAnalyzer()
    monkeypatch.setattr(realtime, "analyze_detections", lambda *_a, **_k: SessionResult(
        arcs=[a for a in visible(analyzer._now) if a.t_end <= analyzer._now], hand_line_y=HAND,
        meta={"t_last": analyzer._now},
    ))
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


def test_start_moves_back_to_a_flight_found_after_the_streak_opened(monkeypatch):
    """The flight that opens the streak is seen late, after an earlier one that a later window finds."""
    flights = [_flight(0, 1.1, 2.1), _flight(1, 2.0, 2.9, seen_from=2.4)] + [
        _flight(i, 1.6 + 0.45 * i, 2.6 + 0.45 * i) for i in range(2, 7)
    ]
    starts, counts = [], []

    def visible(now):
        starts.append(analyzer._run_start)
        counts.append(analyzer.current_streak)
        return flights if now > 5 else flights[1:]

    analyzer = RealtimeAnalyzer()
    _replay_flights(monkeypatch, visible, until=6.0, analyzer=analyzer)
    analyzer.finalize()

    assert list(dict.fromkeys(starts)) == [None, pytest.approx(2.4), pytest.approx(1.1)]
    assert counts == sorted(counts)
    record, = analyzer.run_records
    assert record.start_t == pytest.approx(1.1)
    assert (record.catches, record.throws) == (7, 7)


def test_start_never_moves_back_before_the_streak_it_follows(monkeypatch):
    """The first streak is lost at once, so its silence is counted from before its start."""
    first = [_flight(i, 1.8 + 0.1 * i, 2.5 + 0.1 * i) for i in range(3)]
    second = [_flight(10, 1.7, 3.9)] + [_flight(10 + i, 3.5 + 0.5 * i, 4.5 + 0.5 * i) for i in range(1, 6)]

    def visible(now):
        return first if now < 3 else second if now > 7 else second[1:]

    closed, following = _replay_flights(monkeypatch, visible, until=11.0).run_records
    assert closed.end_t - 2 < 1.7 < closed.start_t == pytest.approx(1.8)
    assert following.start_t == pytest.approx(4.0)


@pytest.mark.parametrize("launch, landing, next_launch, found", [
    (4.2, 4.9, 6.0, 6.7),  # after the close, before the second streak opens
    (4.2, 5.1, 6.1, 9.5),  # after the second streak opened
])
def test_start_never_moves_back_before_the_last_catch_of_the_streak_it_follows(
    monkeypatch, launch, landing, next_launch, found,
):
    """The last ball of the first streak is found late. A later window joins it to the second one."""
    first = [_flight(i, 1 + 0.5 * i, 2 + 0.5 * i) for i in range(5)] + [_flight(5, launch, landing)]
    second = [_flight(10 + i, next_launch + 0.9 * i, next_launch + 1 + 0.9 * i) for i in range(6)]
    closed, following = _replay_flights(
        monkeypatch, lambda now: (first if now > found else first[:-1]) + second, until=15.0,
    ).run_records

    assert (closed.catches, closed.last_catch_t) == (6, pytest.approx(landing))
    assert (following.catches, following.throws) == (6, 6)
    assert following.start_t == pytest.approx(next_launch)


def test_flight_a_little_before_the_start_moves_it(monkeypatch):
    flights = [_flight(0, 1.8, 2.5)] + [_flight(i, 1.55 + 0.45 * i, 2.55 + 0.45 * i) for i in range(1, 7)]
    record, = _replay_flights(
        monkeypatch, lambda now: flights if now > 5 else flights[1:], until=9.0,
    ).run_records
    assert (record.start_t, record.catches, record.throws) == (pytest.approx(1.8), 7, 7)


def test_first_landing_found_late_does_not_go_to_the_last_streak(monkeypatch):
    first = [_flight(i, 1 + 0.5 * i, 2 + 0.5 * i) for i in range(5)]
    second = [_flight(10, 4.9, 5.9), _flight(11, 5.5, 6.8, seen_from=6.2)] + [
        _flight(10 + i, 5.1 + 0.8 * i, 6.1 + 0.8 * i) for i in range(2, 6)
    ]
    analyzer = _replay_flights(
        monkeypatch, lambda now: first + (second if now > 9.5 else second[1:]), until=15.0,
    )

    closed, following = analyzer.run_records
    assert (closed.catches, closed.last_catch_t) == (5, pytest.approx(4.0))
    assert (following.catches, following.start_t) == (6, pytest.approx(4.9))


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
