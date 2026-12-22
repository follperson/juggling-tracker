import pytest

from juggletrack.pipeline import realtime
from juggletrack.pipeline.realtime import RealtimeAnalyzer, RealtimeConfig
from juggletrack.sim import simulate_cascade
from juggletrack.types import DropEvent, Run, SessionResult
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


@pytest.mark.parametrize("drop_t, expected", [(4.9, [1, 0]), (6.5, [0, 1])])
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
