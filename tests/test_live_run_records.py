from juggletrack.pipeline.realtime import RealtimeAnalyzer
from tests.test_realtime import _two_run_stream, stream_dets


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
