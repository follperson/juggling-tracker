import pytest

from juggletrack.pipeline.realtime import RealtimeAnalyzer, RealtimeConfig
from juggletrack.sim import simulate_cascade
from tests.test_realtime import frames_of


@pytest.mark.parametrize("matching", ["flight", "time", "shared", "persistent"])
def test_pending_catches_precede_confirmation_without_changing_counts(matching):
    cfg = RealtimeConfig(catch_matching=matching)
    baseline = RealtimeAnalyzer(cfg)
    preview = RealtimeAnalyzer(cfg)
    preview.preview_catches = True
    confirmed = []
    preview.on_catch_confirmed = lambda event, arc, hand: confirmed.append(event.t)
    saw_early_preview = False
    casc = simulate_cascade(n_throws=12, fps=30.0, seed=1)

    assert preview.pending_catch_times == ()
    for t, dets in frames_of(casc.detections):
        normal_state = baseline.feed(dets, t)
        preview_state = preview.feed(dets, t)
        assert preview_state.model_dump(exclude={"last_analysis_ms"}) == normal_state.model_dump(
            exclude={"last_analysis_ms"},
        )
        assert baseline.pending_catch_times == ()
        if not confirmed and preview.pending_catch_times:
            saw_early_preview = True
        # A pending estimate and a credit must never claim the same
        # scripted landing, including on the frame when credit arrives.
        claimed = set()
        for estimate in (*confirmed, *preview.pending_catch_times):
            landing = min(casc.catch_times, key=lambda ct: abs(estimate - ct))
            assert abs(estimate - landing) <= cfg.event_match_tol
            assert landing not in claimed
            claimed.add(landing)
        for estimate in preview.pending_catch_times:
            assert estimate <= t + 1e-9

    assert saw_early_preview
    ordinary_final = baseline.finalize()
    preview_final = preview.finalize()
    assert preview_final.model_dump(exclude={"last_analysis_ms"}) == ordinary_final.model_dump(
        exclude={"last_analysis_ms"},
    )
    assert preview_final.catches_total == 12
    assert preview.run_records == baseline.run_records
    assert preview.pending_catch_times == ()


@pytest.mark.parametrize("matching", ["flight", "time", "shared", "persistent"])
def test_pending_catches_ignore_single_toss_below_the_run_minimum(matching):
    preview = RealtimeAnalyzer(RealtimeConfig(catch_matching=matching))
    preview.preview_catches = True
    toss = simulate_cascade(n_throws=1, fps=30.0, seed=1)

    for t, dets in frames_of(toss.detections):
        state = preview.feed(dets, t)
        assert preview.pending_catch_times == ()
        assert state.catches_total == 0

    final = preview.finalize()
    assert final.throws_total > 0
    assert final.catches_total == final.runs_completed == 0
    assert preview.pending_catch_times == ()


@pytest.mark.parametrize("seed", [2, 8])  # Continuous fall and a detection gap below the hand.
def test_pending_catch_waits_for_descent_to_stop_at_a_miss(seed):
    casc = simulate_cascade(
        n_throws=16, fps=30, seed=seed, noise=.004, dropout=.15,
        drop_at_throw=8, continue_after_drop=True,
    )
    analyzer = RealtimeAnalyzer()
    analyzer.preview_catches = True
    previewed = []
    for t, dets in frames_of(casc.detections):
        analyzer.feed(dets, t)
        previewed.extend(analyzer.pending_catch_times)
    assert any(t > casc.missed_catch_t for t in previewed)
    assert all(abs(t - casc.missed_catch_t) > analyzer.cfg.event_match_tol for t in previewed)


def test_one_earlier_estimate_can_support_only_one_preview():
    analyzer = RealtimeAnalyzer()
    analyzer._now = 2.1
    analyzer._update_preview([(2., 1.99)])
    assert analyzer.pending_catch_times == ()
    analyzer._now = 2.2
    analyzer._update_preview([(2., 1.99), (2.03, 2.)])
    assert analyzer.pending_catch_times == (2.,)
    analyzer._update_preview([])
    assert analyzer.pending_catch_times == ()


def test_preview_waits_once_for_a_crossing_but_not_for_a_later_refit():
    analyzer = RealtimeAnalyzer()
    analyzer._now = 1.9
    analyzer._update_preview([(2., 1.88), (2.05, 1.89)])
    analyzer._last_state.t = analyzer._now
    analyzer._now = 2.1
    # Only the first flight was observed below the hand line.
    analyzer._update_preview([(2., 2.03), (2.05, 2.05)])
    assert analyzer.pending_catch_times == (2.05,)

    # Both crossings are now old enough, even if the first fit extended.
    analyzer._last_state.t = analyzer._now
    analyzer._now = 2.2
    analyzer._update_preview([(2., 2.13), (2.05, 2.05)])
    assert analyzer.pending_catch_times == (2., 2.05)


def test_delayed_preview_cannot_lend_its_match_to_a_neighbor():
    analyzer = RealtimeAnalyzer()
    analyzer._now = 1.9
    analyzer._update_preview([(2., 1.88)])
    analyzer._last_state.t = analyzer._now
    analyzer._now = 2.1
    analyzer._update_preview([(2., 2.03), (2.05, 2.05)])
    assert analyzer.pending_catch_times == ()
