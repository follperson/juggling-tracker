"""Causal proposal timing and independent, nonrecycled color cohorts."""
from juggletrack.pipeline.live_color import LiveColorRecovery
from juggletrack.pipeline.realtime import RealtimeConfig
from juggletrack.detect.registered import registered_proposals
from tests.helpers import cli_words
from tests.test_registered import enrollment, stream
from tests.test_color_recovery import shifted_flights


def test_live_color_proposals_equal_offline_with_observed_frame_latency():
    frames = stream([60, 68, 76, 84, 92, 100], [.01, .044, .08, .111, .15, .18])
    color = LiveColorRecovery([enrollment()], RealtimeConfig())
    for index, t, frame in frames:
        color.feed(frame, index, t, [])
        assert all(d.frame_idx <= index-2 for d in color.colors)
    color.finalize(frames[-1][1])
    assert color.colors == list(registered_proposals(frames, [enrollment()], profile_merge_fraction=.75))


def test_cohort_waits_freeze_horizon_and_cannot_recycle_its_source():
    color = LiveColorRecovery([enrollment()], RealtimeConfig())
    color.support.evaluate = lambda arc: dict(veto=False, inconclusive=False, budget_shortage_pairs=0)
    color.colors = shifted_flights(1., 0.)
    end = max(d.t for d in color.colors)
    assert color._analyze(end, final=False) == []
    accepted = color._analyze(end+1.6, final=False)
    assert len(accepted) == 6
    assert color._analyze(end+1.7, final=False) == []
    assert color.finalize(end+1.7) == []
    assert color.catches == 6 and color.runs == 1
    # Later primary discovery of the same physical evidence cannot add to the
    # public count or confirmation ledger, though its own fits remain untouched.
    event, arc, _ = accepted[0]
    assert not color.primary_confirmation(event, arc)
    assert color.suppressed_primary == 1


def test_primary_evidence_and_falling_cohort_cannot_be_supplemented():
    color = LiveColorRecovery([enrollment()], RealtimeConfig())
    color.colors = shifted_flights(1., 0.)
    color.primary = list(color.colors)
    assert color._analyze(6., final=False) == []
    color.primary = []
    color.primary_events = []
    from tests.test_local_cascade import flights

    color.colors = flights(falling=True)
    assert color._analyze(6., final=True) == []


def test_eof_changes_confirmation_horizon_but_keeps_physical_quorum():
    color = LiveColorRecovery([enrollment()], RealtimeConfig())
    color.support.evaluate = lambda arc: dict(veto=False, inconclusive=False, budget_shortage_pairs=0)
    color.colors = shifted_flights(1., 0.)
    end = max(d.t for d in color.colors)
    assert len(color.finalize(end+.1)) == 6


def test_activation_uses_source_timestamps_and_never_consumes_prefix(monkeypatch):
    import juggletrack.pipeline.live_color as module

    called = []
    real = module._components

    def capture(frame, previous, profiles, index, t):
        called.append((index, t, previous is None))
        return real(frame, previous, profiles, index, t)

    monkeypatch.setattr(module, '_components', capture)
    color = LiveColorRecovery([enrollment()], RealtimeConfig(), after=.08)
    frames = stream([60, 68, 76, 84, 92, 100], [.01, .044, .08, .111, .15, .18])
    for index, t, frame in frames:
        color.feed(frame, index, t, [])
        if t <= .08:
            assert color.finalize(t) == []
            assert not color.colors and not color.window
    color.finalize(frames[-1][1])
    assert called == [(3, .111, True), (4, .15, False), (5, .18, False)]
    assert all(d.t > .08 for d in color.colors)


def test_aggregate_catches_leave_primary_throw_run_and_active_counts_unchanged():
    from juggletrack.pipeline.realtime import RealtimeState
    from juggletrack.pipeline.live import _hud_lines

    color = LiveColorRecovery([enrollment()], RealtimeConfig())
    color.catches = 6
    color.runs = 1
    state = color.snapshot(RealtimeState(t=5., catches_total=4, throws_total=7,
                                        runs_completed=2, catches_current_run=3))
    assert state.catches_total == 10 and state.supplemental_catches_total == 6
    assert state.throws_total == 7 and state.runs_completed == 2
    assert state.catches_current_run == 3
    lines = _hud_lines(state, [4, 6], 30.)
    assert lines[0].startswith('primary runs 2  catches 4')
    assert lines[1] == 'color cohorts 1  catches 6'
    assert lines[-1] == 'primary history: 4, 6'
    assert _hud_lines(state, [1, 2], 30.)[-1] == 'other primary catches: 1'
    assert _hud_lines(state, [1, 3], 30.)[-1] == 'primary history: 1, 3'


def test_activation_validated_and_cli_requires_profiles():
    import pytest
    from typer.testing import CliRunner
    from juggletrack.cli import app

    for after in [float('nan'), float('inf'), -1.]:
        with pytest.raises(ValueError, match='finite and nonnegative'):
            LiveColorRecovery([enrollment()], RealtimeConfig(), after=after)
    for value in ['0', '12', 'nan', 'inf', '-1']:
        result = CliRunner().invoke(app, ['live', '--live-recovery-after', value, '--no-display'])
        assert result.exit_code != 0
        assert 'live-recovery' in cli_words(result.output)


def test_activation_on_actual_video_backend_timestamps(tmp_path, monkeypatch):
    from juggletrack.detect.fake import FakeDetector
    from juggletrack.pipeline.live import run_live
    from tests.helpers import write_test_video
    import juggletrack.pipeline.live_color as module

    video = tmp_path/'activation.mp4'
    write_test_video(video, n_frames=60, fps=29.97)
    called = []
    original = module._components

    def capture(frame, previous, profiles, index, t):
        called.append(t)
        return original(frame, previous, profiles, index, t)

    monkeypatch.setattr(module, '_components', capture)
    states = []
    final, _ = run_live(str(video), FakeDetector([]), display=False,
                        recovery_profiles=[enrollment()], recovery_after=1.01,
                        on_state=lambda state, frame: states.append(state.t))
    assert len(states) == 60
    assert called == [t for t in states if t > 1.01]
    assert final.catches_total == 0
    called.clear()
    final, _ = run_live(str(video), FakeDetector([]), display=False,
                        recovery_profiles=[enrollment()], recovery_after=3.)
    assert not called and final.supplemental_catches_total == 0


def test_late_primary_rediscoveries_never_make_supplemental_counts_negative():
    from juggletrack.pipeline.realtime import RealtimeState

    color = LiveColorRecovery([enrollment()], RealtimeConfig())
    color.support.evaluate = lambda arc: dict(veto=False, inconclusive=False, budget_shortage_pairs=0)
    color.colors = shifted_flights(1., 0.)
    accepted = color.finalize(5.)
    assert len(accepted) == 6
    event, arc, _ = accepted[0]
    # Distinct engine confirmations may rediscover the same supplemental flight.
    # Every one is suppressed from the public ledger, not just the first match.
    for _ in range(8):
        assert not color.primary_confirmation(event, arc)
    state = color.snapshot(RealtimeState(t=6., catches_total=8))
    assert state.primary_catches_total == 8
    assert state.supplemental_catches_total == 6
    assert state.suppressed_primary_catches_total == 8
    assert state.catches_total == len(accepted)
    assert state.supplemental_cohort_history == [6]


def test_live_ledger_and_hud_keep_color_identity_after_multiple_primary_matches(tmp_path, monkeypatch):
    from juggletrack.detect.fake import FakeDetector
    from juggletrack.pipeline.live import run_live, _hud_lines
    from juggletrack.pipeline.realtime import RealtimeState
    from tests.helpers import write_test_video
    import juggletrack.pipeline.live as live

    color = LiveColorRecovery([enrollment()], RealtimeConfig())
    color.support.evaluate = lambda arc: dict(veto=False, inconclusive=False, budget_shortage_pairs=0)
    color.colors = shifted_flights(1., 0.)
    event, arc, hand = color.finalize(5.)[0]

    class Primary:
        def __init__(self, config):
            self.cfg = RealtimeConfig()
            self.on_catch_confirmed = None
            self.count = -1

        def feed(self, detections, t):
            self.count += 1
            if self.count:
                self.on_catch_confirmed(event, arc, hand)
            self.state = RealtimeState(t=t, catches_total=self.count)
            return self.state

        def finalize(self):
            return self.state

    def emit_one_color(self, frame, index, t, primary):
        if index:
            return []
        self.catches, self.runs = 1, 1
        self.cohort_history.append(1)
        self.issued.append((event, arc))
        return [(event, arc, hand)]

    monkeypatch.setattr(live, 'RealtimeAnalyzer', Primary)
    monkeypatch.setattr(LiveColorRecovery, 'feed', emit_one_color)
    video = tmp_path / 'late-primary.mp4'
    write_test_video(video, n_frames=9, fps=10)
    ledger, states, hud = [], [], []
    monkeypatch.setattr(live, 'draw_live_text', lambda frame, large, lines: hud.extend(lines))
    final, _ = run_live(str(video), FakeDetector([]), display=False,
                        recovery_profiles=[enrollment()], catch_events=ledger,
                        on_state=lambda state, frame: states.append(state))
    assert final.catches_total == len(ledger) == 1
    assert final.primary_catches_total == 8
    assert final.suppressed_primary_catches_total == 8
    assert final.supplemental_catches_total == 1
    assert [row['evidence_source'] for row in ledger] == ['registered_color_cohort']
    assert all(s.catches_total == 1 and s.supplemental_catches_total == 1 for s in states)
    assert 'color history: 1' in hud
    assert not any(line.startswith('primary history:') for line in hud)
    assert 'combined catches 1  primary overlaps 8' in _hud_lines(final, [], 30.)


def test_distinct_airborne_components_must_appear_together_on_two_source_frames():
    from juggletrack.pipeline.live_color import _overlapping_airborne_props
    from juggletrack.types import Arc, Detection

    arcs = [Arc(id=i, t_start=0, t_end=.6, n_points=10, rmse=0, ay=1,
                by=-.6, cy=.5, bx=0, cx=x) for i, x in enumerate([.3, .7])]
    points = [[Detection(frame_idx=i, t=t, x=a.x_at(t), y=a.y_at(t), w=.02, h=.02)
               for a in arcs] for i, t in enumerate([.2, .3])]
    assert _overlapping_airborne_props(arcs, points[0]+points[1], .6, .02)
    assert not _overlapping_airborne_props(arcs, points[0]+points[0], .6, .02)
    assert not _overlapping_airborne_props(arcs, [points[0][0], points[1][1]], .6, .02)
    assert not _overlapping_airborne_props(arcs, points[0]+points[1], .40, .02)
