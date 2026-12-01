from collections import deque

import pytest

from juggletrack.pipeline.anchored_prefix import AnchoredPrefixRecovery, PrefixConfirmation
from juggletrack.types import Arc, CatchEvent, Detection


def flight(start, ident=0):
    arc = Arc(id=ident, t_start=start, t_end=start+1, ay=1, by=-1,
              cy=.5, bx=.2, cx=.2, n_points=9, rmse=0)
    return PrefixConfirmation(CatchEvent(t=start+1, x=.4, arc_id=ident), arc, .5, start+2, "alternate")


def ready(points=True):
    engine = AnchoredPrefixRecovery()
    early, first, second = [flight(t, i) for i, t in enumerate((1., 3., 4.))]
    engine._now = 7.
    engine._primary_events = [first, second]
    engine._alternate_events = deque([early, first, second])
    if points:
        engine._points = deque(Detection(frame_idx=i, t=t, x=early.arc.x_at(t),
                                         y=early.arc.y_at(t))
                               for i, t in enumerate((1., 1.5, 2.)))
    return engine


def test_prefix_waits_for_second_anchor_and_issues_at_decision_time():
    engine = ready()
    second = engine._primary_events.pop()
    engine._reconcile()
    assert engine._new == []
    engine._primary_events.append(second)
    engine._reconcile()
    assert [(r.event.t, r.issued_t, r.source) for r in engine._new] == [(2., 7., "supplemental_prefix")]
    engine._reconcile()
    assert engine.supplemental_total == 1


@pytest.mark.parametrize("case", ["ambiguous", "nonconsecutive", "unsupported", "fall_only", "overlap"])
def test_prefix_abstains_without_unique_anchors_and_independent_rise_fall(case):
    engine = ready()
    if case == "ambiguous":
        engine._alternate_events.append(engine._alternate_events[-1])
    elif case == "nonconsecutive":
        engine._alternate_events.insert(2, flight(3.5, 9))
    elif case == "unsupported":
        engine._points.clear()
    elif case == "fall_only":
        engine._points = deque(p for p in engine._points if p.t >= 1.5)
    else:
        engine._primary_events[0] = flight(1.9, 1)
        engine._alternate_events[1] = engine._primary_events[0]
    engine._reconcile()
    assert engine._new == []
    assert engine.supplemental_total == 0


def test_future_observations_rejected_before_mutation():
    engine = AnchoredPrefixRecovery()
    with pytest.raises(ValueError, match="before their observation"):
        engine.feed([], [Detection(frame_idx=1, t=2, x=.5, y=.5)], 1)
    assert engine.primary._source_frame == 0


def test_empty_supplemental_preserves_primary_confirmation_ledger():
    from juggletrack.sim import simulate_cascade
    from juggletrack.pipeline.realtime import RealtimeAnalyzer
    from collections import defaultdict

    data = simulate_cascade(n_throws=12, fps=30, noise=.003, dropout=.1, seed=1)
    frames = defaultdict(list)
    for detection in data.detections:
        frames[detection.frame_idx].append(detection)
    engine = AnchoredPrefixRecovery()
    reference = RealtimeAnalyzer(engine.cfg)
    rows = []
    for index in range(max(frames)+1):
        rows.extend(engine.feed(frames[index], [], index/30))
        reference.feed(frames[index], index/30)
    rows.extend(engine.finalize())
    reference.finalize()
    assert engine.primary._confirmed == reference._confirmed
    assert [r.event.t for r in rows] == reference._confirmed['catch']
    assert engine.supplemental_total == 0
    assert engine.finalize() == []


@pytest.mark.parametrize("competition", ["same_flight", "same_observation"])
def test_competing_prefixes_are_both_withheld(competition):
    engine = ready()
    if competition == "same_flight":
        other = engine._alternate_events[0]
    else:
        # Distinct direction fails same-flight identity, but owns the same
        # central source observation. Neither can establish unique support.
        original = engine._alternate_events[0]
        arc = original.arc.model_copy(update={'bx': -.2, 'cx': .4})
        other = PrefixConfirmation(original.event, arc, .5, 3., 'alternate')
        for i, t in enumerate((1., 2.), 3):
            engine._points.append(Detection(frame_idx=i, t=t, x=arc.x_at(t), y=arc.y_at(t)))
    engine._alternate_events.insert(1, other)
    engine._reconcile()
    assert engine.supplemental_total == 0


@pytest.mark.parametrize("frames", [[], [(1, 0.)], [(0, 1.)], [(0, float('nan'))],
                                   [(0, -.1)], [(0, 0.), (2, .1)], [(0, 0.), (1, 0.)]])
def test_replay_rejects_broken_decoded_receipts(frames):
    from juggletrack.pipeline.anchored_prefix import _propose_anchored_prefix
    with pytest.raises(ValueError, match="frame receipt"):
        _propose_anchored_prefix([], [], frames)


def test_final_primary_backfill_vetoes_provisional_prefix(monkeypatch):
    import juggletrack.pipeline.anchored_prefix as module
    early = flight(0.)
    rows = [PrefixConfirmation(early.event, early.arc, .5, 0., 'supplemental_prefix'),
            PrefixConfirmation(early.event, early.arc, .5, 1., 'primary')]
    class FakeRecovery:
        def __init__(self):
            self.cfg = module.RealtimeConfig()
            self.primary = module.RealtimeAnalyzer(self.cfg)
        def feed(self, primary, supplemental, t):
            return [rows[int(t)]]
        def finalize(self):
            return []
    monkeypatch.setattr(module, 'AnchoredPrefixRecovery', FakeRecovery)
    report = module._propose_anchored_prefix([], [], [(0, 0.), (1, 1.)])
    assert report['catches_total'] == 1
    assert report['supplemental_catches_total'] == 0
    assert len(report['withheld_primary_backfills']) == 1
    assert report['confirmations'][0]['source'] == 'primary'


def test_replay_rejects_combined_stream_as_independent_proposals():
    from juggletrack.pipeline.anchored_prefix import _propose_anchored_prefix
    point = Detection(frame_idx=0, t=0., x=.5, y=.5)
    with pytest.raises(ValueError, match="exclude exact primary rows"):
        _propose_anchored_prefix([point], [point.model_copy()], [(0, 0.)])


@pytest.mark.parametrize("expired", ["primary_anchor", "alternate_candidate"])
def test_expired_prefix_stops_alternate_work_and_preserves_primary(monkeypatch, expired):
    engine = ready()
    if expired == "primary_anchor":
        engine._alternate_events.clear()
    else:
        engine._primary_events.clear()
    monkeypatch.setattr(engine.primary, "feed", lambda positions, t: None)

    def unexpected_alternate_work(*args):
        pytest.fail("expired prefix must stop alternate analysis")

    monkeypatch.setattr(engine.alternate, "feed", unexpected_alternate_work)
    monkeypatch.setattr(engine.alternate, "finalize", unexpected_alternate_work)
    assert engine.feed([], [], 20.) == []
    assert engine._decided
    assert not engine._primary_events
    assert not engine._alternate_events
    assert not engine._points

    later = flight(21.)
    monkeypatch.setattr(engine.primary, "feed", lambda positions, t:
                        engine._primary_confirmation(later.event, later.arc, later.hand_line))
    rows = engine.feed([], [], 24.)
    assert [(row.event.t, row.source) for row in rows] == [(later.event.t, "primary")]
    assert not engine._primary_events
    monkeypatch.setattr(engine.primary, "finalize", lambda: None)
    assert engine.finalize() == []
