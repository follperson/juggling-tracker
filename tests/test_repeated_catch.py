from types import SimpleNamespace

import pytest

from juggletrack.pipeline import realtime
from juggletrack.types import Arc


def _moving_line(monkeypatch, cycles):
    # y = .4 + .2*(dt - .8)**2. The hand line moves the falling
    # crossing from dt=1.30 to dt=1.51, beyond the 150 ms time gate.
    samples = iter(cycles)

    def analyze(*args, **kwargs):
        line, positions = next(samples)
        arcs = [Arc(id=i, t_start=1., t_end=2.5, ay=.2, by=-.32, cy=.528,
                    bx=.1, cx=x, n_points=30, rmse=.001) for i, x in positions]
        return SimpleNamespace(arcs=arcs, hand_line_y=line, meta={'t_last': 2.5})

    monkeypatch.setattr(realtime, 'analyze_detections', analyze)
    return realtime.RealtimeAnalyzer(realtime.RealtimeConfig(
        cadence_frames=1, hand_line_ema_alpha=1., analyze=realtime.AnalyzeConfig(min_arcs=1),
    ))


@pytest.mark.parametrize('final', [False, True])
def test_hand_line_shift_does_not_recount_same_fit(monkeypatch, final):
    engine = _moving_line(monkeypatch, [(.45, [(1, .3)]), (.50, [(7, .3)])])
    issued = []
    engine.on_catch_confirmed = lambda event, arc, line: issued.append(event.t)
    assert engine.feed([], 4.2).catches_total == 1
    state = engine.finalize() if final else engine.feed([], 4.3)
    assert state.catches_total == 1
    assert issued == pytest.approx([2.3])


def test_unready_fits_and_distinct_simultaneous_catches(monkeypatch):
    engine = _moving_line(monkeypatch, [
        (.45, [(1, .3)]), (.45, [(1, .3), (2, .6)]), (.50, [(1, .7)]),
    ])
    assert engine.feed([], 2.6).catches_total == 0
    assert engine.feed([], 4.2).catches_total == 2
    assert engine.feed([], 4.3).catches_total == 3
