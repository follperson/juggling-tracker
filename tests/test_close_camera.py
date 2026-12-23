"""A close camera shows little height, so gravity is large in frame heights."""
import math

import numpy as np
import pytest

import juggletrack.arcs.extract as extract
from juggletrack.analyze import analyze_detections
from juggletrack.arcs.extract import extract_arcs, fit_gravity_range
from juggletrack.arcs.local_cascade import recover_local_flights
from juggletrack.events.catches import landing_catches
from juggletrack.pipeline.realtime import RealtimeAnalyzer
from juggletrack.sim import CascadeParams, simulate_cascade
from juggletrack.types import Detection


def _cascade(metres: float, seed: int):
    params = CascadeParams(period_s=0.25, dwell_s=0.2, hand_y=0.85, g=9.81 / metres)
    return simulate_cascade(n_throws=20, params=params, noise=0.0015, dropout=0.05, seed=seed)


def _shaken(seconds: float, reach: float, *, hz: float = 3.0, balls: int = 1):
    """Balls held and shaken, ``reach`` frame heights each way, left of the juggler."""
    rng = np.random.default_rng(0)
    return [
        Detection(
            frame_idx=i, t=i / 30, x=0.15 + 0.1 * b + rng.normal(0, 0.0015),
            y=0.75 + reach * math.sin(2 * math.pi * hz * i / 30 + b) + rng.normal(0, 0.0015),
        )
        for i in range(round(seconds * 30)) for b in range(balls)
    ]


def _live(dets):
    frames = {}
    for d in dets:
        frames.setdefault(d.frame_idx, []).append(d)
    live = RealtimeAnalyzer()
    for i in range(max(frames) + 60):
        live.feed(frames.get(i, []), i / 30)
    return live.finalize()


def _later(dets, seconds: float):
    return [
        d.model_copy(update={"t": d.t + seconds, "frame_idx": d.frame_idx + round(30 * seconds)})
        for d in dets
    ]


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("metres", [1.5, 1.2, 1.0, 0.8])
def test_every_catch_counts_when_the_camera_is_close(metres, seed):
    r = _cascade(metres, seed)
    assert all(0 <= d.y <= 1 for d in r.detections), "the throws stay in the picture"

    offline = analyze_detections(r.detections)
    assert (len(offline.runs), len(landing_catches(offline))) == (1, 20)

    stats = _live(r.detections)
    assert (stats.runs_completed, stats.catches_total) == (1, 20)


@pytest.mark.parametrize(
    "period_s, g, noise, dropout, hand_sep, seed",
    [
        (0.22, 3.0, 0.002, 0.2, 0.12, 1),
        (0.18, 6.0, 0.004, 0.1, 0.20, 1),
        (0.22, 6.0, 0.004, 0.2, 0.20, 0),
    ],
)
def test_clean_flights_lower_the_limit(monkeypatch, period_s, g, noise, dropout, hand_sep, seed):
    """These five-ball cascades give the flights of a limit of 8. Without the
    lowering they give other flights, so each row still tests it."""
    params = CascadeParams(
        n_balls=5, period_s=period_s, dwell_s=0.2, hand_y=0.85, g=g, hand_sep=hand_sep,
    )
    r = simulate_cascade(
        n_throws=20, params=params, noise=noise, dropout=dropout, include_held=True, seed=seed,
    )
    flights = extract_arcs(r.detections)
    assert flights == extract_arcs(r.detections, g_range=(0.1, 8.0))
    monkeypatch.setattr(extract, "fit_gravity_range", lambda g_range, ays, seconds: g_range)
    assert flights != extract_arcs(r.detections)


@pytest.mark.parametrize("metres, balls", [(1.6, 1), (1.6, 3), (2.0, 1), (2.0, 3)])
def test_shaking_before_a_run_does_not_remove_it(metres, balls):
    """In ten seconds the shakes outnumber the 20 throws. A limit that fits the
    shakes keeps them, and `_gravity_prune` then drops the throws."""
    shaken = _shaken(10, 0.08 / metres, balls=balls)
    r = simulate_cascade(
        n_throws=20, params=CascadeParams(period_s=0.27, dwell_s=0.2, hand_y=0.85, g=9.81 / metres),
        noise=0.0015, dropout=0.05, seed=1,
    )
    catches = landing_catches(analyze_detections(shaken + _later(r.detections, 11)))
    assert sum(c.t > 11 for c in catches) == 20


def test_a_run_of_three_throws_after_long_shaking_counts():
    """Three throws are too few to measure from, and a limit that fits all the
    flights fits the shakes."""
    r = simulate_cascade(
        n_throws=3, params=CascadeParams(period_s=0.27, dwell_s=0.2, hand_y=0.85, g=9.81 / 1.6),
        noise=0.0015, dropout=0.05, seed=1,
    )
    catches = landing_catches(analyze_detections(_shaken(10, 0.05) + _later(r.detections, 11)))
    assert sum(c.t > 11 for c in catches) == 3


def test_live_counting_ignores_long_shaking_before_a_run_of_three():
    r = simulate_cascade(
        n_throws=3, params=CascadeParams(period_s=0.27, dwell_s=0.2, hand_y=0.85, g=9.81 / 2),
        noise=0.0015, dropout=0.05, seed=1,
    )
    shaken = _shaken(10, 0.04)
    assert _live(shaken).catches_total == 0
    assert _live(shaken + _later(r.detections, 11)).catches_total == 3


@pytest.mark.parametrize(
    "flights, upper, expected",
    [
        ([(3, 0.5)] * 3, 16, 16),  # three flights are too few
        ([(3, 0.5)] * 4, 16, 8),
        ([(7, 0.5)] * 4, 16, 9.1),
        ([(12, 0.5)] * 4, 16, 15.6),
        ([(14, 0.5)] * 4, 16, 16),
        ([(3, 0.5)] * 4, 5, 5),  # a caller's limit never rises
        ([(6, 0.5)] * 3 + [(14, 0.5)], 16, 8),  # one false curve does not move it
        ([(3, 0.5)] * 4 + [(12, 0.2)] * 9, 16, 8),  # shakes are too short to count
        ([(3, 0.35)] * 4 + [(12, 0.2)] * 9, 16, 8),  # quick throws are longer than shakes
        ([(3, 0.5)] * 4 + [(12, 0.35)] * 9, 16, 8),  # longer throws outweigh slower shakes
        ([(12, 0.35)] * 4, 16, 15.6),  # quick throws are measured where none is longer
        ([(3, 0.5)] * 3 + [(12, 0.2)] * 9, 16, 8),  # three long flights give no measure
        ([(12, 0.5)] * 3 + [(3, 0.2)] * 9, 16, 8),  # even when their gravity is high
        ([(12, 0.2)] * 4, 16, 8),  # nor do short flights, however high their gravity
        ([(12, 0.2)] * 4, 5, 5),  # and a caller's lower limit stays
    ],
)
def test_the_limit_fits_the_flights(flights, upper, expected):
    ays, seconds = [g / 2 for g, _ in flights], [s for _, s in flights]
    assert fit_gravity_range((0.1, upper), ays, seconds) == (0.1, pytest.approx(expected))


@pytest.mark.parametrize(
    "seconds, reach, pause",
    [
        (0, 0, 0),
        (12, 0.065, 1),  # shakes elsewhere in the gap do not set this run's limit
        (12, 0.04, -6),  # nor do shakes that go on through the run
    ],
)
def test_one_false_curve_does_not_remove_a_recovered_run(seconds, reach, pause):
    """Color recovery drops a whole group for one flight with the wrong gravity."""
    params = CascadeParams(g=3.0, hand_y=0.85, hand_sep=0.12)
    r = simulate_cascade(n_throws=16, params=params, noise=0.004, dropout=0.1, seed=0)
    dets = _shaken(seconds, reach) + _later(r.detections, seconds + pause)
    assert [len(g.arcs) for g in recover_local_flights(dets)] == [14]


def test_color_recovery_finds_a_close_run():
    """Slow shakes before the run do not lower its limit. A limit of 16 admits a
    false curve here, and then finds nothing."""
    params = CascadeParams(period_s=0.25, dwell_s=0.25, g=8.5, hand_y=0.85, hand_sep=0.12)
    r = simulate_cascade(n_throws=16, params=params, noise=0.002, dropout=0.1, seed=2)
    dets = _shaken(12, 0.05, hz=1.5) + _later(r.detections, 13)
    assert [len(g.arcs) for g in recover_local_flights(dets)] == [14]


def test_color_recovery_keeps_a_run_that_the_usual_limit_finds():
    """A false curve passes the limit that fits this run, but not the usual one."""
    params = CascadeParams(period_s=0.35, dwell_s=0.35, g=7.0, hand_y=0.85, hand_sep=0.12)
    r = simulate_cascade(
        n_throws=16, params=params, noise=0.004, dropout=0.1, include_held=True, seed=2,
    )
    assert [len(g.arcs) for g in recover_local_flights(r.detections)] == [13]


def test_a_limit_the_caller_sets_is_not_raised():
    r = _cascade(1.0, 0)
    assert extract_arcs(r.detections, g_range=(0.1, 5.0)) == []
