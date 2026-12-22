"""A close camera shows little height, so gravity is large in frame heights."""
import pytest

import juggletrack.arcs.extract as extract
from juggletrack.analyze import analyze_detections
from juggletrack.arcs.extract import extract_arcs, fit_gravity_range
from juggletrack.arcs.local_cascade import recover_local_flights
from juggletrack.events.catches import landing_catches
from juggletrack.pipeline.realtime import RealtimeAnalyzer
from juggletrack.sim import CascadeParams, simulate_cascade


def _cascade(metres: float, seed: int):
    params = CascadeParams(period_s=0.25, dwell_s=0.2, hand_y=0.85, g=9.81 / metres)
    return simulate_cascade(n_throws=20, params=params, noise=0.0015, dropout=0.05, seed=seed)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("metres", [1.5, 1.2, 1.0, 0.8])
def test_every_catch_counts_when_the_camera_is_close(metres, seed):
    r = _cascade(metres, seed)
    assert all(0 <= d.y <= 1 for d in r.detections), "the throws stay in the picture"

    offline = analyze_detections(r.detections)
    assert (len(offline.runs), len(landing_catches(offline))) == (1, 20)

    frames = {}
    for d in r.detections:
        frames.setdefault(d.frame_idx, []).append(d)
    live = RealtimeAnalyzer()
    for i in range(max(frames) + 60):
        live.feed(frames.get(i, []), i / 30)
    stats = live.finalize()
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
    monkeypatch.setattr(extract, "fit_gravity_range", lambda g_range, ays: g_range)
    assert flights != extract_arcs(r.detections)


@pytest.mark.parametrize(
    "gravities, upper, expected",
    [
        ([3, 3, 3], 16, 16),  # three flights are too few
        ([3, 3, 3, 3], 16, 8),
        ([7, 7, 7, 7], 16, 9.1),
        ([12, 12, 12, 12], 16, 15.6),
        ([14, 14, 14, 14], 16, 16),
        ([3, 3, 3, 3], 5, 5),  # a caller's limit never rises
        ([6, 6, 6, 14], 16, 8),  # one false curve does not move it
    ],
)
def test_the_limit_fits_the_flights(gravities, upper, expected):
    assert fit_gravity_range((0.1, upper), [g / 2 for g in gravities]) == (
        0.1, pytest.approx(expected),
    )


def test_one_false_curve_does_not_remove_a_recovered_run():
    """Color recovery drops a whole group for one flight with the wrong gravity."""
    params = CascadeParams(g=3.0, hand_y=0.85, hand_sep=0.12)
    r = simulate_cascade(n_throws=16, params=params, noise=0.004, dropout=0.1, seed=0)
    assert [len(g.arcs) for g in recover_local_flights(r.detections)] == [14]


def test_a_limit_the_caller_sets_is_not_raised():
    r = _cascade(1.0, 0)
    assert extract_arcs(r.detections, g_range=(0.1, 5.0)) == []
