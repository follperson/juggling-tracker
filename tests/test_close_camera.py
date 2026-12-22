"""A close camera shows little height, so gravity is large in frame heights."""
import pytest

from juggletrack.analyze import analyze_detections
from juggletrack.arcs.extract import extract_arcs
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
def test_an_ordinary_view_keeps_the_usual_limit(period_s, g, noise, dropout, hand_sep, seed):
    """The flights of an ordinary view hold the limit at 8. In these five-ball
    cascades a limit of 16 for everyone gives other flights."""
    params = CascadeParams(
        n_balls=5, period_s=period_s, dwell_s=0.2, hand_y=0.85, g=g, hand_sep=hand_sep,
    )
    r = simulate_cascade(
        n_throws=20, params=params, noise=noise, dropout=dropout, include_held=True, seed=seed,
    )
    assert extract_arcs(r.detections) == extract_arcs(r.detections, g_range=(0.1, 8.0))


def test_a_limit_the_caller_sets_is_not_raised():
    r = _cascade(1.0, 0)
    assert extract_arcs(r.detections, g_range=(0.1, 5.0)) == []
