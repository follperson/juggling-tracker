"""Live mode counts each flight once, however often the window fits it again."""
import pytest

from juggletrack.analyze import AnalyzeConfig
from juggletrack.arcs.fit import fit_arc, points_array
from juggletrack.pipeline import realtime
from juggletrack.types import Detection, SessionResult


def _count(monkeypatch, matcher, flights, hand_lines=(.53, .53)):
    """Feed two balls' points and let the second flight's fit appear 7 frames after the first's.

    Each flight is (first frame, last frame, x at the apex, x speed, apex time).
    """
    def ball(frame, flight):
        _, _, x, speed, top = flight
        t = frame / 25
        return Detection(frame_idx=frame, t=t, x=x + speed * (t - top), y=.4 + .5 * (t - top)**2)

    def analyze(dets, config, *, whole_recording):
        if frame < 96:
            return SessionResult(meta={"t_last": frame / 25})
        second = frame >= 103
        start, end, *_ = flights[second]
        arc = fit_arc(points_array([ball(f, flights[second]) for f in range(start, end + 1)]))
        return SessionResult(arcs=[arc], hand_line_y=hand_lines[second], meta={"t_last": frame / 25})

    monkeypatch.setattr(realtime, "analyze_detections", analyze)
    analyzer = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(
        cadence_frames=1, hand_line_ema_alpha=1., catch_matching=matcher, analyze=AnalyzeConfig(min_arcs=1)))
    reports = []
    analyzer.on_catch_confirmed = lambda event, arc, hand: reports.append(event.t)
    for frame in range(104):
        analyzer.feed([], frame / 25)
    final = analyzer.finalize()
    assert len(reports) == final.catches_total
    return final.catches_total, final.throws_total


@pytest.mark.parametrize("matcher, expected", [("time", (2, 2)), ("flight", (1, 1))])
def test_a_flight_fitted_again_counts_once(monkeypatch, matcher, expected):
    # The hand line moves from .45 to .53 between the fits, which moves the
    # throw and the catch by more than the time tolerance.
    flights = [(42, 58, .5, .1, 2.), (45, 61, .5, .1, 2.)]
    assert _count(monkeypatch, matcher, flights, hand_lines=(.45, .53)) == expected


@pytest.mark.parametrize("matcher, expected", [("time", (1, 1)), ("flight", (2, 2))])
def test_balls_landing_in_both_hands_at_once_both_count(monkeypatch, matcher, expected):
    flights = [(38, 62, .35, .01, 2.), (39, 63, .65, .01, 2.04)]
    assert _count(monkeypatch, matcher, flights) == expected


@pytest.mark.parametrize("second", [
    pytest.param((38, 62, .56, .1, 2.), id="tops-side-by-side"),
    pytest.param((43, 67, .5, .1, 2.2), id="same-path-later"),
])
def test_neighboring_flights_both_count(monkeypatch, second):
    catches, _ = _count(monkeypatch, "flight", [(38, 62, .5, -.1, 2.), second])
    assert catches == 2
