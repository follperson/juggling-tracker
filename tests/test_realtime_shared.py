"""Late refits and distinct crossings in the experimental shared matcher."""
import pytest

from juggletrack.analyze import AnalyzeConfig
from juggletrack.arcs.fit import fit_arc, points_array, record_members
from juggletrack.pipeline import realtime
from juggletrack.types import Detection, SessionResult


@pytest.mark.parametrize("matcher, separate, expected", [
    ("time", False, 2),
    ("flight", False, 1),
    ("shared", False, 1),
    ("shared", True, 2),
])
def test_recut_with_moving_hand_line(monkeypatch, matcher, separate, expected):
    # Two windows observe the same parabola, or two crossing balls visible
    # on alternate frames. Both hand-line changes exceed the time tolerance.
    def sample(frame, speed):
        t = frame / 25
        return Detection(frame_idx=frame, t=t, x=.5 + speed * (t - 2),
                         y=.4 + .5 * (t - 2)**2)

    def analyze(dets, config, *, whole_recording):
        if frame < 96:
            return SessionResult(meta={"t_last": frame / 25})
        second = frame >= 103
        start, end = (49, 63) if second else (42, 58)
        members = [d for d in dets if start <= d.frame_idx <= end
                   and (not separate or d.frame_idx % 2 == int(second))]
        arc = fit_arc(points_array(members), arc_id=int(second))
        assert "_members" not in arc.model_dump()
        return SessionResult(arcs=[arc], hand_line_y=.53 if second else .45,
                             meta={"t_last": frame / 25})

    monkeypatch.setattr(realtime, "analyze_detections", analyze)
    analyzer = realtime.RealtimeAnalyzer(realtime.RealtimeConfig(
        cadence_frames=1, hand_line_ema_alpha=1., catch_matching=matcher,
        analyze=AnalyzeConfig(min_arcs=1)))
    reports = []
    analyzer.on_catch_confirmed = lambda event, arc, hand: reports.append(event.t)
    for frame in range(104):
        points = [sample(frame, .09 if separate and frame % 2 else .25)] if 42 <= frame <= 63 else []
        analyzer.feed(points, frame / 25)
    assert analyzer.finalize().catches_total == len(reports) == expected
    assert reports[0] == pytest.approx(2 + .1**.5)
    if expected == 2:
        assert reports[1] - reports[0] > .15
    assert not record_members.get()
