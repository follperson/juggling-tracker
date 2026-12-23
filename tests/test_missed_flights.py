"""A missed ball that touches the hand is a drop. A ball that stays with the hand is a catch."""
from collections import defaultdict

import pytest

from juggletrack.analyze import analyze_detections
from juggletrack.events.missed import mark_missed_flights
from juggletrack.pipeline.realtime import RealtimeAnalyzer
from juggletrack.sim import CascadeParams, simulate_cascade
from juggletrack.types import Arc, Detection

# The floor lies below the picture, as it does when the camera frames the arms.
PARAMS = CascadeParams(floor_y=1.5)
THROW = 8


def _after_contact(*, speed, sideways, gravity=1.0, stops_at=1.1, fps=30.0, goes_on=False):
    """Replace the missed ball's path from the moment it reaches the hand.

    ``speed`` is the share of its downward speed left by the contact and
    ``gravity`` the share of free fall it then follows down to ``stops_at``.
    """
    clip = simulate_cascade(n_throws=16, fps=fps, params=PARAMS, drop_at_throw=THROW, seed=3,
                            noise=0.002, continue_after_drop=goes_on)
    ball = THROW % PARAMS.n_balls + 1
    contact = clip.missed_catch_t
    dets = [d for d, b in zip(clip.detections, clip.ball_ids) if b != ball or d.t <= contact]
    for frame in range(int(contact * fps) + 1, int((contact + 2.0) * fps)):
        dt = frame / fps - contact
        y = PARAMS.hand_y + speed * PARAMS.v0 * dt + gravity * PARAMS.g * dt**2 / 2
        x = PARAMS.hand_x(1 - THROW % 2) + sideways * dt
        y = min(y, stops_at)
        if 0 <= x <= 1 and y <= 1:
            dets.append(Detection(frame_idx=frame, t=frame / fps, x=x, y=y))
    return clip, sorted(dets, key=lambda d: d.frame_idx)


def _live(dets, fps=30.0):
    frames = defaultdict(list)
    for d in dets:
        frames[d.frame_idx].append(d)
    analyzer = RealtimeAnalyzer()
    for frame in range(max(frames) + 1):
        analyzer.feed(frames[frame], frame / fps)
    return analyzer, analyzer.finalize()


@pytest.mark.parametrize("fps", [30.0, 60.0])
@pytest.mark.parametrize("speed, sideways", [(0.3, -0.4), (0.4, 0.0), (0.6, 0.4)])
def test_a_ball_that_falls_on_after_touching_the_hand_is_a_drop(speed, sideways, fps):
    clip, dets = _after_contact(speed=speed, sideways=sideways, fps=fps)
    result = analyze_detections(dets)
    assert sum(run.catches for run in result.runs) == len(clip.catch_times)
    assert [d.t for d in result.drops] == [pytest.approx(clip.missed_catch_t, abs=0.1)]
    assert [run.end_reason for run in result.runs] == ["drop"]


@pytest.mark.parametrize("speed, sideways", [(0.3, -0.4), (0.4, 0.0), (0.6, 0.4)])
def test_live_counting_reports_the_same_drop(speed, sideways):
    clip, dets = _after_contact(speed=speed, sideways=sideways)
    analyzer, final = _live(dets)
    assert final.catches_total == len(clip.catch_times)
    assert analyzer.confirmed_drop_times == (pytest.approx(clip.missed_catch_t, abs=0.1),)


def test_the_fall_is_one_drop_and_no_throw_when_the_other_balls_go_on():
    clip, dets = _after_contact(speed=0.3, sideways=0.0, goes_on=True)
    result = analyze_detections(dets)
    assert len(result.drops) == 1
    assert sum(run.throws for run in result.runs) == len(clip.throw_times)
    assert sum(run.catches for run in result.runs) == len(clip.catch_times)


@pytest.mark.parametrize("motion", [
    pytest.param(dict(gravity=0.5), id="hand-sinks-out-of-the-picture"),
    pytest.param(dict(gravity=1.0), id="hand-sinks-as-fast-as-a-ball-falls"),
    pytest.param(dict(stops_at=0.9), id="ball-stops-low"),
    pytest.param(dict(gravity=0.0), id="hand-holds-still"),
])
def test_a_ball_that_stops_in_the_hand_stays_a_catch(motion):
    clip, dets = _after_contact(speed=0.0, sideways=0.0, **motion)
    result = analyze_detections(dets)
    assert result.drops == []
    assert sum(run.catches for run in result.runs) == len(clip.catch_times) + 1
    assert _live(dets)[1].drops_total == 0


def test_a_flight_split_at_its_top_is_not_a_touch():
    """Its descent reaches a low hand. The depth of that fit decides, as for any other flight."""
    whole = [Arc(id=i, t_start=i, t_end=i + 0.9, ay=2.0, by=-1.8, cy=0.6, bx=0.0, cx=0.2 * i,
                 n_points=28, rmse=0.001) for i in range(4)]
    split = whole[3].model_copy(update={"t_end": 3.5})
    descent = [Detection(frame_idx=frame, t=frame / 30, x=0.6, y=whole[3].y_at(frame / 30))
               for frame in range(106, 121) if whole[3].y_at(frame / 30) <= 0.8]
    later = Detection(frame_idx=150, t=5.0, x=0.1, y=0.1)
    marked = mark_missed_flights([*descent, later], [*whole[:3], split], 0.6, 0.02)
    assert [a.missed_fall_t for a in marked] == [None] * 4


def test_a_touch_below_the_estimated_hand_line_is_still_a_miss():
    """The live hand line moves from one analysis to the next, the missed ball does not."""
    whole = [Arc(id=i, t_start=i, t_end=i + 0.96, ay=2.0, by=-1.8, cy=0.6, bx=0.0, cx=0.2 * i,
                 n_points=29, rmse=0.001) for i in range(4)]
    missed = whole[3]
    fall = [Detection(frame_idx=119 + i, t=missed.t_end + i / 30, x=0.6,
                      y=missed.y_at(missed.t_end) + 0.8 * i / 30 + 2.0 * (i / 30) ** 2)
            for i in range(1, 8)]
    later = Detection(frame_idx=150, t=5.0, x=0.1, y=0.1)
    for hand in (0.6, 0.7):
        marked = mark_missed_flights([*fall, later], whole, hand, 0.02)
        assert [a.id for a in marked if a.missed_fall_t is not None] == [missed.id]
