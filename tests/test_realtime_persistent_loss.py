"""Scheduled loss transfer controls for the experimental retention path.

Oracle detections test event logic; appearance/detector accuracy is untested.
The six occluded losses retain an existing false catch, pinned as a limitation.
"""
from collections import defaultdict

import pytest

from juggletrack.pipeline.realtime import RealtimeAnalyzer, RealtimeConfig
from juggletrack.sim import simulate_cascade


@pytest.mark.parametrize('fps', [24, 30, 60])
@pytest.mark.parametrize('ending', ['retained', 'loss_then_stop', 'loss_juggling_continues'])
@pytest.mark.parametrize('occluded', [False, True])
def test_scheduled_loss_does_not_gain_retained_false_catch(fps, ending, occluded):
    lost = ending != 'retained'
    simulation = simulate_cascade(
        n_throws=19, seed=26, fps=fps, drop_at_throw=10 if lost else None,
        continue_after_drop=ending == 'loss_juggling_continues',
        frame_count=11*fps, include_held=True,
    )
    arrival = .5 + 10*simulation.params.period_s + simulation.params.flight_s
    frames = defaultdict(list)
    for detection, ball in zip(simulation.detections, simulation.ball_ids):
        if occluded and ball == 10 % 3 + 1 and arrival-.10 <= detection.t < arrival+.15:
            continue
        frames[detection.frame_idx].append(detection)
    rt = RealtimeAnalyzer(RealtimeConfig(catch_matching='persistent'))
    events = []
    rt.on_catch_confirmed = lambda event, arc, hand: events.append(event)
    for frame in range(11*fps):
        rt.feed(frames[frame], frame/fps)
    rt.finalize()
    truth = simulation.catch_times
    assert all(any(abs(event.t-t) <= .15 for event in events) for t in truth)
    extras = sum(not any(abs(event.t-t) <= .15 for t in truth) for event in events)
    assert extras == int(lost and occluded)
    assert len(events) == len(truth) + extras
