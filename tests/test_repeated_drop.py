"""One detected fall stays in the rolling window as the hand estimate moves."""

from collections import defaultdict

import pytest

from juggletrack.pipeline.realtime import RealtimeAnalyzer
from juggletrack.types import Arc, Detection, DropEvent

FPS = 30


def _detections():
    frames = defaultdict(list)
    # Three early throws, with the third continuing below the hands.
    # Five later catches at a lower hand height shift the rolling estimate.
    early = [(0.15 + 0.56 * i, 0.44, end_y) for i, end_y in enumerate((0.44, 0.44, 0.89))]
    late = [(5.50 + 0.55 * i, 0.74, 0.74) for i in range(5)]
    for i, (launch, start_y, end_y) in enumerate(early + late):
        for frame in range(round(launch * FPS), round((launch + 3) * FPS)):
            t = frame / FPS
            dt = t - launch
            if dt < 0:
                continue
            y = start_y + 0.60 * dt * (dt - 0.96)
            if dt > 0.48 and y > end_y + 1e-8:
                break
            direction = 1 if i % 2 == 0 else -1
            x = 0.50 + direction * (dt - 0.48) * 0.28
            frames[frame].append(Detection(frame_idx=frame, t=t, x=x, y=y))
    return frames


def test_lowering_the_hands_after_restart_does_not_count_the_same_fall_again():
    analyzer = RealtimeAnalyzer()
    frames = _detections()
    first = None
    for frame in range(315):
        state = analyzer.feed(frames[frame], frame / FPS)
        if state.drops_total and first is None:
            first = frame
    assert first == 143
    assert analyzer.finalize().drops_total == 1
    assert analyzer.confirmed_drop_times == pytest.approx((2.216645,), abs=1e-5)
    assert sum(record.drops for record in analyzer.run_records) == 1


def test_drop_identity_belongs_to_the_fit_and_only_after_confirmation():
    analyzer = RealtimeAnalyzer()
    arc = Arc(id=1, t_start=0.0, t_end=1.4, ay=0.6, by=-0.6, cy=0.5,
              bx=0.2, cx=0.3, n_points=40, rmse=0.001)

    def fall(t, arc_id):
        return DropEvent(t=t, x=0.5, arc_id=arc_id)

    analyzer._confirm_drops([fall(1.0, 1)], [arc], horizon=0.8)
    assert not analyzer.confirmed_drop_times
    analyzer._confirm_drops([fall(1.0, 1)], [arc], horizon=1.0)
    # The same fit has a different ID and a later crossing. Another
    # ball now uses the old ID. Both have the same estimated miss time.
    again = arc.model_copy(update={"id": 2})
    other = arc.model_copy(update={"cx": 0.6})
    analyzer._confirm_drops([fall(1.3, 2), fall(1.3, 1)], [again, other], horizon=2.0)
    assert analyzer.confirmed_drop_times == (1.0, 1.3)
    assert analyzer._unsaved_drops == [1.0, 1.3]


def test_same_cycle_and_unlinked_drops_keep_the_existing_time_rule():
    analyzer = RealtimeAnalyzer()
    falls = [DropEvent(t=t, x=0.5, arc_id=None) for t in (0.5, 0.55)]
    analyzer._confirm_drops(falls, [], horizon=1.0)
    analyzer._confirm_drops(falls, [], horizon=1.0)
    assert analyzer.confirmed_drop_times == (0.5, 0.55)


@pytest.mark.parametrize(("second_x", "times"), [(0.7, (1.0, 1.05)), (0.35, (1.0,))])
def test_a_second_ball_dropped_elsewhere_counts_in_a_later_cycle(second_x, times):
    """Both hands lose a ball, and only the first miss has passed the horizon at first."""
    analyzer = RealtimeAnalyzer()
    falls = [DropEvent(t=1.0, x=0.3, arc_id=None), DropEvent(t=1.05, x=second_x, arc_id=None)]
    for horizon in (1.02, 1.12, 1.22):
        analyzer._confirm_drops(falls, [], horizon=horizon)
    assert analyzer.confirmed_drop_times == times
    assert tuple(analyzer._unsaved_drops) == times


@pytest.mark.parametrize("moved_to", [1.14, 1.2])
def test_a_refit_that_moves_the_miss_along_a_fast_flight_is_the_same_drop(moved_to):
    """The second time is past the tolerance for one event."""
    analyzer = RealtimeAnalyzer()
    arc = Arc(id=1, t_start=0.0, t_end=1.4, ay=0.6, by=-0.6, cy=0.5,
              bx=0.9, cx=-0.5, n_points=40, rmse=0.001)
    refit = arc.model_copy(update={"cy": 0.501})
    for fit, t in ((arc, 1.0), (refit, moved_to)):
        analyzer._confirm_drops([DropEvent(t=t, x=fit.x_at(t), arc_id=1)], [fit], horizon=2.0)
    assert analyzer.confirmed_drop_times == (1.0,)
