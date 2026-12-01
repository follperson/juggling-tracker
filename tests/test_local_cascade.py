"""Local recovery needs repeated observed flights, not an expected cadence."""
from juggletrack.arcs.local_cascade import recover_local_flights
from juggletrack.types import Detection


def flights(count=6, *, falling=False, duplicate=False, same_direction=False):
    result = []
    for k in range(count):
        start = k * .3
        for j in range(16):
            dt = j / 30
            x = .35 + .5 * dt if k % 2 == 0 or same_direction else .65 - .5 * dt
            y = .55 - 1.0 * dt + 2 * dt * dt
            if falling and j < 9:
                continue
            d = Detection(frame_idx=round((start + dt) * 30), t=start + dt,
                          x=x, y=y)
            result.append(d)
            if duplicate:
                result.append(d.model_copy(update={"x": x + .002}))
    return result


def test_recovers_witnessed_alternating_flights():
    groups = recover_local_flights(flights())
    assert len(groups) == 1
    assert len(groups[0].arcs) == 6
    assert abs(groups[0].hand_line - .55) < .01


def test_isolated_and_one_direction_do_not_supply_quorum():
    assert not recover_local_flights(flights(3))
    assert not recover_local_flights(flights(same_direction=True))


def test_unwitnessed_apex_and_duplicate_boxes_do_not_supply_quorum():
    assert not recover_local_flights(flights(falling=True))
    assert not recover_local_flights(flights(2, duplicate=True))


def test_full_stream_keeps_distant_heights_independent():
    second = [d.model_copy(update={"t": d.t + 8, "frame_idx": d.frame_idx + 240,
                                  "y": d.y - .2}) for d in flights()]
    groups = recover_local_flights(flights() + second)
    assert len(groups) == 2
    assert abs(groups[0].hand_line - groups[1].hand_line - .2) < .01


def test_descending_floor_paths_cannot_establish_hand_height():
    detections = []
    for k in range(6):
        for j in range(25):
            dt = j / 30
            detections.append(Detection(frame_idx=k * 9 + j, t=k * .3 + dt,
                                        x=.35 + .3 * dt if k % 2 else .65 - .3 * dt,
                                        y=.55 - dt + 2 * dt * dt))
    assert not recover_local_flights(detections)


def test_missing_terminal_descent_does_not_turn_a_projection_into_a_catch():
    # Keep the final apex and most of the descent. Its last three frames,
    # including the reception, are hidden and no later flight is visible.
    partial = [d for d in flights() if d.frame_idx < 58]
    group, = recover_local_flights(partial)
    assert len(group.arcs) == 5
    assert max(a.t_end for a in group.arcs) < 1.8
