"""x counts in picture widths, so the same throw moves faster sideways in a narrow picture."""
import math

import pytest

from juggletrack.analyze import AnalyzeConfig, analyze_detections
from juggletrack.arcs.extract import crosses_too_fast, extract_arcs, picture_shape
from juggletrack.arcs.fit import fit_arc, points_array
from juggletrack.arcs.local_cascade import recover_local_flights
from juggletrack.arcs.recover import accept_stable_flights, stable_cohort
from juggletrack.events.carry import trim_hand_carry
from juggletrack.events.catches import landing_catches
from juggletrack.pipeline.realtime import RealtimeAnalyzer
from juggletrack.sim import CascadeParams, simulate_cascade
from juggletrack.types import Arc, Detection

PORTRAIT, LANDSCAPE = 9 / 16, 16 / 9


def _boxed(dets, shape):
    """Give each detection the box of a round ball in a picture of this shape."""
    return [d.model_copy(update={"w": 0.04 / shape, "h": 0.04}) for d in dets]


def _throws(width_m, shape, *, across_m=0.34, balls=3, flight_s=0.55, dwell_s=0.2,
            fps=30.0, noise=0.0015, dropout=0.05, held=False, seed=0):
    params = CascadeParams(
        n_balls=balls, period_s=(flight_s + dwell_s) / balls, dwell_s=dwell_s, hand_y=0.85,
        hand_sep=across_m / width_m, g=9.81 * shape / width_m,
    )
    r = simulate_cascade(
        n_throws=20, fps=fps, params=params, noise=noise, dropout=dropout, include_held=held,
        seed=seed,
    )
    return _boxed(r.detections, shape)


def _offline(dets):
    return len(landing_catches(analyze_detections(dets)))


def _live(dets, fps=30.0):
    frames = {}
    for d in dets:
        frames.setdefault(d.frame_idx, []).append(d)
    live = RealtimeAnalyzer()
    for i in range(max(frames) + round(2 * fps)):
        live.feed(frames.get(i, []), i / fps)
    return live.finalize().catches_total


NARROW = [
    pytest.param(dict(width_m=0.65, shape=PORTRAIT), id="portrait-0.65m"),
    pytest.param(dict(width_m=0.9, shape=PORTRAIT), id="portrait-0.9m"),
    pytest.param(dict(width_m=1.6, shape=LANDSCAPE, across_m=0.6), id="landscape-1.6m"),
    pytest.param(dict(width_m=0.65, shape=PORTRAIT, balls=5, flight_s=0.7), id="five-balls"),
    pytest.param(dict(width_m=1.3, shape=PORTRAIT, balls=1, across_m=0.8), id="one-ball-across"),
]


@pytest.mark.parametrize("fps", [24.0, 30.0, 60.0])
@pytest.mark.parametrize("view", NARROW)
def test_every_catch_counts_in_a_narrow_picture(view, fps):
    assert _offline(_throws(**view, fps=fps)) == 20


@pytest.mark.parametrize("fps", [24.0, 30.0, 60.0])
@pytest.mark.parametrize("view", NARROW)
def test_every_catch_counts_live_in_a_narrow_picture(view, fps):
    assert _live(_throws(**view, fps=fps), fps) == 20


def test_a_long_throw_counts_in_a_wide_picture():
    """2 m in 0.8 s is faster than the limit in metres, but not in picture widths."""
    dets = _throws(4.5, LANDSCAPE, balls=1, across_m=2.0, flight_s=0.8)
    assert (_offline(dets), _live(dets)) == (20, 20)


def test_without_boxes_the_picture_counts_as_landscape():
    dets = _throws(1.6, LANDSCAPE, across_m=0.6)
    bare = [d.model_copy(update={"w": 0.0, "h": 0.0}) for d in dets]
    assert (_offline(bare), _live(bare)) == (20, 20)


def _swings(width_m, shape, *, across_m, seconds=0.35, rise_m=0.15, count=6):
    """A held ball swung in arcs from side to side, with a rest in between."""
    height_m, dets, step = width_m / shape, [], seconds + 0.4
    for i in range(round(30 * count * step)):
        k, t = divmod(i / 30, step)
        u, side = min(t / seconds, 1.0), 1 if k % 2 else -1
        dets.append(Detection(
            frame_idx=i, t=i / 30, x=0.5 + side * across_m / width_m * (0.5 - u),
            y=0.7 - 4 * rise_m / height_m * u * (1 - u),
        ))
    return _boxed(dets, shape)


@pytest.mark.parametrize("width_m, shape", [(1.2, PORTRAIT), (1.6, LANDSCAPE), (3.0, LANDSCAPE)])
def test_a_ball_swung_to_the_side_is_no_throw(width_m, shape):
    swings = _swings(width_m, shape, across_m=0.95)
    assert (_offline(swings), _live(swings)) == (0, 0)


def _arc(start, *, bx=0.1, g=8.0):
    half = math.sqrt(0.4 / (g / 2))
    return Arc(id=round(start), t_start=start, t_end=start + 2 * half, ay=g / 2, by=-g * half,
               cy=0.8, bx=bx, cx=0.2, n_points=20, rmse=0.001)


@pytest.mark.parametrize(
    "g, shape, limit",
    [
        (8.0, PORTRAIT, 2.32),  # 0.69 m wide
        (4.0, PORTRAIT, 1.16),
        (8.0, LANDSCAPE, 0.734),
        (6.0, LANDSCAPE, 0.6),  # 2.9 m wide: the limit in picture widths is higher
        (2.0, PORTRAIT, 0.6),
    ],
)
def test_the_limit_follows_the_width_in_metres(g, shape, limit):
    for direction in (1, -1):
        assert not crosses_too_fast(_arc(0, bx=0.99 * limit * direction, g=g), shape)
        assert crosses_too_fast(_arc(0, bx=1.01 * limit * direction, g=g), shape)


def test_the_boxes_give_the_shape_of_the_picture():
    ball = Detection(frame_idx=0, t=0.0, x=0.5, y=0.5, w=0.08, h=0.045)
    face = ball.model_copy(update={"w": 0.1, "h": 0.2})
    bare = ball.model_copy(update={"w": 0.0, "h": 0.0})
    assert picture_shape([ball] * 5 + [face] * 2 + [bare] * 9) == pytest.approx(PORTRAIT)
    assert picture_shape([bare]) == picture_shape([]) == pytest.approx(LANDSCAPE)


def test_color_recovery_finds_a_run_in_a_narrow_picture():
    dets = _throws(0.9, PORTRAIT)
    assert [len(g.arcs) for g in recover_local_flights(dets)] == [20]
    assert recover_local_flights(_boxed(dets, LANDSCAPE)) == []


def test_a_missed_flight_is_recovered_in_a_narrow_picture():
    counted = [_arc(i) for i in range(14)]
    missed = _arc(15, bx=0.9)

    def recovered(shape):
        return accept_stable_flights(
            counted, [missed], 0.8, resid_tol=0.02, min_points=6, min_duration=0.15,
            cohort=stable_cohort(counted, 0.8, 0.02), shape=shape,
        )[14:]

    assert len(recovered(PORTRAIT)) == 1
    assert recovered(LANDSCAPE) == []


@pytest.mark.parametrize(
    "view, relink",
    [
        (dict(width_m=1.1, noise=0.004, dwell_s=0.3), False),
        (dict(width_m=0.9, noise=0.004), True),
    ],
    ids=["same-links", "new-links"],
)
def test_the_last_catch_is_recovered_in_a_narrow_picture(view, relink):
    """Without the recovery 19 catches count."""
    dets = _throws(shape=PORTRAIT, across_m=0.5, held=True, **view)
    config = AnalyzeConfig(recover_noisy_flights=relink)
    assert len(landing_catches(analyze_detections(dets, config))) == 20


def test_a_flight_inside_a_carry_is_restored_in_a_narrow_picture():
    """Without the restore 18 flights are found."""
    dets = _throws(
        1.1, PORTRAIT, across_m=0.5, held=True, dwell_s=0.45, noise=0.003, dropout=0.3, seed=8,
    )
    assert len(extract_arcs(dets)) == 19


def test_a_flight_merged_with_a_held_ball_is_split_in_a_narrow_picture():
    """The fourth flight lands and the ball rests in the hand. Without the split 5 flights are found."""
    dets = []
    for k in range(6):
        for i in range(12):
            t = i / 30
            dets.append((36 * k + i, 0.2 + 0.7 * t, 1.5 * t * t - 0.66 * t + 0.55))
        if k == 3:
            x, y = dets[-1][1], dets[-1][2]
            dets += [(36 * k + 14 + i, x, y) for i in range(8)]
    arcs = extract_arcs([
        Detection(frame_idx=i, t=i / 30, x=x, y=y, w=0.04 * 16 / 9, h=0.04, confidence=1.0) for i, x, y in dets
    ])
    assert len(arcs) == 6


def test_a_hand_carry_is_trimmed_in_a_narrow_picture():
    dets = []
    for i in range(93):
        u = i / 80
        x = 0.2 + 0.4 * u if u <= 0.9 else 0.56 - 0.3 * (u - 0.9)
        y = 0.4 - u + u * u if u <= 0.9 else 0.31 + 0.6 * (u - 0.9)
        dets.append(Detection(frame_idx=i, t=i / 160, x=x, y=y, confidence=0.9))
    arc = fit_arc(points_array(dets[:89]), 7)
    [trimmed] = trim_hand_carry(_boxed(dets, PORTRAIT), [arc], 0.35, 0.02)
    assert trimmed.t_end < arc.t_end
    assert trim_hand_carry(_boxed(dets, LANDSCAPE), [arc], 0.35, 0.02) == [arc]
