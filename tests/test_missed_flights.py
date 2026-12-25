"""A missed ball that touches the hand is a drop. A ball that stays with the hand is a catch."""
from collections import defaultdict

import numpy as np
import pytest

from juggletrack.analyze import analyze_detections
from juggletrack.arcs.extract import extract_arcs
from juggletrack.events import missed
from juggletrack.events.catches import derive_events
from juggletrack.events.missed import mark_missed_flights
from juggletrack.pipeline.realtime import RealtimeAnalyzer, RealtimeConfig
from juggletrack.sim import CascadeParams, simulate_cascade
from juggletrack.step_memory import StepMemory, step_memory
from juggletrack.types import Arc, Detection, SessionResult

# The floor lies below the picture, as it does when the camera frames the arms.
PARAMS = CascadeParams(floor_y=1.5)
THROW = 8


def _after_contact(*, speed, sideways, gravity=1.0, stops_at=1.1, fps=30.0, goes_on=False,
                   brakes_after=2.0):
    """Replace the missed ball's path from the moment it reaches the hand.

    ``speed`` is the share of its downward speed left by the contact and
    ``gravity`` the share of free fall it then follows down to ``stops_at``. A hand can
    also brake it evenly to a stop, over 0.11 s from ``brakes_after`` on, and carry it 0.07
    to the other side meanwhile.
    """
    clip = simulate_cascade(n_throws=16, fps=fps, params=PARAMS, drop_at_throw=THROW, seed=3,
                            noise=0.002, continue_after_drop=goes_on)
    ball = THROW % PARAMS.n_balls + 1
    contact = clip.missed_catch_t
    dets = [d for d, b in zip(clip.detections, clip.ball_ids) if b != ball or d.t <= contact]
    for frame in range(int(contact * fps) + 1, int((contact + 2.0) * fps)):
        dt = frame / fps - contact
        free, braked = min(dt, brakes_after), min(max(dt - brakes_after, 0.0), 0.11)
        y = PARAMS.hand_y + speed * PARAMS.v0 * free + gravity * PARAMS.g * free**2 / 2
        y += (speed * PARAMS.v0 + gravity * PARAMS.g * free) * (braked - braked**2 / 0.22)
        x = PARAMS.hand_x(1 - THROW % 2) + sideways * dt + 0.07 * braked / 0.11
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


def test_boxes_without_confidence_show_no_fall():
    """Offline and live, the ball counts as caught, as it does when nothing shows the fall."""
    clip, dets = _after_contact(speed=0.4, sideways=0.0)
    seen = [d for d in dets if d.t <= clip.missed_catch_t]
    mixed = seen + [d.model_copy(update={"confidence": 0.0}) for d in dets[len(seen):]]
    for boxes in (seen, mixed):
        result, (_, final) = analyze_detections(boxes), _live(boxes)
        assert (sum(run.catches for run in result.runs), len(result.drops)) == (9, 0)
        assert (final.catches_total, final.drops_total) == (9, 0)


def test_persistent_catches_do_not_restore_a_slip_after_a_pause():
    clip, dets = _after_contact(speed=0.4, sideways=0.0)
    frames = defaultdict(list)
    for d in dets:
        if d.frame_idx % 2 == 0:
            frames[d.frame_idx].append(d)
    analyzer = RealtimeAnalyzer(RealtimeConfig(catch_matching="persistent"))
    times = []
    analyzer.on_catch_confirmed = lambda e, arc, hand: times.append(e.t)
    # Continuing to film gives the cached pre-contact fit time to mature.
    for frame in range(max(frames) + 1 + 4 * 30):
        analyzer.feed(frames[frame], frame / 30)
    assert analyzer.finalize().catches_total == len(clip.catch_times)
    assert sorted(times) == pytest.approx(sorted(clip.catch_times), abs=0.1)
    assert analyzer.confirmed_drop_times == (pytest.approx(clip.missed_catch_t, abs=0.1),)


@pytest.mark.parametrize("saved", [False, True], ids=["slip", "second-ball"])
@pytest.mark.parametrize("mode", ["persistent", "paired"])
def test_short_fall_after_contact(mode, saved):
    """At half rate the first and last sightings fit different four-frame paths."""
    fps = 25
    clip, dets = _after_contact(speed=0.24, sideways=0.0, gravity=1.4, fps=fps)
    contact = round(clip.missed_catch_t * fps)
    frames = defaultdict(list)
    for d in dets:
        if d.frame_idx % 2:
            continue
        if d.frame_idx == contact + 10 and d.y > PARAMS.hand_y:
            # A small localization error near the bottom of the picture.
            d = d.model_copy(update={"y": d.y + 0.012})
        frames[d.frame_idx].append(d)
    if saved:
        # The hand keeps the ball at the fourth sighting. The fifth box
        # could continue the fall, but it belongs to another ball.
        held = max(frames[contact + 8], key=lambda d: d.y)
        for f in range(contact + 10, contact + 34, 2):
            frames[f].append(held.model_copy(update={
                "frame_idx": f, "t": f / fps, "y": held.y + 0.005,
            }))

    analyzer = RealtimeAnalyzer(RealtimeConfig(catch_matching=mode))
    times = []
    analyzer.on_catch_confirmed = lambda e, arc, hand: times.append(e.t)
    for f in range(max(frames) + 1 + 4 * fps):
        analyzer.feed(frames[f], f / fps)
    analyzer.finalize()
    expected = clip.catch_times + ([clip.missed_catch_t] if saved else [])
    assert sorted(times) == pytest.approx(sorted(expected), abs=0.1)
    drops = [] if saved else [clip.missed_catch_t]
    assert analyzer.confirmed_drop_times == pytest.approx(drops, abs=0.1)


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


def _slow_motion(**motion):
    """The clip recorded at 120 frames per second and played at 30."""
    clip, dets = _after_contact(sideways=0.0, fps=120.0, **motion)
    return clip, [d.model_copy(update={"t": d.frame_idx / 30}) for d in dets]


def test_a_hand_that_sinks_with_the_ball_in_slow_motion_stays_a_catch():
    """The hand brakes the ball 0.22 s after the touch. The slow playback turns that into 0.88 s."""
    _, dets = _slow_motion(speed=0.3, brakes_after=0.22)
    assert analyze_detections(dets).drops == []
    assert _live(dets)[1].drops_total == 0


def test_a_missed_ball_in_slow_motion_is_a_drop():
    clip, dets = _slow_motion(speed=0.45)
    missed = pytest.approx(clip.missed_catch_t * 4, abs=0.2)
    assert [d.t for d in analyze_detections(dets).drops] == [missed]
    assert _live(dets)[0].confirmed_drop_times == (missed,)


def test_a_flight_split_at_its_top_is_not_a_touch():
    """Its descent reaches a low hand. The depth of that fit decides, as for any other flight.

    The ball turns 0.05 s later than the fit says, so it looks slowed as well.
    """
    whole = [Arc(id=i, t_start=i, t_end=i + 0.9, ay=2.0, by=-1.8, cy=0.6, bx=0.0, cx=0.2 * i,
                 n_points=28, rmse=0.001) for i in range(4)]
    split = whole[3].model_copy(update={"t_end": 3.5})
    descent = [Detection(frame_idx=frame, t=frame / 30, x=0.6, y=whole[3].y_at(frame / 30 - 0.05))
               for frame in range(106, 121) if whole[3].y_at(frame / 30 - 0.05) <= 0.8]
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
        (found,) = (a for a in marked if a.missed_fall_t is not None)
        assert found.id == missed.id
        last = fall[-1]
        assert (found.missed_fall_t, found.missed_fall_x, found.missed_fall_y) == (
            last.t, last.x, last.y)


@pytest.mark.parametrize("missed_first", [True, False])
def test_one_fall_ends_only_the_flight_it_continues(missed_first):
    """Two balls reach the hand together, 0.06 apart. One is caught, the other falls on."""
    whole = [Arc(id=i, t_start=i, t_end=i + 0.96, ay=2.0, by=-1.8, cy=0.6, bx=0.0, cx=0.2 * i,
                 n_points=29, rmse=0.001) for i in range(4)]
    missed = whole[3]
    caught = missed.model_copy(update={"id": 4, "cx": 0.66})
    fall = [Detection(frame_idx=119 + i, t=missed.t_end + i / 30, x=0.6,
                      y=missed.y_at(missed.t_end) + 0.8 * i / 30 + 2.0 * (i / 30) ** 2)
            for i in range(1, 8)]
    later = Detection(frame_idx=150, t=5.0, x=0.1, y=0.1)
    pair = [missed, caught] if missed_first else [caught, missed]
    marked = mark_missed_flights([*fall, later], [*whole[:3], *pair], 0.6, 0.02)
    assert [a.id for a in marked if a.missed_fall_t is not None] == [missed.id]


def test_an_untouched_fall_into_a_hand_at_the_picture_edge_is_not_a_miss():
    """Boxes are missing after the top, so the fit stops early and runs ahead of the ball.

    The hand catches the ball below the estimated hand line, where no box shows it.
    """
    whole = [Arc(id=i, t_start=i, t_end=i + 0.92, ay=2.4, by=-2.2, cy=0.68, bx=0.0, cx=0.2 * i,
                 n_points=28, rmse=0.001) for i in range(3)]
    cut = Arc(id=3, t_start=19.0, t_end=19.6, ay=2.69, by=-2.0, cy=0.51, bx=0.17, cx=0.52,
              n_points=19, rmse=0.0047)
    fall = [Detection(frame_idx=593 + i, t=19.77 + i / 30, x=0.65 + 0.005 * i, y=y)
            for i, y in enumerate((0.49, 0.55, 0.63, 0.71, 0.80))]
    later = Detection(frame_idx=611, t=20.37, x=0.63, y=0.97)
    marked = mark_missed_flights([*fall, later], [*whole, cut], 0.68, 0.02)
    assert [a.missed_fall_t for a in marked] == [None] * 4


def _shower(tilt, seed, late):
    """High throws from the left hand, caught by the right one and passed back low.

    The left hand works ``tilt`` lower. No box shows a ball in a hand, and the first box of a
    high throw comes ``late`` seconds after its release.
    """
    rng = np.random.default_rng(seed)
    left, right = (0.41, 0.65 + tilt / 2), (0.59, 0.65 - tilt / 2)
    dets = []
    for throw in range(11):
        start = 0.5 + 0.48 * throw
        for t0, flight, a, b in ((start, 1.13, left, right), (start + 1.21, 0.15, right, left)):
            first = t0 + (late if flight > 1 else 0.0)
            for frame in range(int(first * 30) + 1, int((t0 + flight) * 30) + 1):
                dt = frame / 30 - t0
                x = a[0] + (b[0] - a[0]) * dt / flight
                y = a[1] + ((b[1] - a[1]) / flight - flight) * dt + dt**2
                x, y = (x, y) + rng.normal(0, 0.002, 2)
                dets.append(Detection(frame_idx=frame, t=frame / 30, x=x, y=y))
    return sorted(dets, key=lambda d: d.frame_idx)


@pytest.mark.parametrize("seed, late", [(0, 0.0), (3, 0.0), (0, 0.05), (3, 0.05)])
def test_a_ball_passed_down_to_a_lower_hand_is_not_a_miss(seed, late):
    dets = _shower(0.1, seed, late)
    assert analyze_detections(dets).drops == []
    assert _live(dets)[1].drops_total == 0


def test_a_missed_ball_keeps_the_recovered_catches_of_the_other_balls():
    """Two balls in each hand, both hands throw at once, 0.12 apart. The recovery finds 11 of the
    26 catches, and it skips a recording that already has a drop."""
    rng = np.random.default_rng(0)
    flight, missed, caught, dets = 0.92, 7, 0, []

    def show(frame, x, y):
        if y <= 1:
            x, y = (x, y) + rng.normal(0, 0.002, 2)
            dets.append(Detection(frame_idx=frame, t=frame / 30, x=x, y=min(1, y)))

    for beat in range(15):
        for side in (-1, 1):
            if side == 1 and beat > missed and (beat - missed) % 2 == 0:
                continue
            start, landing = 0.5 + 0.56 * beat, 0.5 + 0.56 * beat + flight
            thrown_x, caught_x = 0.5 + side * 0.03, 0.5 + side * 0.09
            for frame in range(int(start * 30) + 1, int(landing * 30) + 1):
                dt = frame / 30 - start
                show(frame, thrown_x + (caught_x - thrown_x) * dt / flight,
                     0.65 - flight * dt + dt**2)
            lost = side == 1 and beat == missed
            caught += not lost
            for frame in range(int(landing * 30) + 1, int((landing + (1.5 if lost else 0.2)) * 30) + 1):
                dt = frame / 30 - landing
                if lost:
                    show(frame, caught_x, 0.65 + 0.4 * flight * dt + dt**2)
                else:
                    show(frame, caught_x + (thrown_x - caught_x) * dt / 0.2,
                         0.65 + 0.06 * np.sin(np.pi * dt / 0.2))
    result = analyze_detections(sorted(dets, key=lambda d: d.frame_idx))
    assert [d.t for d in result.drops] == [pytest.approx(0.5 + 0.56 * missed + flight, abs=0.1)]
    assert sum(run.catches for run in result.runs) == caught


def test_a_low_save_seen_in_the_video_outranks_the_boxes():
    flight = Arc(id=0, t_start=0.0, t_end=0.9, ay=2.0, by=-1.8, cy=0.6, bx=0.0, cx=0.4,
                 n_points=28, rmse=0.001, missed_fall_t=1.2)
    saved = flight.model_copy(update={"returned_to_hand_t": 1.4})
    assert derive_events([flight], 0.6, rules=3)[1] == []
    assert len(derive_events([saved], 0.6, rules=3)[1]) == 1


def test_a_missed_flight_survives_saving_on_any_clock():
    clip, dets = _after_contact(speed=0.4, sideways=0.0)
    early = [d.model_copy(update={"t": d.t - 100.0}) for d in dets]
    result = analyze_detections(early)
    assert len(result.drops) == 1
    assert SessionResult.model_validate_json(result.model_dump_json()) == result


# Frozen copies of the search for a fall before it took all first boxes together.

def _ref_path_from(boxes, first, gravity, tol):
    dt = boxes[:, 0] - boxes[first, 0]
    second = np.flatnonzero((dt > missed._SEED_SPAN_S[0]) & (dt <= missed._SEED_SPAN_S[1]))
    vx = (boxes[second, 1] - boxes[first, 1]) / dt[second]
    vy = (boxes[second, 2] - boxes[first, 2]) / dt[second] - gravity * dt[second]
    descends = vy > -0.15
    vx, vy = vx[descends, None], vy[descends, None]
    near = ((dt >= 0) & (np.abs(boxes[first, 1] + vx * dt - boxes[:, 1]) < tol)
            & (np.abs(boxes[first, 2] + vy * dt + gravity * dt**2 - boxes[:, 2]) < tol))
    best, frames = np.empty(0, dtype=int), 0
    for on_path in near[np.argsort(-near.sum(axis=1), kind="stable")]:
        rows = np.flatnonzero(on_path)
        if len(rows) <= frames:
            break
        times = np.unique(boxes[rows, 0])
        dropouts = np.flatnonzero(np.diff(times) > missed._MAX_DROPOUT_S)
        if len(dropouts):
            times = times[:dropouts[0] + 1]
            rows = rows[boxes[rows, 0] <= times[-1]]
        if len(times) > frames:
            best, frames = rows, len(times)
    return best


def _ref_fall_after(arc, arcs, boxes, gravity, tol, *, join_short_falls=False):
    x_end, y_end = arc.x_at(arc.t_end), arc.y_at(arc.t_end)
    lo, hi = np.searchsorted(
        boxes[:, 0], [arc.t_end + 1e-6, arc.t_end + missed._FOLLOW_WINDOW_S], side="right")
    after = boxes[lo:hi]
    free = after[:, 2] >= y_end - tol
    for other in arcs:
        # Boxes on a flight that was already under way show another ball.
        if other.id != arc.id and other.t_start <= arc.t_end - 0.1 and other.t_end >= arc.t_end:
            dt = after[:, 0] - other.t_start
            y = other.ay * dt**2 + other.by * dt + other.cy
            free &= ~((after[:, 0] <= other.t_end + 0.1)
                      & (np.abs(other.bx * dt + other.cx - after[:, 1]) < 2 * tol)
                      & (np.abs(y - after[:, 2]) < 2 * tol))
    source = lo + np.flatnonzero(free)
    after = after[free]
    dt = after[:, 0] - arc.t_end
    lead = after[:, 2] - y_end - arc.vy_at(arc.t_end) * dt - gravity * dt**2
    offset = np.hypot(after[:, 1] - x_end, np.maximum(0.0, lead))

    best, start, frames = np.empty(0, dtype=int), 0, missed._MIN_FRAMES - 1
    short = []
    for first in np.flatnonzero((dt <= missed._START_WINDOW_S) & (offset <= missed._START_REACH)):
        rows = _ref_path_from(after, first, gravity, tol)
        seen = len(np.unique(after[rows, 0]))
        if join_short_falls and seen == len(rows) == missed._MIN_FRAMES - 1:
            short.append(rows)
        if seen > frames:
            best, start, frames = rows, first, seen
    joined = False
    if not len(best) and len(short) == 2:
        head, tail = short
        if np.array_equal(head[1:], tail[:-1]):
            best, start = np.append(head, tail[-1]), head[0]
            joined = True
    if not len(best):
        return None
    t, x, y, confidence = after[best].T
    dt = t - t[0]
    weight = np.maximum(confidence, 0.05)
    return missed._Fall(
        rows=tuple(source[best].tolist()), times=tuple(np.unique(t).tolist()),
        x=np.polyfit(dt, x, 1, w=weight), y=np.polyfit(dt, y, 2, w=weight),
        start_vy=float(np.polyfit(dt, y - gravity * dt**2, 1, w=weight)[0]),
        offset=float(offset[start]), joined=joined,
    )


def _bits(fall):
    return fall and (fall.rows, fall.times, fall.x.tobytes(), fall.y.tobytes(), fall.start_vy,
                     fall.offset, fall.joined)


@pytest.mark.parametrize("block_cells", [missed._BLOCK_CELLS, 1])
def test_the_search_for_a_fall_matches_the_reference(block_cells, monkeypatch):
    monkeypatch.setattr(missed, "_BLOCK_CELLS", block_cells)
    rng = np.random.default_rng(23)
    found = 0
    for seed in range(6):
        clip = simulate_cascade(
            n_throws=14, fps=30.0, params=PARAMS, drop_at_throw=THROW, seed=seed, noise=0.003,
            dropout=0.1, false_positives_per_frame=1.0, continue_after_drop=True)
        dets = clip.detections + [
            d.model_copy(update={"x": d.x + 0.01, "confidence": 0.3})
            for d in clip.detections if rng.random() < 0.3]
        boxes = np.array(sorted((d.t, d.x, d.y, d.confidence) for d in dets))
        arcs = extract_arcs(dets)
        gravity = float(np.median([a.ay for a in arcs]))
        for i, arc in enumerate(arcs):
            # A flight cut short leaves the rest of its own path to be found.
            short = arc.model_copy(update={"t_end": arc.t_end - 0.25})
            for flight, tol in ((arc, 0.05), (short, 0.02), (short, 0.05)):
                flights = arcs[:i] + [flight] + arcs[i + 1 :]
                for join in (False, True):
                    fall = missed._fall_after(
                        flight, flights, boxes, gravity, tol, join_short_falls=join)
                    assert _bits(fall) == _bits(_ref_fall_after(
                        flight, flights, boxes, gravity, tol, join_short_falls=join))
                    found += fall is not None
    assert found > 100


def _sparse_slip(seed):
    """A flight that ends at the hand and the few boxes of its fall, as at half the
    frame rate: noisy, with a last box off the path, doubled and with strangers. Some
    fall faster than the search expects, so four boxes fit a path and five do not."""
    rng = np.random.default_rng(seed)
    flight = Arc(id=0, t_start=0.3, t_end=1.0, ay=1.4, by=-0.95, cy=0.8, bx=0.1, cx=0.4,
                 n_points=20, rmse=0.0)
    x_end, y_end = flight.x_at(flight.t_end), flight.y_at(flight.t_end)
    t = flight.t_end + rng.uniform(0.01, 0.08) + rng.uniform(0.045, 0.085) * np.arange(rng.choice([4, 5, 5, 5, 6]))
    dt = t - flight.t_end
    fall = np.column_stack([
        t, x_end + rng.uniform(-0.2, 0.2) * dt, y_end + rng.uniform(0.1, 0.6) * dt + rng.choice([1.4, 1.4, 3.4]) * dt**2,
        rng.uniform(0.3, 1.0, len(t))])
    fall[:, 1:3] += rng.normal(0, rng.choice([0.0, 0.002, 0.004]), (len(t), 2))
    fall[-1, 1:3] += rng.uniform(-0.04, 0.04, 2)
    double = fall[rng.random(len(t)) < rng.choice([0.0, 0.0, 0.2])] + [0, 0.006, 0, 0]
    strangers = np.column_stack([rng.choice(t, 3), rng.uniform(x_end - 0.1, x_end + 0.1, 3),
                                 rng.uniform(y_end, y_end + 0.4, 3), rng.uniform(0.1, 1.0, 3)])
    under_way = [(u, flight.x_at(u), flight.y_at(u), 0.9) for u in np.linspace(0.5, 1.0, 7)]
    boxes = np.concatenate([under_way, fall, double, strangers[:rng.choice([0, 0, 3])]])
    return flight, boxes[np.lexsort(boxes.T[::-1])]


@pytest.mark.parametrize("block_cells", [missed._BLOCK_CELLS, 1])
def test_two_short_falls_join_as_in_the_reference(block_cells, monkeypatch):
    monkeypatch.setattr(missed, "_BLOCK_CELLS", block_cells)
    joined = long_enough = 0
    for seed in range(1000):
        flight, boxes = _sparse_slip(seed)
        for tol in (0.012, 0.02):
            expected = [_ref_fall_after(flight, [flight], boxes, 1.4, tol, join_short_falls=join)
                        for join in (False, True)]
            # Computed, then computed for a memory, then taken from it.
            memory = StepMemory()
            for used in (None, memory, memory):
                token = step_memory.set(used)
                try:
                    falls = [missed._fall_after(flight, [flight], boxes, 1.4, tol, join_short_falls=join)
                             for join in (False, True)]
                finally:
                    step_memory.reset(token)
                assert [_bits(f) for f in falls] == [_bits(f) for f in expected]
            long_enough += expected[0] is not None
            joined += expected[1] is not None and expected[1].joined
    assert joined > 100
    assert long_enough > 100


def _marked(seed, *, join_short_falls=False, shuffled=False):
    """Whether the last of three flights is marked as missed, from the boxes of a sparse slip."""
    flight, boxes = _sparse_slip(seed)
    # A last box long after the fall shows that nothing stopped it.
    boxes = np.concatenate([boxes, [(2.0, 0.1, 0.1, 0.5)]])
    if shuffled:
        boxes = np.random.default_rng(seed).permutation(boxes)
    dets = [Detection(frame_idx=round(t * 1000), t=t, x=x, y=y, confidence=c) for t, x, y, c in boxes.tolist()]
    flights = [flight.model_copy(update={"id": i, "t_start": flight.t_start - 5 + i, "t_end": flight.t_end - 5 + i})
               for i in (1, 2)] + [flight]
    marked = mark_missed_flights(dets, flights, 0.8, 0.012, join_short_falls=join_short_falls)
    return [(a.missed_fall_t, a.missed_fall_x, a.missed_fall_y) for a in marked]


def test_short_falls_join_only_when_asked():
    asked = [seed for seed in range(1000) if _marked(seed, join_short_falls=True) != _marked(seed)]
    assert len(asked) > 15
    for seed in asked:
        assert _marked(seed) == [(None, None, None)] * 3


def test_the_order_of_the_boxes_does_not_matter():
    marks = [_marked(seed) for seed in range(1000)]
    assert marks == [_marked(seed, shuffled=True) for seed in range(1000)]
    assert sum(m[-1][0] is not None for m in marks) > 100
