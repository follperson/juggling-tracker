import math

import numpy as np
import pytest

from juggletrack.analyze import analyze_detections
from juggletrack.arcs import extract
from juggletrack.arcs.extract import (
    _EM_TIME_MARGIN,
    _GRAVITY_BAND,
    _apexes,
    _em_assign_refit,
    _follow_falls,
    _gravity_prune,
    _exact_margin,
    _grow_flight,
    _keeps_falling,
    _link_fragments,
    _merge_pass,
    _merge_preserves_arc,
    _Moments,
    _prefix_misses,
    _seed_pieces,
    _sink_end,
    _split_ballistic,
    _vertical_motion_unresolved,
    _flight_distorted_by_stationary_merge,
    _flights_distorted_by_two_apex_merge,
    dedup_parallel_arcs,
    extract_arcs,
    filter_static_detections,
)
from juggletrack.arcs.fit import fit_arc, points_array, x_residuals, y_residuals
from juggletrack.arcs.recover import _apex_fits
from juggletrack.events.catches import landing_catches
from juggletrack.sim import CascadeParams, simulate_cascade
from juggletrack.types import Arc, Detection


def match_arcs_to_flights(arcs, result, tol):
    """Return the arcs that match ground-truth (throw, catch) windows 1:1."""
    matched = []
    for th in result.throw_times:
        ca = th + result.params.flight_s
        hits = [a for a in arcs if abs(a.t_start - th) < tol and abs(a.t_end - ca) < tol]
        matched.append((th, hits))
    return matched


def test_clean_run_yields_one_arc_per_throw():
    r = simulate_cascade(n_throws=12, fps=30.0, seed=1)
    arcs = extract_arcs(r.detections)
    assert len(arcs) == 12
    for th, hits in match_arcs_to_flights(arcs, r, tol=0.06):
        assert len(hits) == 1, f"throw at {th} matched {len(hits)} arcs"
    p = r.params
    for a in arcs:
        assert a.ay == pytest.approx(p.g / 2.0, rel=0.05)
    assert arcs == sorted(arcs, key=lambda a: a.t_start)
    assert [a.id for a in arcs] == list(range(12))


def test_noise_and_dropout_still_recovers_all_arcs():
    r = simulate_cascade(n_throws=12, fps=30.0, noise=0.004, dropout=0.15, seed=2)
    arcs = extract_arcs(r.detections)
    assert len(arcs) == 12
    for th, hits in match_arcs_to_flights(arcs, r, tol=0.10):
        assert len(hits) == 1


def test_linker_survives_three_frame_gaps():
    """Turn-4 diagnosis: domain-shifted/outdoor footage doesn't drop so many
    detections overall that ``min_points`` fails -- it clusters the drops
    into 3-4 consecutive-frame gaps that the old 0.12s ``link_max_dt`` budget
    can't bridge (0.12s tolerated zero consecutive misses at 24fps
    stride-2), costing 60% of the outdoor holdout's real misses.

    Reproduce the same failure mode synthetically: a 12-throw cascade at
    24fps (the outdoor clip's approximate frame rate) with a 3-consecutive-
    frame detection gap injected twice per flight (mid-ascent, mid-descent;
    fractional offsets seeded for reproducibility), surgically removing only
    the targeted flight's own points (matched by recomputing its analytic
    position) so other simultaneously-airborne balls in the cascade are left
    untouched.

    Pins both sides of the fix: the legacy 0.12s budget (explicit override,
    stable regardless of the shipped default) stays starved below the 11/12
    recovery bar -- if this ever stops failing, the fixture no longer
    reproduces the diagnosed gap and needs revisiting -- while the shipped
    default must clear that bar.
    """
    fps = 24.0
    dt = 1.0 / fps
    r = simulate_cascade(n_throws=12, fps=fps, seed=2)
    p = r.params
    rng = np.random.default_rng(2)

    def flight_pos(i: int, t: float) -> tuple[float, float]:
        t0 = r.throw_times[i]
        hand = i % 2
        x0, x1 = p.hand_x(hand), p.hand_x(1 - hand)
        dtt = t - t0
        x = x0 + (x1 - x0) * dtt / p.flight_s
        y = p.hand_y - p.v0 * dtt + 0.5 * p.g * dtt * dtt
        return x, y

    gapped = list(r.detections)
    for i in range(12):
        # mid-ascent and mid-descent windows, each jittered within its band
        for frac in (0.25 + 0.1 * rng.random(), 0.55 + 0.1 * rng.random()):
            center = r.throw_times[i] + frac * p.flight_s
            frame0 = round(center / dt)
            drop_ts = [(frame0 + k) * dt for k in range(3)]  # 3 consecutive frames
            keep = []
            for d in gapped:
                hit = any(
                    abs(d.t - tt) < 1e-6
                    and abs(d.x - flight_pos(i, tt)[0]) < 1e-4
                    and abs(d.y - flight_pos(i, tt)[1]) < 1e-4
                    for tt in drop_ts
                )
                if not hit:
                    keep.append(d)
            gapped = keep

    starved = extract_arcs(gapped, link_max_dt=0.12)
    assert len(starved) < 11, (
        f"expected the legacy 0.12s budget to still be starved by these gaps "
        f"(got {len(starved)}/12); fixture no longer reproduces the diagnosed failure"
    )

    recovered = extract_arcs(gapped)  # shipped default
    assert len(recovered) >= 11, f"only recovered {len(recovered)}/12 arcs"


def _carried_ball(n_flights=8, fps=30.0, flight_s=0.6, carry_s=0.3, ay=2.0, sink=False,
                  fall=False, fall_share=1.0, hand_y=0.7, sides=(0.35, 0.65), t0=0.0):
    """One ball as a detector that never loses it reports it: a flight from
    one hand to the other, then a carry in which the hand dips with the ball
    before it throws it back. With ``sink`` the last carry is replaced by
    the ball sinking with the hand at half the speed it landed at, until the
    track ends. With ``fall`` the hand touches the ball instead: it keeps
    falling under gravity at a quarter of its landing speed, as a dropped ball
    does, until the track ends. ``fall_share`` scales that gravity: below 1
    the hand still holds the ball and lowers it. The track starts at ``t0``.
    Returns the detections and each flight's (throw, catch) times."""
    dip = 0.05
    cycle = flight_s + carry_s
    dets = []
    for f in range(round(n_flights * cycle * fps)):
        t = f / fps
        k, phase = int(t // cycle), t % cycle
        x0, x1 = sides[k % 2], sides[(k + 1) % 2]
        if phase <= flight_s:
            x = x0 + (x1 - x0) * phase / flight_s
            y = hand_y - ay * flight_s * phase + ay * phase * phase
        elif sink and k == n_flights - 1:
            x = x1
            y = hand_y + 0.5 * ay * flight_s * (phase - flight_s)
        elif fall and k == n_flights - 1:
            p = phase - flight_s
            x = x1
            y = hand_y + 0.25 * ay * flight_s * p + fall_share * ay * p * p
        else:
            x = x1
            y = hand_y + dip * np.sin(np.pi * (phase - flight_s) / carry_s)
        dets.append(Detection(frame_idx=f + round(t0 * fps), t=t0 + t, x=x, y=y))
    return dets, [(t0 + k * cycle, t0 + k * cycle + flight_s) for k in range(n_flights)]


def test_a_ball_tracked_through_its_carries_yields_one_arc_per_flight():
    """GitHub issue #7. When the detector never loses a ball, the linker
    joins flight, carry, flight into one fragment, and splitting it left to
    right cuts inside the flights. Those pieces join half a flight to part
    of a carry, fit a gravity far below the flight's and are pruned. Each
    flight must still come out as one arc, from its throw to its catch, with
    the flight's own gravity."""
    dets, flights = _carried_ball()
    assert len(_link_fragments(_sorted_points(dets), 0.18, 0.08)) == 1
    arcs = extract_arcs(dets)
    assert len(arcs) == len(flights)
    for (t_throw, t_catch), arc in zip(flights, arcs):
        assert arc.t_start == pytest.approx(t_throw, abs=0.05)
        assert arc.t_end == pytest.approx(t_catch, abs=0.1)
        assert arc.ay == pytest.approx(2.0, rel=0.05)


def test_a_flight_stops_growing_where_the_ball_leaves_its_x_line():
    """A flight grows only onto points that lie on its parabola in y and
    within 2 * resid_tol of its x line. After this flight the track stays on
    the parabola in y but moves 0.05 to 0.07 off the x line, as a hand that
    pulls the ball sideways or another ball would. Growth must stop at the
    catch and keep the flight. A flight that took those points in would fail
    the check that every x lies near one line, and be lost."""
    rows = [[f / 30, 0.35 + 0.5 * f / 30, 0.7 - 1.2 * f / 30 + 2.0 * (f / 30) ** 2, 1.0] for f in range(19)]
    for f, dx in zip(range(19, 22), (0.05, 0.06, 0.07)):
        t = f / 30
        rows.append([t, 0.35 + 0.5 * t - dx, 0.7 - 1.2 * t + 2.0 * t * t, 1.0])
    grown = _grow_flight(rows, apex=9, free=0, swing=0.04, resid_tol=0.02, margin=1e-7)
    assert grown is not None
    lo, hi, ay = grown
    assert (lo, hi) == (0, 18)
    assert ay == pytest.approx(2.0)


def test_a_top_seen_on_fewer_than_four_points_does_not_grow():
    """A flight starts from the points within 2 * resid_tol of its apex
    height, and needs at least four of them to show its curvature above the
    noise. A ball at rest whose track jumps up for three frames, 0.035, 0.05
    and 0.035 above where it rests, tops out on three such points and is
    no flight."""
    lift = {10: 0.035, 11: 0.05, 12: 0.035}
    rows = [[f / 30, 0.5, 0.6 - lift.get(f, 0.0), 1.0] for f in range(24)]
    assert _grow_flight(rows, apex=11, free=0, swing=0.04, resid_tol=0.02, margin=1e-7) is None


def test_a_dip_smaller_than_the_swing_on_the_way_up_is_no_top():
    """A track tops out where it climbed 2 * resid_tol and then fell as far.
    A hand lifts the ball 0.06, lets it sink back 0.03, then lifts it on and
    throws it to 0.55. The 0.03 dip is wobble, so the throw's top is the
    only apex."""
    ys = [0.7] * 5 + [0.67, 0.64, 0.655, 0.67, 0.62, 0.58, 0.55, 0.58, 0.63, 0.7]
    assert _apexes(ys, 0.04) == [11]


def test_the_ball_stays_in_the_hand_down_to_its_lowest_point_after_the_catch():
    """After a catch the ball sinks with the hand to its lowest point before
    the hand lifts it, and those points are in the hand. Here the hand holds
    the ball near the catch height for three frames, none below the catch
    point, then lifts it 0.05. The three frames are still the ball in the
    hand: the sink runs to the lowest of them."""
    ys = [0.55, 0.58, 0.63, 0.7, 0.695, 0.698, 0.69, 0.65]
    assert _sink_end(ys, 3, 0.04) == 5


def test_the_sink_ends_where_the_hand_lifts_the_ball_by_the_swing():
    """The sink ends at its lowest point once the track climbs 2 * resid_tol
    above it: the hand has started the next throw. Here the hand sinks to
    0.75 and lifts the ball 0.05, and the ball then falls past 0.78, as a
    low throw that is not caught does. Those later points are the throw's,
    not the hand's, so the sink still ends at 0.75."""
    ys = [0.55, 0.58, 0.63, 0.7, 0.73, 0.75, 0.72, 0.7, 0.74, 0.78]
    assert _sink_end(ys, 3, 0.04) == 5


def test_a_ball_let_go_on_the_way_down_does_not_grow_into_a_flight():
    """A flight is seen over its top: its fit climbs to the apex and falls
    from it inside the run. A hand lifts the ball 0.1 and lets it go while
    moving down, so it falls from its first free point on a parabola whose
    vertex lies 0.5 s before that point (slow motion, ay 0.2). The track tops
    out there, and the fall bends enough to clear 2 * resid_tol, but the run
    never climbs, so it is no flight."""
    rows = [[f / 30, 0.5, 0.7, 1.0] for f in range(10)]
    rows += [[10 / 30, 0.5, 0.645, 1.0]]
    for f in range(11, 42):
        p = (f - 11) / 30
        rows.append([f / 30, 0.5, 0.6 + 0.2 * p + 0.2 * p * p, 1.0])
    assert _grow_flight(rows, apex=11, free=0, swing=0.04, resid_tol=0.02, margin=1e-7) is None


def test_a_fragment_the_shipped_split_cuts_at_the_hands_keeps_that_split():
    """Apex seeding replaces the left-to-right split only in a fragment where
    one of its pieces ends inside a flight. Here the ball turns at each hand
    with no carry, and crosses fast enough that the split cuts right at each
    turn, so every piece is one whole flight. The fragment must keep exactly
    the shipped pieces. With three pieces, each piece's place in the
    fragment has to be counted on from the end of the one before."""
    dets, flights = _carried_ball(n_flights=3, carry_s=0.0, ay=1.0, sides=(0.2, 0.8))
    arr = _sorted_points(dets)
    (frag,) = _link_fragments(arr, 0.18, 0.08)
    cut = _seed_pieces(arr, frag, 0.02)
    assert cut.flights == []
    assert cut.pieces == _split_ballistic(arr, frag, 0.02)
    assert len(cut.pieces) == len(flights)


def test_a_flight_whose_top_noise_hides_still_yields_an_arc():
    """Detector noise can hide the curvature at a flight's top, and then the
    flight does not grow from its apex. With noise of 0.008 and this seed,
    that happens to the fourth flight (measured). The track still tops out
    between the third and fifth flights, so the ball there is in the air,
    not in a hand, and that flight must come out as an arc like the others.
    On simulated real-time 3-ball footage at this noise, 464 of 480 catches
    match. With such a stretch deleted as a ball in a hand, 390 do.
    The carries between the other flights are still a ball in a hand, so no
    arc bends into them and each keeps the flights' gravity."""
    dets, flights = _carried_ball()
    rng = np.random.default_rng(14)
    dets = [
        Detection(frame_idx=d.frame_idx, t=d.t, x=d.x + rng.normal(0, 0.008), y=d.y + rng.normal(0, 0.008))
        for d in dets
    ]
    arcs = extract_arcs(dets)
    assert len(arcs) == len(flights)
    for (t_throw, t_catch), arc in zip(flights, arcs):
        assert arc.t_start == pytest.approx(t_throw, abs=0.1)
        assert arc.t_end == pytest.approx(t_catch, abs=0.1)
        assert arc.ay == pytest.approx(2.0, rel=0.15)


def test_no_arc_takes_in_the_ball_sinking_with_the_hand_after_the_last_flight():
    """After its last catch the ball sinks with the hand, slower than it
    fell, and the track ends there. An arc fitted to that stretch alone has
    its apex out of view and counts the catch a second time (measured on
    ss423_id_017), and a flight arc that takes it in bends toward the hand
    and ends after the catch. The last flight's arc must end at its catch,
    with the flight's own gravity."""
    dets, flights = _carried_ball(sink=True)
    arcs = extract_arcs(dets)
    assert len(arcs) == len(flights)
    assert arcs[-1].t_end == pytest.approx(flights[-1][1], abs=1 / 30)
    assert arcs[-1].ay == pytest.approx(2.0, rel=0.02)


def test_a_short_noisy_sink_in_slow_motion_stays_in_the_hand():
    """In slow motion gravity bends a 0.3 s stretch by less than the noise,
    so a ball that sinks with the hand for that long after its last catch
    can fit the flights' gravity by chance (measured with this seed: ay
    within the band). It is still a ball in a hand: the last flight's arc
    must end at its catch and keep its gravity, not bend on into the sink.
    Without the stretch-length check, one saved recording loses a catch
    this way."""
    dets, flights = _carried_ball(n_flights=5, flight_s=3.0, carry_s=0.3, ay=0.08, sink=True)
    rng = np.random.default_rng(48)
    dets = [
        Detection(frame_idx=d.frame_idx, t=d.t, x=d.x + rng.normal(0, 0.005), y=d.y + rng.normal(0, 0.005))
        for d in dets
    ]
    arcs = extract_arcs(dets)
    assert len(arcs) == len(flights)
    assert arcs[-1].t_end == pytest.approx(flights[-1][1], abs=0.1)
    assert arcs[-1].ay == pytest.approx(0.08, rel=0.02)


def test_a_ball_that_falls_on_after_the_last_flight_keeps_its_fall_as_an_arc():
    """A hand that touches the ball without catching it leaves it falling to
    the floor. That fall is no carry: it moves on a parabola with the
    flights' gravity, and the drop detector needs its arc to see the ball end
    below the hands (measured on flywheel-t2/analyze-ftv2c/af1 at 35.9 s)."""
    dets, flights = _carried_ball(fall=True)
    arcs = extract_arcs(dets)
    assert len(arcs) == len(flights) + 1
    landing, end = flights[-1][1], max(d.t for d in dets)
    flight, fall = arcs[-2], arcs[-1]
    assert flight.t_end == pytest.approx(landing, abs=1 / 30)
    assert flight.ay == pytest.approx(2.0, rel=0.02)
    assert landing - 1e-6 <= fall.t_start <= landing + 1 / 30 + 1e-6
    assert fall.t_end == pytest.approx(end, abs=1e-6)
    assert fall.ay == pytest.approx(2.0, rel=0.02)


def test_a_ball_the_hand_lowers_after_the_last_flight_stays_in_the_hand():
    """A fall moves with the flights' gravity. A ball that speeds up at half
    of it after its last catch is still held: the hand lowers it. That
    stretch is no fall, so no arc may be fitted to it, and the last flight's
    arc must end at its catch with the flights' gravity rather than bend on
    into the hand."""
    dets, flights = _carried_ball(fall=True, fall_share=0.5)
    arcs = extract_arcs(dets)
    assert len(arcs) == len(flights)
    assert arcs[-1].ay == pytest.approx(2.0, rel=0.02)
    assert arcs[-1].t_end == pytest.approx(flights[-1][1], abs=0.5 / 30)


def test_a_throw_after_the_last_whole_flight_still_yields_an_arc():
    """The points after a fragment's last flight and its sink go to the
    left-to-right split, so a throw there still gets an arc when it has no
    apex to grow from. Here the hand hides the ball for 0.1 s in the last
    carry, and the track ends 0.1 s after the last throw tops out, so that
    throw falls less than 2 * resid_tol in view. Its arc still takes in the
    end of the carry (measured: it starts 0.07 s before the throw, at ay
    1.5), a limit of that split, but the throw must not be lost."""
    dets, flights = _carried_ball()
    (_, catch), (throw, _) = flights[-2], flights[-1]
    hidden, end = (catch + throw) / 2, throw + 0.4
    dets = [d for d in dets if d.t <= end + 1e-9 and abs(d.t - hidden) >= 0.05]
    arcs = extract_arcs(dets)
    assert len(arcs) == len(flights)
    for (t_throw, t_catch), arc in zip(flights[:-1], arcs):
        assert arc.t_start == pytest.approx(t_throw, abs=0.05)
        assert arc.t_end == pytest.approx(t_catch, abs=0.05)
    assert arcs[-1].t_start < throw + 0.1
    assert arcs[-1].t_end == pytest.approx(end)


@pytest.mark.parametrize("x_off", [0.0, 0.03])
def test_a_point_the_linker_gives_to_another_ball_stays_with_its_own_flight(x_off):
    """Ball B lands and leaves the view. Ball A is thrown 0.1 s later near
    where B's track was heading, so the linker hands A's first detection to
    B's fragment, where it follows B's last flight like the ball in a hand.
    A is missed once more, and the rest of its track is a fragment of its
    own. That first detection lies on A's flight and must stay on A's arc
    (measured on plan2-validation/af2 at 22.997 s, where losing it shortened
    the arc until dedup_parallel_arcs took it for a duplicate). It stays
    when the box sits off A's x line by more than resid_tol but within
    EM's 2 * resid_tol: on af2 it sat 0.026 off."""
    ball_b, _ = _carried_ball(n_flights=3)
    ball_b = [d for d in ball_b if d.t <= 2.4 + 1e-9]
    ball_a, flights_a = _carried_ball(n_flights=3, hand_y=0.76, sides=(0.68, 0.38), t0=2.5)
    ball_a = [d for d in ball_a if abs(d.t - (2.5 + 1 / 30)) > 1e-9]
    ball_a = [d.model_copy(update={"x": d.x + x_off}) if abs(d.t - 2.5) < 1e-9 else d for d in ball_a]
    pts = _sorted_points(ball_a + ball_b)
    owner = {i: k for k, frag in enumerate(_link_fragments(pts, 0.18, 0.08)) for i in frag}
    at = {round(float(t), 4): i for i, t in enumerate(pts[:, 0])}
    assert owner[at[2.5]] == owner[at[2.4]] != owner[at[2.5667]]
    arcs = extract_arcs(ball_a + ball_b)
    first_a = min((a for a in arcs if a.t_start > 2.45), key=lambda a: a.t_start)
    assert first_a.t_start == pytest.approx(flights_a[0][0], abs=1e-6)


def test_false_positives_do_not_create_arcs():
    r = simulate_cascade(n_throws=12, fps=30.0, false_positives_per_frame=0.5, seed=3)
    arcs = extract_arcs(r.detections)
    assert len(arcs) == 12


def test_shuffle_invariance():
    """Property from the spec: results independent of detection ordering/identity."""
    r = simulate_cascade(n_throws=10, fps=30.0, noise=0.002, seed=4)
    arcs_a = extract_arcs(r.detections)
    rng = np.random.default_rng(0)
    shuffled = list(r.detections)
    rng.shuffle(shuffled)
    arcs_b = extract_arcs(shuffled)
    assert arcs_a == arcs_b


def test_drop_scenario_arc_reaches_floor():
    r = simulate_cascade(n_throws=20, fps=30.0, drop_at_throw=8, seed=1)
    arcs = extract_arcs(r.detections)
    p = r.params
    floor_arcs = [a for a in arcs if a.y_at(a.t_end) > p.hand_y + 0.15]
    # the dropped flight continues to the floor; the bounce may add one more
    assert 1 <= len(floor_arcs) <= 2
    main = min(floor_arcs, key=lambda a: a.t_start)
    assert main.t_end == pytest.approx(r.drop_t, abs=0.08)


@pytest.mark.parametrize("slowed, held, noise, dropout, seed", [
    (1, True, 0.004, 0.05, 94),
    (1, False, 0.006, 0.1, 11),
    (2, False, 0.003, 0.02, 7),
])
def test_a_missed_ball_is_a_drop_and_not_a_catch(slowed, held, noise, dropout, seed):
    """At normal speed the linker swaps this ball for another just before the
    hands, and the rest of its fall is set aside as a ball in a hand. At half
    speed the flight is still growing when the fitting passes end. Either way
    its arc stops near the hands unless the fall is followed."""
    p = CascadeParams(period_s=0.45 * slowed, dwell_s=0.25 * slowed, g=2 / slowed**2)
    r = simulate_cascade(n_throws=14, params=p, noise=noise, dropout=dropout, include_held=held,
                         seed=seed, drop_at_throw=5 + seed % 6)
    result = analyze_detections(r.detections)
    tol = 0.15 * p.flight_s
    assert not [c.t for c in landing_catches(result) if abs(c.t - r.missed_catch_t) <= tol]
    assert [d.t for d in result.drops] == [pytest.approx(r.missed_catch_t, abs=tol)]


def test_five_balls_that_meet_near_their_tops_keep_every_flight():
    """Neighbouring balls of this cascade pass through one point near their
    tops, where the linker can leave one ball for the other."""
    params = CascadeParams(n_balls=5, period_s=0.35, dwell_s=0.25, g=1.2)
    for seed in range(5):
        sim = simulate_cascade(n_throws=20, noise=0.002, dropout=0.05, seed=seed, params=params)
        assert sum(run.catches for run in analyze_detections(sim.detections).runs) == 20


@pytest.mark.parametrize("depth, followed", [(0.17, False), (0.25, True)])
def test_a_deep_catch_is_not_followed_as_a_fall(depth, followed):
    """A ball sinking with a deep hand stays on its parabola for a while."""
    line, ay, rise = 0.6, 1.0, 1.0
    fall = rise / 2 + ((rise / 2) ** 2 + depth / ay) ** 0.5
    t = np.append(np.arange(0.0, fall, 1 / 30), fall)
    path = np.column_stack([t, 0.4 + 0.1 * t, line - rise * t + ay * t**2, np.ones_like(t)])
    arc = fit_arc(path[t <= rise])
    peers = [arc.model_copy(update={"t_start": 10.0 * i, "t_end": 10.0 * i + rise}) for i in (1, 2, 3)]
    out = _follow_falls(path, [arc, *peers], 0.02)
    assert out[0].t_end == pytest.approx(fall if followed else arc.t_end)
    assert out[1:] == peers


def test_held_balls_produce_no_arcs():
    r = simulate_cascade(n_throws=8, fps=30.0, include_held=True, seed=5)
    arcs = extract_arcs(r.detections)
    assert len(arcs) == 8  # held-ball (stationary) detections must not become arcs


def test_merge_does_not_fuse_crossing_balls():
    """Regression for the merge gate fusing opposite-direction balls.

    Two fragments from *different* balls can sit on the same y-corridor
    (both pass through similar heights around the same time) while moving
    in opposite x-directions -- the signature of two balls crossing paths
    mid-air, not one continuous flight. Before the x-gate, `_merge_pass`
    accepted a union based on y-rmse alone, which fuses such fragments into
    a single (wrong) arc whenever the shared parabola fits well in y.

    Construct fragment A (t in [0.0, 0.4], x rising at +0.15/s) and
    fragment B (t in [0.53, 0.93], x falling at -0.15/s), a ~0.13s gap
    apart, both sampling y from one shared parabola with its apex
    (y=0.35) at t=0.465 (mid-gap) and both fragments' outer endpoints at
    y=0.65. In y alone this looks exactly like one ball thrown, crossing
    another mid-flight, and landing -- but the opposite x-velocities mean
    it is really two different balls. The result must not contain a
    single arc spanning both fragments' time ranges.
    """
    fps = 30.0
    dt = 1.0 / fps
    apex_t, apex_y = 0.465, 0.35
    ay = 0.30 / apex_t**2  # so y(0) == y(2*apex_t) == 0.65

    def y_at(tt: float) -> float:
        return ay * (tt - apex_t) ** 2 + apex_y

    frame_a = [i * dt for i in range(13)]  # 0.0 .. 0.4, rising x
    frame_b = [0.53 + i * dt for i in range(13)]  # 0.53 .. 0.93, falling x

    dets = []
    idx = 0
    for tt in frame_a:
        dets.append(Detection(frame_idx=idx, t=tt, x=0.3 + 0.15 * tt, y=y_at(tt)))
        idx += 1
    for tt in frame_b:
        dets.append(Detection(frame_idx=idx, t=tt, x=0.42 - 0.15 * (tt - 0.53), y=y_at(tt)))
        idx += 1

    arcs = extract_arcs(dets)

    assert not any(a.t_start < 0.4 and a.t_end > 0.53 for a in arcs), (
        "a single arc spans both fragments -- opposite-direction balls were fused"
    )


def test_merge_preserves_flight_next_to_stationary_fragment():
    """A dense near-stationary fragment must not flatten a measured flight.

    Simplified geometry from the outdoor 640 failure: the aggregate union
    meets both residual gates but shifts the flight's endpoints by >.02 and
    lowers curvature enough to be removed by cohort gravity pruning.
    """
    ta = np.linspace(0, 0.375, 10)
    tb = np.linspace(0.458, 0.666, 13)
    flight = np.column_stack((
        ta, 0.44 + 0.079 * ta, 1.5 * ta**2 - 0.66 * ta + 0.55, np.ones(len(ta)),
    ))
    stationary = np.column_stack((
        tb, np.full(len(tb), 0.381), np.full(len(tb), 0.504), np.ones(len(tb)),
    ))
    arr = np.concatenate((flight, stationary))
    arcs = [fit_arc(flight), fit_arc(stationary)]
    union = fit_arc(arr)
    assert union.rmse < 0.02
    assert np.sqrt(np.mean(x_residuals(union, arr)**2)) < 0.04
    assert union.ay < 0.3 * arcs[0].ay
    recoveries = []
    merged = _merge_pass(arr, arcs, 0.02, merged_flights=recoveries)
    assert merged == _ref_merge_pass(arr, arcs, 0.02)
    assert len(merged) == 1
    assert recoveries == [(union, arcs[0])]
    cohort = [arcs[0].model_copy(update={"t_start": 2 + i}) for i in range(4)]
    assert _gravity_prune(merged + cohort) == cohort
    assert _gravity_prune(merged + cohort, merged_flights=recoveries) == cohort + [arcs[0]]


def test_gravity_recovery_requires_rejected_union_and_admissible_parent():
    parent = Arc(id=-1, t_start=0, t_end=1, ay=1.5, by=-1, cy=0.6,
                 bx=0.1, cx=0.3, n_points=10, rmse=0)
    union = parent.model_copy(update={"ay": 0.3})
    cohort = [parent.model_copy(update={"t_start": 2 + i}) for i in range(4)]
    recovery = [(union, parent)]
    assert _gravity_prune([union], merged_flights=recovery) == [union]  # no quorum
    assert _gravity_prune(cohort, merged_flights=recovery) == cohort  # no union
    inadmissible = parent.model_copy(update={"ay": 3})
    assert _gravity_prune([union] + cohort,
                          merged_flights=[(union, inadmissible)]) == cohort
    accepted = parent.model_copy(update={"ay": 1.4})
    assert _gravity_prune([accepted] + cohort,
                          merged_flights=[(accepted, parent)]) == [accepted] + cohort


def test_small_cohort_prior_band_only_replaces_linked_damaged_union():
    flight = Arc(id=-1, t_start=0, t_end=1, ay=1.5, by=-1, cy=.6,
                 bx=.1, cx=.3, n_points=10, rmse=0)
    union = flight.model_copy(update={'ay': .3})
    unrelated = flight.model_copy(update={'ay': 3., 't_start': 2.})
    restored = []
    observed = []
    assert _gravity_prune([union, unrelated], prior_band=(1., 2.),
                          linked_flights=[(union, flight)], restored_flights=restored,
                          observed_band=observed) == [unrelated, flight]
    assert restored == [flight]
    assert observed == []
    # A current union survives without an admissible linked replacement,
    # even when its curvature is outside the older cohort's band.
    assert _gravity_prune([union, unrelated], prior_band=(1., 2.),
                          linked_flights=[(union, unrelated)]) == [union, unrelated]
    assert _gravity_prune([union], prior_band=(1., 2.),
                          merged_flights=[(union, flight)]) == [union]
    assert _gravity_prune([unrelated], prior_band=(1., 2.),
                          linked_flights=[(union, flight)]) == [unrelated]


def test_current_gravity_quorum_overrides_older_band():
    flight = Arc(id=-1, t_start=0, t_end=1, ay=1.5, by=-1, cy=.6,
                 bx=.1, cx=.3, n_points=10, rmse=0)
    union = flight.model_copy(update={'ay': .3})
    cohort = [flight.model_copy(update={'ay': 3., 't_start': 2. + i}) for i in range(4)]
    observed = []
    assert _gravity_prune([union] + cohort, merged_flights=[(union, flight)],
                          prior_band=(1., 2.), linked_flights=[(union, flight)],
                          observed_band=observed) == cohort
    assert len(observed) == 1
    assert observed[0] == pytest.approx((2.1, 3.9))


@pytest.mark.parametrize('mode,stationary_restored,expected_ay', [
    ('streaming', True, 1.5), ('streaming', False, .3),
    ('whole-recording', True, .3), ('off', True, .3),
])
def test_extraction_prior_band_requires_stationary_restore_and_resets_each_window(
    monkeypatch, mode, stationary_restored, expected_ay,
):
    flight = Arc(id=-1, t_start=0, t_end=1, ay=1.5, by=-1, cy=.6,
                 bx=.1, cx=.3, n_points=10, rmse=0)
    union = flight.model_copy(update={'ay': .3})
    cohort = [flight.model_copy(update={'t_start': 2. + i}) for i in range(4)]
    merge_calls = []
    gravity_inputs = []
    gravity = extract._gravity_prune

    def merge(arr, arcs, resid_tol, **kwargs):
        first_iteration = len(merge_calls) % 2 == 0
        merge_calls.append(first_iteration)
        if first_iteration:
            if stationary_restored and kwargs['merged_flights'] is not None:
                kwargs['merged_flights'].append((union, flight))
                if kwargs['stationary_candidates'] is not None:
                    kwargs['stationary_candidates'].append(flight)
            return [union] + cohort
        if kwargs['lineage'] and kwargs['merged_flights'] is not None:
            kwargs['merged_flights'].append((union, flight))
        return [union]

    def observe(arcs, **kwargs):
        gravity_inputs.append(kwargs['prior_band'])
        return gravity(arcs, **kwargs)

    monkeypatch.setattr(extract, '_em_assign_refit', lambda arr, arcs, tol, **kw: arcs)
    monkeypatch.setattr(extract, '_merge_pass', merge)
    monkeypatch.setattr(extract, '_prune', lambda arcs, *args: arcs)
    monkeypatch.setattr(extract, '_stitch_splits', lambda dets, arcs, tol: arcs)
    monkeypatch.setattr(extract, '_gravity_prune', observe)
    for _ in range(2):
        arcs = extract_arcs(simulate_cascade(n_throws=4).detections,
                            recovery_mode=mode, em_iters=2)
        assert [a.ay for a in arcs] == [expected_ay]
    assert gravity_inputs[0] is gravity_inputs[2] is None
    if mode == 'streaming' and stationary_restored:
        assert gravity_inputs[1] == gravity_inputs[3] == pytest.approx((1.05, 1.95))
    else:
        assert gravity_inputs == [None] * 4


def test_merge_still_joins_compatible_noisy_flight_fragments():
    ta = np.linspace(0, 0.3, 10)
    tb = np.linspace(0.4, 0.7, 10)

    def points(t, noise):
        return np.column_stack((
            t, 0.3 + 0.1 * t + noise, 1.5 * (t - 0.35)**2 + 0.4 + noise,
            np.ones(len(t)),
        ))

    first = points(ta, 0.001 * np.sin(np.arange(len(ta))))
    second = points(tb, 0.001 * np.cos(np.arange(len(tb))))
    arr = np.concatenate((first, second))
    arcs = [fit_arc(first), fit_arc(second)]
    merged = _merge_pass(arr, arcs, 0.02)
    assert len(merged) == 1
    assert merged[0] == fit_arc(arr)


@pytest.mark.parametrize("change", [
    {"n_points": 5},
    {"rmse": 0.021},
    {"by": -3.0},  # apex outside the observed support
    {"ay": 0.1, "by": -0.1},  # insufficient measured vertical travel
])
def test_stationary_guard_does_not_protect_unwitnessed_or_noisy_fit(change):
    flight = Arc(id=-1, t_start=0, t_end=1, ay=1, by=-1, cy=0.6,
                 bx=0.1, cx=0.3, n_points=10, rmse=0)
    parked = flight.model_copy(update={"ay": 0, "by": 0, "bx": 0, "cy": 0.4})
    shifted = flight.model_copy(update={"cy": 0.65})
    assert _flight_distorted_by_stationary_merge(shifted, flight, parked, 0.02)
    assert not _flight_distorted_by_stationary_merge(
        shifted, flight.model_copy(update=change), parked, 0.02,
    )


@pytest.mark.parametrize("change", [{"bx": 0.1}, {"by": 0.1}])
def test_stationary_guard_does_not_constrain_travelling_fragment(change):
    flight = Arc(id=-1, t_start=0, t_end=1, ay=1, by=-1, cy=0.6,
                 bx=0.1, cx=0.3, n_points=10, rmse=0)
    parked = flight.model_copy(update={"ay": 0, "by": 0, "bx": 0, "cy": 0.4})
    shifted = flight.model_copy(update={"cy": 0.65})
    assert not _flight_distorted_by_stationary_merge(
        shifted, flight, parked.model_copy(update=change), 0.02,
    )


def test_two_disjoint_witnessed_apexes_are_distinct_flights():
    ta = np.linspace(0, 0.4, 10)
    tb = np.linspace(0.4, 0.8, 10)

    def points(t, apex):
        return np.column_stack((t, 0.4 + 0.01*t, (t-apex)**2 + 0.5, np.ones(len(t))))

    first, second = points(ta, 0.2), points(tb, 0.6)
    a, b = fit_arc(first), fit_arc(second)
    union = fit_arc(np.concatenate((first, second)))
    assert union.rmse < 0.02
    assert _flights_distorted_by_two_apex_merge(union, a, b, 0.02) == [a, b]
    assert _flights_distorted_by_two_apex_merge(
        union, a, b.model_copy(update={"t_start": 0.3}), 0.02,
    ) == []
    assert _flights_distorted_by_two_apex_merge(
        union, a, b.model_copy(update={"by": 0.1}), 0.02,
    ) == []


def test_two_apex_recovery_on_outdoor_second_iteration_fits():
    """The recovered A must not be erased by a later, distinct B apex.

    Actual fitted inputs and accepted union from the 640 outdoor recording.
    Both fragments have resolved vertical motion: the stationary guard alone
    deliberately cannot reject their identity-confused union.
    """
    a = Arc(id=-1, t_start=2.038177777777778, t_end=2.454077777777778,
            ay=1.5115847291900468, by=-0.6636407440856319, cy=0.5499081889496196,
            bx=0.07850273649314055, cx=0.4396837867320802,
            n_points=11, rmse=0.0005379524455767367)
    b = Arc(id=-1, t_start=2.454077777777778, t_end=2.7452,
            ay=1.6541056107498495, by=-0.4970308164466787, cy=0.4942023098506874,
            bx=0.11867549538961275, cx=0.370483240974908,
            n_points=19, rmse=0.009568994768641545)
    union = Arc(id=-1, t_start=a.t_start, t_end=b.t_end,
                ay=0.06892391698551406, by=-0.1310843323744981, cy=0.5173745294997874,
                bx=-0.14095056224592914, cx=0.4762441825797314,
                n_points=34, rmse=0.015537489826810018)
    assert _flight_distorted_by_stationary_merge(union, a, b, 0.02) is None
    assert _flights_distorted_by_two_apex_merge(union, a, b, 0.02) == [a, b]
    assert _flights_distorted_by_two_apex_merge(union, b, a, 0.02) == [a, b]
    cohort = [b.model_copy(update={"t_start": 3 + i}) for i in range(4)]
    assert _gravity_prune(
        [union] + cohort, merged_flights=[(union, a), (union, b)],
    ) == cohort + [a, b]


def test_two_apex_rescue_requires_prior_stationary_recovery_ancestry():
    ta, tb = np.linspace(0, 0.4, 10), np.linspace(0.4, 0.8, 10)

    def points(t, apex):
        return np.column_stack((t, 0.4 + 0.01*t, (t-apex)**2 + 0.5, np.ones(len(t))))

    first, second = points(ta, 0.2), points(tb, 0.6)
    a, b = fit_arc(first), fit_arc(second)
    arr = np.concatenate((first, second))
    candidates = []
    union = _merge_pass(arr, [a, b], 0.02, merged_flights=candidates, recovery_mode="streaming")
    assert len(union) == 1
    assert candidates == []  # an unrelated two-apex pair changes nothing
    lineage = [a]
    assert _merge_pass(arr, [a, b], 0.02, merged_flights=candidates,
                       lineage=lineage, recovery_mode="streaming") == union
    assert candidates == [(union[0], a), (union[0], b)]
    assert any(arc is a for arc in lineage)
    assert not any(arc is b for arc in lineage)


@pytest.mark.parametrize('mode', ['whole-recording', 'streaming'])
def test_stationary_then_two_apex_merge_keeps_original_flight_through_extraction(monkeypatch, mode):
    """Preserve flight ownership across both outdoor merge failures.

    Fix only the initial seed linking. Assignment, refitting, merging,
    plausibility, gravity recovery and final stitching all run normally.
    Streaming must also retain the later, independently witnessed flight.
    """
    flight_times = np.linspace(0, .375, 10)
    parked_times = np.linspace(.458, .666, 13)
    later_times = np.linspace(.416, .707, 8)
    later_elapsed = later_times - later_times[0]
    first = np.column_stack((
        flight_times,
        .44 + .079 * flight_times,
        1.5 * flight_times**2 - .66 * flight_times + .55,
        np.ones(len(flight_times)),
    ))
    parked = np.column_stack((
        parked_times, np.full(len(parked_times), .381),
        np.full(len(parked_times), .504), np.ones(len(parked_times)),
    ))
    second = np.column_stack((
        later_times,
        .37 + .119 * later_elapsed,
        1.5 * later_elapsed**2 - .55 * later_elapsed + .48,
        np.ones(len(later_times)),
    ))
    cohorts = [first + np.array([2 + i, 0, 0, 0]) for i in range(4)]
    sources = [first, parked, second, *cohorts]
    rows = np.concatenate(sources)
    dets = [Detection(frame_idx=i, t=t, x=x, y=y, confidence=w)
            for i, (t, x, y, w) in enumerate(rows)]

    def seeds(arr, *args, smooth_velocity=False, frame_assignment=False):
        assert not smooth_velocity and not frame_assignment
        row_indices = {tuple(row): i for i, row in enumerate(arr)}
        return [[row_indices[tuple(row)] for row in source] for source in sources]

    monkeypatch.setattr(extract, '_link_fragments', seeds)
    result = extract_arcs(dets, em_iters=2, recovery_mode=mode)
    # Compare the full owner fit, including actual observed endpoints: a
    # correct count with another flight's coefficients is still a failure.
    assert result[0] == fit_arc(first).model_copy(update={'id': 0})
    cohort_start = 1
    if mode == 'streaming':
        later = result[1]
        assert (later.t_start, later.t_end) == (later_times[0], later_times[-1])
        assert max(abs(later.x_at(t) - x) for t, x, _, _ in second) < .02
        assert max(abs(later.y_at(t) - y) for t, _, y, _ in second) < .02
        cohort_start = 2
    assert result[cohort_start:] == [
        fit_arc(points).model_copy(update={'id': i + cohort_start})
        for i, points in enumerate(cohorts)
    ]


def test_stationary_recovery_ancestry_follows_em_refit():
    t = np.linspace(0, 0.4, 10)
    arr = np.column_stack((t, 0.4 + 0.01*t, (t-0.2)**2 + 0.5, np.ones(len(t))))
    arc = fit_arc(arr)
    lineage = [arc]
    fitted = _em_assign_refit(arr, [arc], 0.02, lineage=lineage)
    assert len(fitted) == len(lineage) == 1
    assert lineage[0] is fitted[0]
    assert lineage[0] is not arc
    empty = arr.copy()
    empty[:, 2] += 0.5
    assert _em_assign_refit(empty, fitted, 0.02, lineage=lineage) == []
    assert lineage == []


@pytest.mark.parametrize("mode", ["whole-recording", "streaming", "off"])
def test_recovery_mode_uses_one_gravity_pass_per_iteration(monkeypatch, mode):
    original = extract._gravity_prune
    passes = []

    def gravity(arcs, **kwargs):
        passes.append(len(arcs))
        return original(arcs, **kwargs)

    monkeypatch.setattr(extract, "_gravity_prune", gravity)
    dets = simulate_cascade(n_throws=4).detections
    extract_arcs(dets, recovery_mode=mode, em_iters=3)
    assert len(passes) == 3


def test_streaming_recovery_ancestry_is_local_to_one_window(monkeypatch):
    original = extract._em_assign_refit
    seen = []

    def refit(arr, arcs, resid_tol, *, lineage):
        seen.append(lineage)
        return original(arr, arcs, resid_tol, lineage=lineage)

    monkeypatch.setattr(extract, "_em_assign_refit", refit)
    dets = simulate_cascade(n_throws=4).detections
    for _ in range(2):
        extract_arcs(dets, recovery_mode="streaming", em_iters=3)
    assert all(x is seen[0] for x in seen[:3])
    assert all(x is seen[3] for x in seen[3:])
    assert seen[0] is not seen[3]


def test_stationary_support_uses_own_noise_not_global_merge_tolerance():
    small_flight = Arc(id=-1, t_start=0, t_end=0.2, ay=1.3, by=-0.2, cy=0.5,
                       bx=0, cx=0.4, n_points=13, rmse=0.00001)
    assert not _vertical_motion_unresolved(small_flight)
    assert _vertical_motion_unresolved(small_flight.model_copy(update={"rmse": 0.01}))
    constant = small_flight.model_copy(update={"ay": 0, "by": 0, "rmse": 0})
    assert _vertical_motion_unresolved(constant)


def test_merge_trajectory_guard_checks_interior_extremum():
    arc = Arc(id=-1, t_start=5, t_end=6, ay=1, by=-1, cy=0.6,
              bx=0.1, cx=0.3, n_points=10, rmse=0)
    union = arc.model_copy(update={"ay": 0.9, "by": -0.9})
    assert union.y_at(5) == pytest.approx(arc.y_at(5))
    assert union.y_at(6) == pytest.approx(arc.y_at(6))
    assert not _merge_preserves_arc(union, arc, 0.02)
    assert _merge_preserves_arc(union, arc, 0.026)


def test_dense_same_timestamp_clusters_do_not_crash():
    """Regression: extract_arcs used to crash end-to-end with
    numpy.linalg.LinAlgError on real dense footage.

    Detections below are a delta-debug-minimized (69 -> 18 points) slice of
    real detections captured off af2.mp4 at imgsz=960 (frames 860-870,
    t~28.62-28.95s): several frames there each carry >=2-3 overlapping
    candidate ball boxes (a real, dense-detection pattern, not synthetic
    noise). Pre-fix, some EM-refit/merge iteration inside extract_arcs
    isolated a same-timestamp cluster as a fit candidate, and fit_arc's
    weighted np.polyfit crashed with LinAlgError instead of raising the
    documented ValueError for unfittable input -- see tests/test_fit.py's
    test_fit_rejects_all_same_timestamp for the minimal unit-level case.
    The exact output (arcs may legitimately be empty; this slice is too
    short/sparse to pass the usual min_points/min_duration gates) doesn't
    matter here -- only that the call completes without raising.
    """
    dets = [
        Detection(frame_idx=860, t=28.620932, x=0.758729, y=0.596699, confidence=0.255003),
        Detection(frame_idx=860, t=28.620932, x=0.759045, y=0.599219, confidence=0.105573),
        Detection(frame_idx=861, t=28.654212, x=0.743005, y=0.599745, confidence=0.488518),
        Detection(frame_idx=861, t=28.654212, x=0.749257, y=0.600747, confidence=0.072931),
        Detection(frame_idx=862, t=28.687492, x=0.729324, y=0.590641, confidence=0.112499),
        Detection(frame_idx=862, t=28.687492, x=0.736447, y=0.593838, confidence=0.052603),
        Detection(frame_idx=863, t=28.720773, x=0.723885, y=0.570815, confidence=0.105532),
        Detection(frame_idx=865, t=28.787333, x=0.632862, y=0.567148, confidence=0.185014),
        Detection(frame_idx=865, t=28.787333, x=0.632417, y=0.563010, confidence=0.087624),
        Detection(frame_idx=866, t=28.820613, x=0.632732, y=0.581252, confidence=0.320277),
        Detection(frame_idx=866, t=28.820613, x=0.629926, y=0.580358, confidence=0.089623),
        Detection(frame_idx=866, t=28.820613, x=0.634149, y=0.581015, confidence=0.084602),
        Detection(frame_idx=867, t=28.853893, x=0.638207, y=0.596839, confidence=0.301228),
        Detection(frame_idx=867, t=28.853893, x=0.632152, y=0.596847, confidence=0.289990),
        Detection(frame_idx=867, t=28.853893, x=0.632994, y=0.597118, confidence=0.063283),
        Detection(frame_idx=869, t=28.920453, x=0.640977, y=0.607052, confidence=0.190243),
        Detection(frame_idx=870, t=28.953734, x=0.651686, y=0.602629, confidence=0.434234),
        Detection(frame_idx=870, t=28.953734, x=0.649421, y=0.604342, confidence=0.133543),
    ]

    arcs = extract_arcs(dets)  # must not raise
    assert isinstance(arcs, list)


def test_x_residuals_flag_cross_ball_points():
    r = simulate_cascade(n_throws=1, fps=60.0, seed=0)
    arr = points_array(r.detections)
    arc = fit_arc(arr)
    # a point on the arc's y-parabola but at a wrong x (another ball's position)
    t_mid = (arc.t_start + arc.t_end) / 2
    impostor = np.array([[t_mid, arc.x_at(t_mid) + 0.2, arc.y_at(t_mid), 1.0]])
    res = x_residuals(arc, impostor)
    assert res[0] == pytest.approx(0.2, abs=1e-6)
    assert x_residuals(arc, arr).max() < 0.01  # true points fit x tightly


def test_gravity_prune_kills_chimera_curvature():
    from juggletrack.arcs.extract import _gravity_prune
    from juggletrack.types import Arc

    def arc_with_ay(i, ay):
        return Arc(id=i, t_start=float(i), t_end=float(i) + 1.0, ay=ay, by=-1.1,
                   cy=0.65, bx=0.1, cx=0.4, n_points=20, rmse=0.005)

    arcs = [arc_with_ay(i, 1.0 + 0.03 * i) for i in range(5)] + [arc_with_ay(9, 2.2)]
    kept = _gravity_prune(arcs)
    assert {a.id for a in kept} == {0, 1, 2, 3, 4}
    # fewer than 4 arcs: untouched even with an outlier
    few = [arc_with_ay(0, 1.0), arc_with_ay(1, 2.2)]
    assert _gravity_prune(few) == few


@pytest.mark.parametrize("gravities, kept", [
    # Issue #52: three throws, then hand lifts that agree on nothing.
    ([0.060, 0.064, 0.068, 0.156, 0.420, 0.690], [0, 1, 2]),
    # False fits outnumber the throws and pull the median down to 1.0.
    ([1.70, 1.74, 1.78, 1.82, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2], [0, 1, 2, 3]),
    # The camera distance changed halfway, so the median is in neither group.
    ([1.0, 1.02, 1.04, 3.0, 3.1, 3.2], [0, 1, 2]),
    # Five of nine fits agree with the median, so the six around 1.25 don't replace it.
    ([0.2, 0.75, 0.8, 1.0, 1.0, 1.25, 1.35, 1.4, 1.5], [1, 2, 3, 4, 5]),
    # As many slow fits agree with each other as throws, which is no reason to leave the median.
    ([0.060, 0.065, 0.070, 1.0, 1.02, 1.04, 3.0], [3, 4, 5]),
    # Five fits share a band, but only three lie near the middle of those five, and four near the median.
    ([0.187, 0.191, 0.201, 0.263, 0.271, 0.362, 0.426, 0.669, 3.563], [1, 2, 3, 4]),
    # In a recording with long breaks the throws can be few of all fits, here three of ten.
    ([0.05, 0.11, 0.24, 0.5, 1.0, 1.1, 2.3, 5.0, 5.2, 5.4], [7, 8, 9]),
])
def test_gravity_prune_leaves_a_minority_median_for_a_larger_group(gravities, kept):
    arcs = [Arc(id=i, t_start=float(i), t_end=i + 1.0, ay=ay, by=-1.1, cy=0.65,
                bx=0.1, cx=0.4, n_points=20, rmse=0.005) for i, ay in enumerate(gravities)]
    assert [a.id for a in _gravity_prune(arcs)] == kept


@pytest.mark.parametrize("mode", ["streaming", "off"])
def test_a_live_window_always_trusts_the_median(monkeypatch, mode):
    monkeypatch.setattr(extract, "_shared_gravity", lambda *_: pytest.fail("not the median"))
    assert extract_arcs(simulate_cascade(n_throws=8).detections, recovery_mode=mode)


@pytest.mark.parametrize("seed", range(3))
def test_false_tracks_that_outnumber_the_throws_do_not_erase_them(seed):
    """A detector set to a low confidence also follows faces, shadows and lamps.
    Over a whole recording their fits can outnumber the throws. On saved phone
    clips they spread over the whole range of gravity that extraction allows,
    most of them below the throws."""
    params = CascadeParams(period_s=0.4, dwell_s=0.5, g=3.5, hand_y=0.7)
    sim = simulate_cascade(n_throws=30, fps=30.0, params=params, noise=0.002, seed=seed)
    rng = np.random.default_rng(seed)
    n_frames = max(d.frame_idx for d in sim.detections) + 1
    false = []
    for _ in range(130):
        start, length = int(rng.integers(0, n_frames - 20)), int(rng.integers(10, 20))
        gravity = np.exp(rng.uniform(np.log(0.2), np.log(8)))
        x, y = rng.uniform(0.05, 0.95), rng.uniform(0.1, 0.9)
        for k in range(length):
            dt = (k - length / 2) / 30
            false.append(Detection(frame_idx=start + k, t=(start + k) / 30,
                                   x=x + 0.05 * dt, y=y + gravity / 2 * dt**2))
    session = analyze_detections(sorted([*sim.detections, *false], key=lambda d: d.frame_idx))
    landings = np.array([c.t for c in landing_catches(session)])
    assert sum(np.abs(landings - t).min() < 0.05 for t in sim.catch_times) >= 25


def test_catch_accuracy_seed_sweep():
    """Spec §1 target: catch count within ±1 on >=90% of runs.

    Measured history: pre-hardening baseline 19/20 (Plan 2's merge/witnessed-catch
    fixes had already closed the older 16/20 gap); post-hardening 18/20 with a
    strictly safer failure mode (fused arcs now rejected rather than silently
    netting out); seeds 4/8 are the known residual crossing-fusion gap.

    Plan 5 task 2 (per-frame duplicate-box clustering, default-on in
    AnalyzeConfig, cluster_merge_dist=0.03): briefly regressed this to
    17/20 (seed 2, catches 12->9) because the initial confidence-descending
    sort let a genuine sub-0.03 real-ball crossing merge whenever it landed
    on a tied-confidence pair. Fixed by strict-lower-confidence absorption
    (detect/cluster.py): an anchor at or below a detection's own confidence
    is never an eligible merge target, so two real balls tied at
    confidence=1.0 (every raw sim detection) never merge, period. Verified
    directly: clustering is now a no-op on every seed in this sweep (and
    all 20 in the drift-cohort sweep below) -- 18/20 restored exactly.
    """
    from juggletrack.analyze import analyze_detections

    ok = 0
    failures = []
    for seed in range(20):
        r = simulate_cascade(n_throws=12, fps=30.0, noise=0.004, dropout=0.15, seed=seed)
        sr = analyze_detections(r.detections)
        total = sum(run.catches for run in sr.runs)
        if abs(total - 12) <= 1:
            ok += 1
        else:
            failures.append((seed, total, len(sr.runs)))
    assert ok >= 18, f"catch accuracy {ok}/20 below 90% target; failures: {failures}"


def _inject_static_cluster(fps, n_frames, cx, cy, jitter, density, seed, confidence=0.9):
    """Fake a persistent background false positive: ``density`` detections per
    frame near (cx, cy), jittered by +/-``jitter``, for ``n_frames`` frames.

    (cx, cy) = (0.91, 0.71) is used by the tests below rather than the literal
    (0.9, 0.7) from the field diagnosis: 0.9 sits (to floating-point) exactly
    on a cell=0.03 grid line, so a tight +/-0.005 jitter around it straddles
    two bins -- confirmed empirically to sometimes leave a short-lived,
    under-threshold remainder in one of the split bins on a short sim. Nudging
    off the grid line keeps the injected cluster inside one bin, matching the
    "one static cluster" scenario the field failure actually describes.
    """
    rng = np.random.default_rng(seed)
    dets = []
    for i in range(n_frames):
        t = i / fps
        for _ in range(density):
            x = cx + float(rng.uniform(-jitter, jitter))
            y = cy + float(rng.uniform(-jitter, jitter))
            dets.append(Detection(frame_idx=i, t=t, x=x, y=y, confidence=confidence))
    return dets


def test_static_filter_removes_persistent_cluster():
    """A background false positive parked at one spot for the whole video is
    dropped; real (sweeping) detections survive untouched.

    n_throws=1: with more throws, the ball's own flight retraces the same
    handful of spatial bins on every throw (juggling is periodic -- every
    same-hand throw starts/ends at the exact same hand position), so a real
    bin's own time envelope can legitimately span nearly the whole video too.
    Confirmed empirically (n_throws>=2 already loses >2% of real detections
    to this, and by n_throws=6 loses 100%) -- this is why a single-flight sim
    is used here rather than a longer cascade.
    """
    r = simulate_cascade(n_throws=1, fps=30.0, seed=1)
    real = list(r.detections)
    fps = 30.0
    t_max = max(d.t for d in real)
    n_frames = int(t_max * fps) + 1
    cx, cy = 0.91, 0.71
    static = _inject_static_cluster(fps, n_frames, cx, cy, jitter=0.005, density=1, seed=42)
    contaminated = real + static

    filtered = filter_static_detections(contaminated)

    survivors_near_cluster = [
        d for d in filtered if abs(d.x - cx) < 0.05 and abs(d.y - cy) < 0.05
    ]
    assert survivors_near_cluster == [], "static cluster should be fully removed"

    kept_real = sum(1 for d in filtered if d in real)
    assert kept_real >= 0.99 * len(real)
    # Pinned: this sim is dwell-free enough that the filter costs nothing.
    assert kept_real == len(real)


def test_static_cluster_no_longer_poisons_extraction():
    """Regression for the diagnosed field failure: a persistent static
    high-confidence cluster made the greedy linker in ``_link_fragments``
    absorb real ball detections into junk fragments, corrupting the
    extracted arc count. With ``filter_static_detections`` running first,
    contaminated detections yield the same arc count as clean ones.

    Density here (100 detections/frame, jitter +/-0.04) is far denser/looser
    than the 1-per-frame, +/-0.005 filter test above -- deliberately, to
    reproduce actual poisoning (mirroring the field case's 711 detections
    over 22s at one spot): a lower-density, tight-jitter cluster like the one
    above turns out to be spatially isolated enough from this sim's ball
    path that the greedy linker never competes for it regardless of density,
    so it never poisons extraction even pre-fix. This denser/looser
    construction does: verified pre-fix (filter_static_detections not called
    in extract_arcs) this gives 3 arcs, not 1.
    """
    r = simulate_cascade(n_throws=1, fps=30.0, seed=1)
    real = list(r.detections)
    clean_arcs = extract_arcs(real)
    assert len(clean_arcs) == 1

    fps = 30.0
    t_max = max(d.t for d in real)
    n_frames = int(t_max * fps) + 1
    static = _inject_static_cluster(
        fps, n_frames, cx=0.91, cy=0.71, jitter=0.04, density=100, seed=0
    )
    contaminated = real + static

    poisoned_arcs = extract_arcs(contaminated)
    assert len(poisoned_arcs) == len(clean_arcs)


def test_held_balls_survive_filter():
    """Legitimate hand dwell must never be mistaken for a static false
    positive: it's far under max_span_s=1.5s (hand dwell ~0.2-0.5s; the
    single-throw sim here has no next throw to end the final hold, so it
    runs to the ~0.5s lead-out tail instead -- still well under 1.5s)."""
    r = simulate_cascade(n_throws=1, fps=30.0, include_held=True, seed=5)
    dets = list(r.detections)
    assert filter_static_detections(dets) == dets


def test_slow_drift_junk_cohort_known_gap():
    """GAP CLOSED (turn-4 drift-cohort run gate, events/validate.py): the
    framing fix (gravity floor ay 0.25 -> 0.05, commit 73b0b0f) admitted
    SELF-consistent slow-drift junk cohorts that the old absolute floor
    rejected, because _gravity_prune is median-relative and cannot
    invalidate a cohort that agrees with itself -- arc EXTRACTION still
    fits these three smooth drift paths as plausible arcs (asserted below).

    analyze_detections now drops this run entirely (0 runs), even though its
    3 arcs still exist in sr.arcs (the gate removes runs, not arcs -- see
    analyze._events_from_arcs).

    Note the paths must be spatially SEPARATED and drift briskly: slow
    drifters sharing spatial bins are already killed by
    filter_static_detections (verified while building this fixture), so
    the residual gap is specifically well-separated smooth movers.
    """
    from juggletrack.analyze import analyze_detections
    from juggletrack.types import Detection

    fps = 30.0
    dets = []
    for k in range(3):
        t0 = 0.5 + k * 0.7
        v0, a = 0.12, 0.1  # apex rise v0^2/(4a) = 0.036; fitted ay ~= a
        for i in range(int(1.2 * fps)):
            dt = i / fps
            dets.append(Detection(
                frame_idx=int((t0 + dt) * fps), t=t0 + dt,
                x=0.15 + 0.22 * k + 0.15 * dt,
                y=0.6 - v0 * dt + a * dt * dt,
            ))
    sr = analyze_detections(dets)
    assert len(sr.arcs) == 3, "drift paths still fit as plausible arcs (extraction is unchanged)"
    assert sr.runs == [], "drift-cohort run gate must reject this cohort's run"


def test_split_flight_gets_stitched_back_into_one_arc():
    """Turn-4 split-stitch post-pass (final pass inside extract_arcs): a
    brief mid-flight detection dropout can make the linker/EM machinery mint
    two sequential arcs for what was really one continuous ball flight.

    Reproduce directly: one clean throw, 6 consecutive frames deleted from
    the middle. Empirically the smallest gap that still splits under the
    shipped linker budget (link_max_dt=0.18s, link_max_dist=0.08) -- a 4-5
    frame gap gets bridged by the linker itself before ever reaching the
    stitch pass (verified before writing this test: extract_arcs on this
    same fixture with a 4- or 5-frame gap already returns 1 arc; 6 frames
    is where it splits into 2, which the stitch pass must then repair).
    """
    r = simulate_cascade(n_throws=1, fps=30.0, seed=1)
    dets = sorted(r.detections, key=lambda d: d.t)
    mid = len(dets) // 2
    gapped = dets[:mid] + dets[mid + 6 :]

    arcs = extract_arcs(gapped)

    assert len(arcs) == 1
    assert arcs[0].t_start == pytest.approx(r.throw_times[0], abs=0.05)
    assert arcs[0].t_end == pytest.approx(r.throw_times[0] + r.params.flight_s, abs=0.05)


def test_split_stitch_does_not_fuse_crossing_balls():
    """The split-stitch pass must respect the same crossing-balls signature
    _merge_pass already guards against: opposite-direction x-velocity across
    the gap. Same fixture as test_merge_does_not_fuse_crossing_balls (0.13s
    gap, within the stitch pass's own 0.25s gap budget) -- confirms the new
    post-pass doesn't reopen that hole from a different angle."""
    fps = 30.0
    dt = 1.0 / fps
    apex_t, apex_y = 0.465, 0.35
    ay = 0.30 / apex_t**2

    def y_at(tt: float) -> float:
        return ay * (tt - apex_t) ** 2 + apex_y

    frame_a = [i * dt for i in range(13)]
    frame_b = [0.53 + i * dt for i in range(13)]

    dets = []
    idx = 0
    for tt in frame_a:
        dets.append(Detection(frame_idx=idx, t=tt, x=0.3 + 0.15 * tt, y=y_at(tt)))
        idx += 1
    for tt in frame_b:
        dets.append(Detection(frame_idx=idx, t=tt, x=0.42 - 0.15 * (tt - 0.53), y=y_at(tt)))
        idx += 1

    arcs = extract_arcs(dets)

    assert not any(a.t_start < 0.4 and a.t_end > 0.53 for a in arcs), (
        "a single arc spans both fragments -- opposite-direction balls were fused"
    )


def _mk_arc(id, t_start, t_end, *, ay=0.0, by=0.0, cy=0.5, bx=0.0, cx=0.5,
            n_points=10, rmse=0.005):
    return Arc(id=id, t_start=t_start, t_end=t_end, ay=ay, by=by, cy=cy,
               bx=bx, cx=cx, n_points=n_points, rmse=rmse)


def test_dedup_parallel_arcs_keeps_better_witnessed_near_duplicate():
    """Plan 5 task 2b: two arcs tracing near-identical trajectories (offset
    0.01 in both x and y) over a fully-overlapping window are the same
    physical flight seen through duplicate detection boxes -- exactly the
    box-clustering scenario this stage moves to the arc/trajectory level,
    since on REAL footage duplicate echoes and genuine crossings can't be
    told apart from box confidence alone (see
    docs/superpowers/plans/2026-08-03-meschke-validation-findings.md).
    The better-witnessed arc (higher n_points) must be the one that
    survives, not merely 'one of them'."""
    a = _mk_arc(0, 0.0, 1.0, ay=1.0, by=-1.0, cy=0.60, bx=0.1, cx=0.40,
                n_points=20, rmse=0.005)
    b = _mk_arc(1, 0.0, 1.0, ay=1.0, by=-1.0, cy=0.61, bx=0.1, cx=0.41,
                n_points=8, rmse=0.01)
    out = dedup_parallel_arcs([a, b], overlap_frac=0.5, traj_tol=0.03)
    assert [o.id for o in out] == [0]


def test_dedup_parallel_arcs_keeps_both_crossing_arcs():
    """Two arcs whose x(t) lines cross once mid-window but diverge sharply
    at the edges are two distinct real balls that happened to cross paths,
    not duplicate boxes of one ball -- the mean separation over the WHOLE
    overlap window stays large even though it is ~0 at the single crossing
    instant, so neither may be dropped even though the pair fully overlaps
    in time."""
    a = _mk_arc(0, 0.0, 2.0, bx=0.2, cx=0.3, n_points=20, rmse=0.01)
    b = _mk_arc(1, 0.0, 2.0, bx=-0.2, cx=0.7, n_points=15, rmse=0.01)
    out = dedup_parallel_arcs([a, b], overlap_frac=0.5, traj_tol=0.02)
    assert {o.id for o in out} == {0, 1}


def test_dedup_parallel_arcs_keeps_sequential_non_overlapping_arcs():
    """Two arcs from the same ball on different throws, back to back with
    no temporal overlap, must both survive regardless of trajectory shape
    -- dedup only ever compares arcs that are actually airborne at the same
    time (an identical-shape check here would be meaningless: sequential
    throws of the same juggling pattern legitimately retrace similar
    parabolas)."""
    a = _mk_arc(0, 0.0, 1.0, ay=1.0, by=-1.0, cy=0.6, bx=0.1, cx=0.4,
                n_points=20, rmse=0.005)
    b = _mk_arc(1, 1.5, 2.5, ay=1.0, by=-1.0, cy=0.6, bx=0.1, cx=0.4,
                n_points=20, rmse=0.005)
    out = dedup_parallel_arcs([a, b], overlap_frac=0.5, traj_tol=0.03)
    assert {o.id for o in out} == {0, 1}


def test_dedup_parallel_arcs_keeps_both_at_shipped_crossing_floor():
    """IMPORTANT (2b review): pin the shipped dedup operating point against
    the measured field crossing floor, not just the mechanism-level margin
    `test_dedup_parallel_arcs_keeps_both_crossing_arcs` above already checks
    (that test's crossing pair measures mean separation 0.24 against
    traj_tol=0.02 -- a 12x margin, useful for isolating the mechanism, but
    nowhere near the real operating point).

    The shipped default is `traj_tol=0.15`
    (`juggletrack.arcs.extract.ARC_DEDUP_TRAJ_TOL`, wired through
    `AnalyzeConfig.arc_dedup_traj_tol`). The measured field crossing floor
    -- `ss531_id_989`'s genuine duplicate-vs-crossing arc pairs, the
    tightest real crossing in the 22-video Meschke validation set -- is
    mean separation 0.164 (`.superpowers/sdd/task-2b-report.md` §5/§9),
    only ~9% above 0.15. Construct a synthetic crossing pair whose mean
    per-sample `|dx|+|dy|` over the full overlap window is exactly that
    0.164 floor (two lines through a shared midpoint, opposite slopes,
    sampled at the default 5 points -- same shape as the mechanism test
    above, retuned) and assert BOTH arcs survive `dedup_parallel_arcs` at
    the actual `AnalyzeConfig` defaults (read from a real `AnalyzeConfig()`
    instance, not hardcoded here, so this test tracks the shipped knobs if
    they're ever retuned) -- so any future tol bump past the 0.164 floor
    fails this test loudly instead of silently starting to swallow real
    crossings.
    """
    from juggletrack.analyze import AnalyzeConfig

    cfg = AnalyzeConfig()
    # Two lines crossing at the overlap window's midpoint (t=1 of [0, 2]):
    # mean |dx| over 5 evenly-spaced samples works out to 1.2*m for a
    # crossing slope +/-m through cx=0.5 -+ m (verified: (0.164/1.2)*1.2 ==
    # 0.164). y is identical on both arcs (ay=by=0), so mean |dx|+|dy| ==
    # mean |dx| == 0.164 exactly.
    m = 0.164 / 1.2
    a = _mk_arc(0, 0.0, 2.0, bx=m, cx=0.5 - m, n_points=20, rmse=0.005)
    b = _mk_arc(1, 0.0, 2.0, bx=-m, cx=0.5 + m, n_points=15, rmse=0.01)
    out = dedup_parallel_arcs(
        [a, b], overlap_frac=cfg.arc_dedup_overlap_frac, traj_tol=cfg.arc_dedup_traj_tol,
    )
    assert {o.id for o in out} == {0, 1}


def test_dedup_parallel_arcs_validates_knobs():
    a = _mk_arc(0, 0.0, 1.0)
    with pytest.raises(ValueError, match="overlap_frac"):
        dedup_parallel_arcs([a], overlap_frac=-0.01, traj_tol=0.02)
    with pytest.raises(ValueError, match="overlap_frac"):
        dedup_parallel_arcs([a], overlap_frac=1.01, traj_tol=0.02)
    with pytest.raises(ValueError, match="traj_tol"):
        dedup_parallel_arcs([a], overlap_frac=0.5, traj_tol=-0.01)
    # boundary values stay valid
    assert dedup_parallel_arcs([a], overlap_frac=0.0, traj_tol=0.0) == [a]
    assert dedup_parallel_arcs([a], overlap_frac=1.0, traj_tol=0.0) == [a]


# Frozen copies of the stages before their closed-form fast paths. The fast
# paths must reproduce them exactly (Arc == compares every float).


def _ref_split_ballistic(arr, idxs, resid_tol):
    pieces = []
    cur = []
    for i in idxs:
        cur.append(i)
        if len(cur) >= 4:
            arc = fit_arc(arr[cur])
            x_bad = np.max(x_residuals(arc, arr[cur])) > 2 * resid_tol
            if arc.rmse > resid_tol or x_bad:
                pieces.append(cur[:-1])
                cur = [i]
    if len(cur) >= 4:
        pieces.append(cur)
    return [p for p in pieces if len(p) >= 4]


def _ref_em_assign_refit(arr, arcs, resid_tol):
    if not arcs:
        return []
    t = arr[:, 0]
    best_res = np.full(len(arr), np.inf)
    best_arc = np.full(len(arr), -1, dtype=int)
    for k, arc in enumerate(arcs):
        in_span = (t >= arc.t_start - _EM_TIME_MARGIN) & (t <= arc.t_end + _EM_TIME_MARGIN)
        res_both = np.maximum(y_residuals(arc, arr), x_residuals(arc, arr))
        res = np.where(in_span, res_both, np.inf)
        better = res < best_res
        best_res[better] = res[better]
        best_arc[better] = k
    best_arc[best_res > 2 * resid_tol] = -1

    out = []
    for k in range(len(arcs)):
        member = np.where(best_arc == k)[0]
        if len(member) >= 3:
            try:
                out.append(fit_arc(arr[member]))
            except ValueError:
                continue
    return out


def _ref_merge_pass(arr, arcs, resid_tol):
    arcs = sorted(arcs, key=lambda a: a.t_start)
    t = arr[:, 0]
    n = len(arcs)
    used = [False] * n
    merged = []
    for i in range(n):
        if used[i]:
            continue
        a = arcs[i]
        best_j, best_union = None, None
        for j in range(i + 1, n):
            if used[j]:
                continue
            b = arcs[j]
            if b.t_start - a.t_end >= 0.2:
                break
            if a.bx * b.bx < 0 and abs(a.bx) > 0.02 and abs(b.bx) > 0.02:
                continue
            sel = ((t >= a.t_start) & (t <= a.t_end)) | ((t >= b.t_start) & (t <= b.t_end))
            pts = arr[sel]
            keep_a = y_residuals(a, pts) < 2 * resid_tol
            keep_b = y_residuals(b, pts) < 2 * resid_tol
            pts = pts[keep_a | keep_b]
            if len(pts) < 3:
                continue
            try:
                union = fit_arc(pts)
            except ValueError:
                continue
            if union.rmse > resid_tol:
                continue
            dt = pts[:, 0] - union.t_start
            x_pred = union.bx * dt + union.cx
            x_rmse = float(np.sqrt(np.mean((x_pred - pts[:, 1]) ** 2)))
            if x_rmse > 2 * resid_tol:
                continue
            if best_union is None or union.rmse < best_union.rmse:
                best_j, best_union = j, union
        if best_j is not None:
            used[i] = used[best_j] = True
            merged.append(best_union)
        else:
            merged.append(a)
    return merged


def _ref_link_fragments(
    arr: np.ndarray, max_dt: float, max_dist: float, *, smooth_velocity: bool = False,
) -> list[list[int]]:
    open_frags: list[dict] = []
    done: list[list[int]] = []
    for i in range(len(arr)):
        t, x, y = arr[i, 0], arr[i, 1], arr[i, 2]
        still = []
        for fr in open_frags:
            if t - fr["t"] > max_dt:
                done.append(fr["idxs"])
            else:
                still.append(fr)
        open_frags = still
        best, best_d = None, max_dist
        for fr in open_frags:
            dt = t - fr["t"]
            if dt <= 0:
                continue
            d = math.hypot(x - (fr["x"] + fr["vx"] * dt), y - (fr["y"] + fr["vy"] * dt))
            if d < best_d:
                best, best_d = fr, d
        if best is None:
            open_frags.append({"idxs": [i], "t": t, "x": x, "y": y, "vx": 0.0, "vy": 0.0})
        else:
            t0, x0, y0 = best["t"], best["x"], best["y"]
            if smooth_velocity:
                indices = best["idxs"]
                start = indices[max(0, len(indices) - 4)]
                t0, x0, y0 = arr[start, :3]
            dt = t - t0
            best["vx"], best["vy"] = (x - x0) / dt, (y - y0) / dt
            best["t"], best["x"], best["y"] = t, x, y
            best["idxs"].append(i)
    done.extend(fr["idxs"] for fr in open_frags)
    return [f for f in done if len(f) >= 4]


def _ref_filter_static_detections(dets, cell, max_span_s):
    bins: dict[tuple[int, int], list[float]] = {}
    keys: list[tuple[int, int]] = []
    for d in dets:
        k = (math.floor(d.x / cell), math.floor(d.y / cell))
        keys.append(k)
        bins.setdefault(k, []).append(d.t)

    static_bin: dict[tuple[int, int], bool] = {}
    for k, ts in bins.items():
        ts = sorted(ts)
        run_start = ts[0]
        prev = ts[0]
        is_static = False
        for t in ts[1:]:
            if t - prev > extract._STATIC_RUN_GAP_S:
                run_start = t  # gap breaks the run: start a fresh one
            elif t - run_start > max_span_s:
                is_static = True
                break
            prev = t
        static_bin[k] = is_static

    return [d for d, k in zip(dets, keys) if not static_bin[k]]


def _sorted_points(dets):
    arr = points_array(dets)
    return arr[np.lexsort((arr[:, 3], arr[:, 2], arr[:, 1], arr[:, 0]))]


def _crossing_cloud():
    dets = []
    for f in range(31):
        t = f / 30.0
        y = 0.65 - 1.2 * t + 1.2 * t * t
        dets.append(Detection(frame_idx=f, t=t, x=0.3 + 0.3 * t, y=y))
        dets.append(Detection(frame_idx=f, t=t, x=0.6 - 0.3 * t, y=y + 0.001))
    return dets


def _duplicate_box_cloud():
    rng = np.random.default_rng(7)
    base = simulate_cascade(n_throws=8, fps=30.0, noise=0.002, seed=7).detections
    dets = []
    for d in base:
        for _ in range(int(rng.integers(1, 4))):
            dets.append(d.model_copy(update={
                "x": d.x + float(rng.normal(0, 0.003)),
                "y": d.y + float(rng.normal(0, 0.003)),
                "confidence": float(rng.uniform(0.05, 1.0)),
            }))
    return dets


def _low_confidence_cloud():
    rng = np.random.default_rng(11)
    base = simulate_cascade(n_throws=10, fps=30.0, noise=0.004, dropout=0.1, seed=11).detections
    conf = rng.choice([0.0, 1e-6, 1e-3, 0.02, 0.3, 1.0], size=len(base),
                      p=[0.08, 0.1, 0.2, 0.2, 0.2, 0.22])
    return [d.model_copy(update={"confidence": float(c)}) for d, c in zip(base, conf)]


def _random_cloud():
    rng = np.random.default_rng(13)
    frames = rng.integers(0, 120, size=500)
    return [
        Detection(frame_idx=int(f), t=f / 30.0, x=float(rng.uniform(0.2, 0.8)),
                  y=float(rng.uniform(0.2, 0.8)), confidence=float(rng.uniform(0.01, 1.0)))
        for f in frames
    ]


_CLOUDS = {
    "clean": lambda: simulate_cascade(n_throws=12, fps=30.0, seed=1).detections,
    "noisy": lambda: simulate_cascade(
        n_throws=12, fps=30.0, noise=0.004, dropout=0.15, seed=2).detections,
    "false-positives": lambda: simulate_cascade(
        n_throws=12, fps=30.0, noise=0.003, false_positives_per_frame=0.5, seed=3).detections,
    "drop": lambda: simulate_cascade(n_throws=12, fps=30.0, drop_at_throw=6, seed=4).detections,
    "crossing": _crossing_cloud,
    "duplicate-boxes": _duplicate_box_cloud,
    "low-confidence": _low_confidence_cloud,
    "random": _random_cloud,
}


def _window_arcs(arr, n, seed):
    rng = np.random.default_rng(seed)
    t = arr[:, 0]
    arcs = []
    while len(arcs) < n:
        t0 = rng.uniform(t[0], t[-1])
        win = arr[(t >= t0) & (t <= t0 + rng.uniform(0.05, 0.8))]
        if len(win) >= 3 and win[-1, 0] > win[0, 0]:
            arcs.append(fit_arc(win))
    return arcs


def _fragment(seed, n=24, y_noise=0.004, x_noise=0.004, weights=(0.05, 1.0), switch_at=None):
    rng = np.random.default_rng(seed)
    t = 10.0 + np.cumsum(rng.uniform(1 / 60, 1 / 12, n))
    dt = t - t[0]
    y = 0.7 - rng.uniform(1.0, 2.5) * dt + rng.uniform(2.0, 6.0) * dt**2
    x = 0.3 + rng.uniform(-0.4, 0.4) * dt
    if switch_at is not None:
        x[switch_at:] = 0.6 - rng.uniform(0.2, 0.4) * dt[switch_at:]
    lo, hi = weights
    w = rng.uniform(lo, hi, n)
    return np.column_stack([
        t, x + rng.normal(0, x_noise, n), y + rng.normal(0, y_noise, n), w,
    ])


_FRAGMENTS = (
    [_fragment(s) for s in range(20)]
    + [_fragment(100 + s, n=60, y_noise=0.01, x_noise=0.01) for s in range(10)]
    + [_fragment(200 + s, switch_at=12) for s in range(10)]
    + [_fragment(300 + s, y_noise=0.002, weights=(1e-12, 1e-3)) for s in range(10)]
    + [_fragment(400 + s, y_noise=0.0, x_noise=0.0) for s in range(5)]
)


@pytest.fixture(params=[False, True], ids=["one-block", "small-blocks"])
def blocks(request, monkeypatch):
    """The stages work through long recordings in blocks. The clouds here fit in
    one block, so also run them with blocks of a few arcs, pairs or prefixes."""
    if request.param:
        monkeypatch.setattr(extract, "_BLOCK", 3)
        monkeypatch.setattr(extract, "_PREFIXES", 2)


@pytest.mark.parametrize("cloud", sorted(_CLOUDS))
@pytest.mark.parametrize("smooth_velocity", [False, True])
def test_linking_matches_reference(cloud, smooth_velocity):
    arr = _sorted_points(_CLOUDS[cloud]())
    coarse = arr.copy()
    coarse[:, 1:3] = arr[:, 1:3].round(2)  # some boxes are equally near to two fragments
    for max_dt, max_dist in ((0.18, 0.08), (0.05, 0.03), (0.4, 0.3)):
        for rows in (arr, coarse):
            fragments = _link_fragments(rows, max_dt, max_dist, smooth_velocity=smooth_velocity)
            assert fragments == _ref_link_fragments(
                rows, max_dt, max_dist, smooth_velocity=smooth_velocity)


def test_static_filter_matches_reference(monkeypatch):
    # Times on a grid of 1/32 s, whose differences are exact, meet both limits exactly.
    monkeypatch.setattr(extract, "_STATIC_RUN_GAP_S", 0.125)
    rng = np.random.default_rng(17)
    kept = []
    for _ in range(60):
        t = np.sort(rng.integers(0, 320, size=200)) / 32.0
        spots = rng.uniform(-0.2, 1.2, (6, 2))
        # Boxes beside the spots move from cell to cell, some of them on a cell's edge.
        x, y = (spots[rng.integers(0, 6, 200)] + rng.normal(0, 0.02, (200, 2))).round(2).T
        dets = [Detection(frame_idx=i, t=t[i], x=x[i], y=y[i]) for i in rng.permutation(200)]
        cell, max_span_s = rng.choice([0.03, 0.05, 0.2]), rng.choice([-1.0, 0.0, 0.25, 0.5, 2.0])
        moving = filter_static_detections(dets, cell=cell, max_span_s=max_span_s)
        assert [id(d) for d in moving] == [
            id(d) for d in _ref_filter_static_detections(dets, cell, max_span_s)]
        kept.append(len(moving))
    assert 0 < np.mean(kept) < 200
    assert filter_static_detections([]) == []


@pytest.mark.parametrize("cloud", sorted(_CLOUDS))
@pytest.mark.parametrize("resid_tol", [0.005, 0.02, 0.08])
def test_split_matches_reference_on_linked_fragments(cloud, resid_tol, blocks):
    arr = _sorted_points(_CLOUDS[cloud]())
    for frag in _link_fragments(arr, 0.18, 0.08):
        assert _split_ballistic(arr, frag, resid_tol) == _ref_split_ballistic(arr, frag, resid_tol)


@pytest.mark.parametrize("resid_tol", [0.001, 0.004, 0.02])
def test_split_matches_reference_on_synthetic_fragments(resid_tol, blocks):
    for arr in _FRAGMENTS:
        idxs = list(range(len(arr)))
        assert _split_ballistic(arr, idxs, resid_tol) == _ref_split_ballistic(arr, idxs, resid_tol)


def _prefix_stats(arr):
    out = []
    for k in range(4, len(arr) + 1):
        arc = fit_arc(arr[:k])
        out.append((arc.rmse, float(np.max(x_residuals(arc, arr[:k])))))
    return out


@pytest.mark.parametrize("stat", ["y-rmse", "x-max"])
def test_split_matches_reference_when_a_statistic_ties_its_threshold(stat):
    """The closed-form statistic differs from fit_arc's in the last bits, so at
    a tie and one ulp either side only the margin keeps decisions identical."""
    for seed in range(30):
        if stat == "y-rmse":
            arr = _fragment(500 + seed, y_noise=0.005, x_noise=1e-4)
            tie = max(r for r, _ in _prefix_stats(arr))
        else:
            arr = _fragment(600 + seed, y_noise=1e-4, x_noise=0.005)
            tie = max(x for _, x in _prefix_stats(arr)) / 2
        idxs = list(range(len(arr)))
        below = np.nextafter(tie, 0.0)
        assert _ref_split_ballistic(arr, idxs, below) != _ref_split_ballistic(arr, idxs, tie)
        for resid_tol in (below, tie, np.nextafter(tie, np.inf)):
            assert (
                _split_ballistic(arr, idxs, resid_tol)
                == _ref_split_ballistic(arr, idxs, resid_tol)
            ), (seed, resid_tol)


@pytest.mark.parametrize("seed", range(20))
def test_prefix_misses_reproduce_fit_arc_on_every_prefix(seed):
    """A wrong x line can have a smaller max residual than fit_arc's, so the
    running sums must reproduce fit_arc's statistics, not merely bound them."""
    rng = np.random.default_rng(seed)
    n = 40
    t = 3.0 + np.cumsum(rng.uniform(1 / 60, 1 / 12, n))
    dt = t - t[0]
    y = 0.7 - 1.8 * dt + 4.0 * dt**2 + rng.normal(0, 0.01, n)
    x = 0.3 + 0.2 * dt + 0.01 * rng.standard_t(2, n)
    rows = np.column_stack([t, x, y, rng.uniform(0.05, 1.0, n)])
    y_rmse, x_max = _prefix_misses(rows, 4)
    assert len(y_rmse) == len(x_max) == n - 3
    for k in range(4, n + 1):
        arc = fit_arc(rows[:k])
        assert y_rmse[k - 4] == pytest.approx(arc.rmse, rel=1e-9), k
        assert x_max[k - 4] == pytest.approx(x_residuals(arc, rows[:k]).max(), rel=1e-9), k


def _split_flight(seed, *, y_step, x_step, overlap):
    """One flight cut into two arcs whose halves disagree by ``y_step`` in y and
    ``x_step`` in x, so the union's misfit is the step alone."""
    rng = np.random.default_rng(seed)
    t = 20.0 + np.arange(28) / 30.0
    cut = 20.45
    lo_end, hi_start = (cut + 0.06, cut - 0.06) if overlap else (cut - 0.04, cut + 0.04)
    half_a, half_b = t <= lo_end, t >= hi_start
    dt = t - t[0]
    y = 0.7 - 1.6 * dt + 4.0 * dt**2 + rng.normal(0, 1e-4, len(t))
    x = 0.3 + 0.15 * dt + rng.normal(0, 1e-4, len(t))
    pts_a = np.column_stack([t, x, y, rng.uniform(0.2, 1.0, len(t))])[half_a]
    pts_b = np.column_stack([t, x + x_step, y + y_step, rng.uniform(0.2, 1.0, len(t))])[half_b]
    arr = _sorted_points([
        Detection(frame_idx=0, t=tt, x=xx, y=yy, confidence=c)
        for tt, xx, yy, c in np.vstack([pts_a, pts_b])
    ])
    return arr, [fit_arc(pts_a), fit_arc(pts_b)]


def _union_stats(arr, arcs):
    a, b = arcs
    t = arr[:, 0]
    pts = arr[((t >= a.t_start) & (t <= a.t_end)) | ((t >= b.t_start) & (t <= b.t_end))]
    union = fit_arc(pts)
    dt = pts[:, 0] - union.t_start
    return union.rmse, float(np.sqrt(np.mean((union.bx * dt + union.cx - pts[:, 1]) ** 2)))


@pytest.mark.parametrize("stat", ["y-rmse", "x-rmse"])
def test_merge_matches_reference_when_a_statistic_ties_its_threshold(stat):
    """At a tie and one ulp either side, only the margin keeps the closed-form
    pre-reject from dropping a union fit_arc would accept."""
    for seed in range(30):
        overlap = seed % 2 == 1
        if stat == "y-rmse":
            arr, arcs = _split_flight(seed, y_step=0.01, x_step=0.0, overlap=overlap)
            tie = _union_stats(arr, arcs)[0]
        else:
            arr, arcs = _split_flight(seed, y_step=0.0, x_step=0.02, overlap=overlap)
            tie = _union_stats(arr, arcs)[1] / 2
        assert len(_ref_merge_pass(arr, arcs, tie)) == 1
        assert len(_ref_merge_pass(arr, arcs, np.nextafter(tie, 0.0))) == 2
        for resid_tol in (np.nextafter(tie, 0.0), tie, np.nextafter(tie, np.inf)):
            assert _merge_pass(arr, arcs, resid_tol) == _ref_merge_pass(arr, arcs, resid_tol), (
                seed, resid_tol,
            )


def _light_head_union(seed, *, gap, offset):
    """A nearly weightless point ``gap`` seconds ahead of eleven dense ones puts
    the union's polynomial basis far from its data, so its normal equations
    are nearly singular."""
    rng = np.random.default_rng(seed)
    t = 20.0 + np.concatenate([[0.0], gap + np.arange(11) / 30.0])
    dt = t - t[0]
    ay, by, cy, bx, cx = 0.12, -0.5, 0.9 + offset, 0.2, 0.2
    y = ay * dt**2 + by * dt + cy + rng.normal(0, 1e-7, len(t))
    y[6:] += 5e-6
    x = bx * dt + cx + rng.normal(0, 1e-7, len(t))
    w = rng.uniform(0.2, 1.0, len(t))
    w[0] = 1e-6
    arr = _sorted_points([
        Detection(frame_idx=0, t=tt, x=xx, y=yy, confidence=c)
        for tt, xx, yy, c in np.column_stack([t, x, y, w])
    ])
    d = dt[6]
    return arr, [
        Arc(id=-1, t_start=t[0], t_end=t[5], ay=ay, by=by, cy=cy, bx=bx, cx=cx,
            n_points=6, rmse=0.0),
        Arc(id=-1, t_start=t[6], t_end=t[-1], ay=ay, by=by + 2 * ay * d,
            cy=cy + by * d + ay * d * d + 5e-6, bx=bx, cx=cx + bx * d, n_points=6, rmse=0.0),
    ]


@pytest.mark.parametrize(("gap", "offset"), [
    pytest.param(0.6, 1e6, id="far-from-origin"),
    pytest.param(3.5, 0.0, id="below-det-floor"),
])
def test_merge_matches_reference_at_y_ties_on_ill_conditioned_unions(gap, offset):
    """Far from the origin and below the conditioning floor the closed-form
    y-rmse overstates the union's, so the margin must grow with the
    coordinates and near-singular unions must reach fit_arc."""
    for seed in range(20):
        arr, arcs = _light_head_union(seed, gap=gap, offset=offset)
        tie = _union_stats(arr, arcs)[0]
        assert len(_ref_merge_pass(arr, arcs, tie)) == 1
        assert len(_ref_merge_pass(arr, arcs, np.nextafter(tie, 0.0))) == 2
        for resid_tol in (np.nextafter(tie, 0.0), tie, np.nextafter(tie, np.inf)):
            assert _merge_pass(arr, arcs, resid_tol) == _ref_merge_pass(arr, arcs, resid_tol), (
                seed, resid_tol,
            )


def test_merge_matches_reference_on_two_timestamp_unions():
    """Duplicate boxes can leave a union with only two distinct timestamps.
    polyfit's rank-deficient fit then accepts unions that the normal equations
    cannot even solve, so these must reach fit_arc's own acceptance test."""
    merged = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        t = np.repeat([5.0, 5.0 + 1 / 30], rng.integers(2, 5, size=2))
        pts = np.column_stack([
            t,
            0.4 + 0.3 * (t - 5.0) + rng.normal(0, 0.002, len(t)),
            0.6 - 0.9 * (t - 5.0) + rng.normal(0, 0.002, len(t)),
            rng.uniform(0.05, 1.0, len(t)),
        ])
        arr = _sorted_points([
            Detection(frame_idx=0, t=tt, x=xx, y=yy, confidence=c) for tt, xx, yy, c in pts
        ])
        first = np.flatnonzero(arr[:, 0] == 5.0)
        second = np.flatnonzero(arr[:, 0] > 5.0)
        arcs = [
            fit_arc(arr[np.concatenate([rng.choice(first, 2, replace=False), rng.choice(second, 1)])])
            for _ in range(3)
        ]
        expected = _ref_merge_pass(arr, arcs, 0.02)
        assert _merge_pass(arr, arcs, 0.02) == expected
        merged += len(expected) < len(arcs)
    assert merged > 0


def _ref_grow_flight(rows, apex, free, swing, resid_tol):
    """`_grow_flight` with a fit_arc call wherever it solves its running sums."""
    ceiling, last = rows[apex][2] + swing, len(rows) - 1
    lo = hi = apex
    while lo > free and rows[lo - 1][2] <= ceiling:
        lo -= 1
    while hi < last and rows[hi + 1][2] <= ceiling:
        hi += 1
    if hi - lo < 3:
        return None
    arc, grew = fit_arc(np.array(rows[lo : hi + 1])), True
    while grew:
        grew = False
        for nxt in (hi + 1, lo - 1):
            if not free <= nxt <= last:
                continue
            row = np.array(rows[nxt : nxt + 1])
            if y_residuals(arc, row)[0] > resid_tol or x_residuals(arc, row)[0] > 2 * resid_tol:
                continue
            lo, hi, grew = min(lo, nxt), max(hi, nxt), True
            arc = fit_arc(np.array(rows[lo : hi + 1]))
    if arc.ay <= 0:
        return None
    top = arc.t_start - arc.by / (2 * arc.ay)
    reach = min(top - rows[lo][0], rows[hi][0] - top)
    if reach <= 0 or arc.ay * reach**2 < swing:
        return None
    if x_residuals(arc, np.array(rows[lo : hi + 1])).max() > 2 * resid_tol:
        return None
    return lo, hi, arc.ay


@pytest.mark.parametrize("resid_tol", [0.005, 0.02, 0.08])
def test_grown_flights_match_reference(resid_tol):
    grown = 0
    for cloud in sorted(_CLOUDS):
        arr = _sorted_points(_CLOUDS[cloud]())
        for frag in _link_fragments(arr, 0.18, 0.08):
            rows, fits = arr[frag].tolist(), []
            for apex in _apexes([row[2] for row in rows], 2 * resid_tol):
                got = _grow_flight(rows, apex, 0, 2 * resid_tol, resid_tol, _exact_margin(arr[frag]))
                expected = _ref_grow_flight(rows, apex, 0, 2 * resid_tol, resid_tol)
                assert got == expected, (cloud, apex)
                grown += expected is not None
                fits.append((apex, expected and fit_arc(arr[frag][expected[0] : expected[1] + 1])))
            assert list(_apex_fits(arr[frag], resid_tol)) == fits, cloud
    assert grown > 20


def test_grown_flights_match_reference_on_uneven_confidence():
    """Two confident detections among faint ones often leave the running sums
    too ill-conditioned to solve. Those steps must fall back to fit_arc."""
    rng = np.random.default_rng(0)
    refused = grown = 0
    for k in range(100):
        t = np.arange(13) / 30
        w = 10 ** rng.uniform(-3, -2, 13)
        w[rng.choice(13, 2, replace=False)] = 1.0
        x = 0.4 + 0.3 * t + rng.normal(0, 0.003, 13)
        y = 0.5 + 2.0 * (t - 0.2) ** 2 + rng.normal(0, 0.003, 13)
        rows = np.column_stack([10 + t, x, y, w])
        expected = _ref_grow_flight(rows.tolist(), 6, 0, 0.02, 0.01)
        assert _grow_flight(rows.tolist(), 6, 0, 0.02, 0.01, _exact_margin(rows)) == expected, k
        refused += _Moments.of(rows).solve() is None
        grown += expected is not None
    assert refused > 20 and 20 < grown < 100


@pytest.mark.parametrize("axis, limit", [(1, 0.02), (2, 0.01)])
def test_a_point_on_the_growth_limit_matches_reference(axis, limit):
    """Move the first point that growth tests to within 40 doubles of its x
    or y limit. The running sums round differently from fit_arc there, so
    fit_arc must decide whether the point joins. `_seed_pieces` reports the
    fitted ay of every flight it grows."""
    rng = np.random.default_rng(1)
    joined = set()
    for k in range(20):
        t = np.arange(13) / 30
        x = 0.4 + 0.3 * t + rng.normal(0, 0.002, 13)
        y = 0.5 + 2.0 * (t - 0.2) ** 2 + rng.normal(0, 0.002, 13)
        rows = np.column_stack([10 + t, x, y, rng.uniform(0.05, 1, 13)])
        (apex,) = _apexes(y.tolist(), 0.02)
        ceiling = y[apex] + 0.02
        hi = next(i for i in range(apex, 13) if y[i + 1] > ceiling)
        lo = next(i for i in range(apex, -1, -1) if y[i - 1] > ceiling)
        arc = fit_arc(rows[lo : hi + 1])
        on_fit = (arc.x_at if axis == 1 else arc.y_at)(rows[hi + 1, 0])
        for step in range(-40, 41):
            rows[hi + 1, axis] = on_fit + limit + step * np.spacing(on_fit + limit)
            expected = _ref_grow_flight(rows.tolist(), apex, 0, 0.02, 0.01)
            got = _seed_pieces(rows, list(range(13)), 0.01).gravities
            assert got == ([] if expected is None else [expected[2]]), (k, step)
            recovered = expected and fit_arc(rows[expected[0] : expected[1] + 1])
            assert list(_apex_fits(rows, 0.01)) == [(apex, recovered)], (k, step)
            joined.add(expected is not None and expected[1] > hi)
    assert joined == {True, False}


def test_growth_across_a_gap_longer_than_the_run_matches_reference():
    """Four faint and confident points 12 ms long, then a gap of 0.18 s. The
    rounding error of the running sums grows with the square of the gap over
    the run, and puts the point after the gap 1e-7 inside the limit. fit_arc
    puts it 1e-7 outside."""
    rows = [
        [0.0, 0.29250000000000004, 0.5151743736882043, 0.9540991939032569],
        [0.17916666666666667, 0.34625, 0.3560438821201935, 0.013424744338976141],
        [0.35833333333333334, 0.4001314547990059, 0.3001882462742176, 0.01287546142108101],
        [0.3625, 0.4012547482745903, 0.3000421253657421, 0.9761928861573518],
        [0.3666666666666667, 0.40248102170607286, 0.2998270400349847, 0.013926072407722399],
        [0.37083333333333335, 0.4037119469199328, 0.29989150983406077, 0.012118321997318224],
        [0.55, 0.4575, 0.37141217301444707, 0.9595191111767531],
        [0.7291666666666667, 0.51125, 0.512069167184737, 0.8960158010683321],
    ]
    expected = _ref_grow_flight(rows, 4, 0, 0.04, 0.02)
    assert expected is not None
    assert _grow_flight(rows, 4, 0, 0.04, 0.02, _exact_margin(np.array(rows))) == expected
    rows = np.array(rows)
    assert list(_apex_fits(rows, 0.02)) == [(4, fit_arc(rows[expected[0] : expected[1] + 1]))]


@pytest.mark.parametrize("weightless", [slice(8, 16), slice(0, 8), slice(None)])
def test_detections_without_confidence_are_left_out(weightless):
    """Fits weight each point by its confidence, so points at 0 cannot be
    fitted. Extraction must give what it gives without them."""
    dets = [
        Detection(frame_idx=f, t=f / 30, x=0.4 + 0.1 * f / 30, y=0.3 + 2.0 * ((f - 12) / 30) ** 2, confidence=0.9)
        for f in range(24)
    ]
    faint = {d.frame_idx for d in dets[weightless]}
    seen = [d for d in dets if d.frame_idx not in faint]
    mixed = [d.model_copy(update={"confidence": 0.0}) if d.frame_idx in faint else d for d in dets]
    assert extract_arcs(mixed) == extract_arcs(seen)
    faintest = [d.model_copy(update={"confidence": 0.001}) if d.frame_idx in faint else d for d in dets]
    assert [arc.n_points for arc in extract_arcs(faintest)] == [24]


def test_a_continuing_fall_matches_reference_at_its_limits():
    """A stretch keeps falling when its gravity, y error and x error are all
    within their limits. Put each limit just above and just below the value
    that fit_arc gives."""
    checked = 0
    for arr in _FRAGMENTS[:20]:
        arc = fit_arc(arr)
        x_max = float(x_residuals(arc, arr).max())
        fits = max(arc.rmse, x_max / 2)
        for side in (1, -1):
            for nudge in (1e-6, -1e-6):
                edge = arc.ay / (1 + side * _GRAVITY_BAND * (1 + nudge))
                assert _keeps_falling(arr, edge, 1.01 * fits) == (nudge < 0)
        for nudge in (1e-6, -1e-6):
            assert _keeps_falling(arr, arc.ay, fits * (1 + nudge)) == (nudge > 0)
        checked += arc.rmse > x_max / 2
    assert 0 < checked < 20, "both the y limit and the x limit must decide some cases"


@pytest.mark.parametrize("cloud", sorted(_CLOUDS))
@pytest.mark.parametrize("resid_tol", [0.005, 0.02, 0.08])
def test_em_and_merge_match_reference_through_extraction(cloud, resid_tol, blocks):
    arr = _sorted_points(_CLOUDS[cloud]())
    arcs = []
    for frag in _link_fragments(arr, 0.18, 0.08):
        for seed in _split_ballistic(arr, frag, resid_tol):
            try:
                arcs.append(fit_arc(arr[seed]))
            except ValueError:
                continue
    for _ in range(3):
        refit = _em_assign_refit(arr, arcs, resid_tol)
        assert refit == _ref_em_assign_refit(arr, arcs, resid_tol)
        merged = _merge_pass(arr, refit, resid_tol)
        assert merged == _ref_merge_pass(arr, refit, resid_tol)
        arcs = merged


def test_em_claim_window_includes_points_exactly_at_the_margin():
    arr = _sorted_points(simulate_cascade(n_throws=1, fps=30.0, seed=0).detections)
    arc = fit_arc(arr)
    lo, hi = arc.t_start - _EM_TIME_MARGIN, arc.t_end + _EM_TIME_MARGIN
    edges = [lo, hi, np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf)]
    extra = np.array([[t, arc.x_at(t), arc.y_at(t), 1.0] for t in edges])
    arr = _sorted_points([
        Detection(frame_idx=0, t=t, x=x, y=y, confidence=c)
        for t, x, y, c in np.vstack([arr, extra])
    ])

    refit = _em_assign_refit(arr, [arc], 0.02)

    assert refit == _ref_em_assign_refit(arr, [arc], 0.02)
    assert [(a.t_start, a.t_end, a.n_points) for a in refit] == [(lo, hi, arc.n_points + 2)]


@pytest.mark.parametrize("cloud", sorted(_CLOUDS))
@pytest.mark.parametrize("resid_tol", [0.02, 0.2])
def test_em_and_merge_match_reference_on_arbitrary_spans(cloud, resid_tol, blocks):
    arr = _sorted_points(_CLOUDS[cloud]())
    for seed in range(3):
        arcs = _window_arcs(arr, 25, seed)
        assert _em_assign_refit(arr, arcs, resid_tol) == _ref_em_assign_refit(arr, arcs, resid_tol)
        # Every point is as near to an arc as to its copy, which may be in another block.
        copies = [a.model_copy() for a in arcs]
        assert _em_assign_refit(arr, arcs + copies, resid_tol) == _ref_em_assign_refit(
            arr, arcs + copies, resid_tol)
        assert _merge_pass(arr, arcs, resid_tol) == _ref_merge_pass(arr, arcs, resid_tol)


def _fit_arc_counter(monkeypatch):
    """Count fit_arc calls in extract and in the frozen copies above:
    ``count(fn, *args)`` runs fn and returns how many calls it made."""
    calls = 0
    real = extract.fit_arc

    def counting(arr, arc_id=-1):
        nonlocal calls
        calls += 1
        return real(arr, arc_id)

    monkeypatch.setattr(extract, "fit_arc", counting)
    monkeypatch.setitem(globals(), "fit_arc", counting)

    def count(fn, *args):
        nonlocal calls
        calls = 0
        fn(*args)
        return calls

    return count


@pytest.mark.parametrize("cloud", ["clean", "noisy", "drop", "duplicate-boxes"])
def test_fast_paths_spare_most_fit_arc_calls(cloud, monkeypatch):
    """Every parity test still passes if the fast paths silently stop firing,
    so pin how often fit_arc runs against the frozen copies, which call it at
    every step. The clouds sit about 100 s from the origin, as a long live
    session does, because moment sums taken about t=0 instead of the window's
    first timestamp fail the conditioning check there and fall back to fit_arc
    on every union."""
    count = _fit_arc_counter(monkeypatch)
    arr = _sorted_points(_CLOUDS[cloud]())
    arr[:, 0] += 100.0
    frags = _link_fragments(arr, 0.18, 0.08)
    split = sum(count(_split_ballistic, arr, f, 0.02) for f in frags)
    split_ref = sum(count(_ref_split_ballistic, arr, f, 0.02) for f in frags)
    assert split <= split_ref / 100, (split, split_ref)

    arcs = [fit_arc(arr[p]) for f in frags for p in _split_ballistic(arr, f, 0.02)]
    arcs = _em_assign_refit(arr, arcs, 0.02)
    merge = count(_merge_pass, arr, arcs, 0.02)
    merge_ref = count(_ref_merge_pass, arr, arcs, 0.02)
    assert merge <= merge_ref / 3, (merge, merge_ref)


def _doubtful_tail(seed, ratio, bend=0.01):
    """The hardest union known for the closed form: a box, three certain ones
    microseconds apart, and a long tail whose confidence is ``ratio`` times lower.
    y is one parabola, and x leaves a line by ``bend`` times the time squared."""
    rng = np.random.default_rng(seed)
    t = np.concatenate([[0.0], rng.uniform(2e-4, 2e-3) + 1.5e-6 * np.arange(3),
                        0.19 + 0.15 * np.arange(rng.integers(8, 31))])
    y = 0.9 - rng.uniform(0.3, 0.8) * t + rng.uniform(0.05, 0.15) * t**2
    x = 0.4 + rng.uniform(-0.2, 0.2) * t + bend * t**2
    w = np.full(len(t), 1 / ratio)
    w[0], w[1:4] = ratio ** -rng.uniform(0.35, 0.65), 1
    return np.column_stack([t, x, y, w])


def _x_rmse(arr):
    return np.sqrt(np.mean(x_residuals(fit_arc(arr), arr) ** 2))


@pytest.mark.parametrize("ratio", [10**3.9, 10**6.9])
def test_the_closed_form_stays_within_its_margin_where_it_decides(ratio):
    merged, decided = 0, 0
    for seed in range(100):
        arr = _doubtful_tail(seed, ratio)
        y_rmse, x_max = _prefix_misses(arr, len(arr))
        margin = _exact_margin(arr)
        if math.isfinite(margin) and math.isfinite(y_rmse[0]):
            arc = fit_arc(arr)
            assert abs(y_rmse[0] - arc.rmse) < margin / 10
            assert abs(x_max[0] - x_residuals(arc, arr).max()) < margin / 10
            decided += 1

        # x misses its line by just less than a merge allows, then by just more.
        limit = 0.01 * 2 * 0.02 / _x_rmse(arr)
        for bend in (limit * (1 - 1e-7), limit * (1 + 1e-7)):
            arr = _doubtful_tail(seed, ratio, bend)
            halves = [fit_arc(arr[:4]), fit_arc(arr[4:])]
            union = _merge_pass(arr, halves, 0.02)
            assert union == _ref_merge_pass(arr, halves, 0.02)
            merged += len(union) == 1
    assert 0 < merged < 200
    assert decided == (100 if ratio < 1e4 else 0)


@pytest.mark.parametrize("bound", ["weight-ratio", "timestamp-gap"])
def test_fast_paths_defer_to_fit_arc_outside_their_tested_bounds(bound, monkeypatch):
    """Beyond these bounds the closed-form solve and fit_arc can disagree, so
    fit_arc must make every decision there."""
    count = _fit_arc_counter(monkeypatch)
    frag = _fragment(700, n=40)
    cloud = _sorted_points(_CLOUDS["clean"]())
    if bound == "weight-ratio":
        frag[20, 3] = 1e-9
        cloud[len(cloud) // 2, 3] = 1e-9
    else:
        frag[20, 0] = frag[19, 0] + 5e-7
        cloud = np.insert(cloud, 1, cloud[0] + [5e-7, 0.0, 0.0, 0.0], axis=0)

    idxs = list(range(len(frag)))
    assert count(_split_ballistic, frag, idxs, 0.02) == count(_ref_split_ballistic, frag, idxs, 0.02)
    assert _split_ballistic(frag, idxs, 0.02) == _ref_split_ballistic(frag, idxs, 0.02)

    arcs = [
        fit_arc(cloud[p])
        for f in _link_fragments(cloud, 0.18, 0.08)
        for p in _ref_split_ballistic(cloud, f, 0.02)
    ]
    assert count(_merge_pass, cloud, arcs, 0.02) == count(_ref_merge_pass, cloud, arcs, 0.02)
    assert _merge_pass(cloud, arcs, 0.02) == _ref_merge_pass(cloud, arcs, 0.02)
