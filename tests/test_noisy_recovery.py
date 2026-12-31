import pytest
from typer.testing import CliRunner

from juggletrack.analyze import AnalyzeConfig, analyze_detections
from juggletrack.arcs.recover import recover_relinked_flights
from juggletrack.events.catches import reported_catches
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.sim import CascadeParams, scheduled_flight, simulate_cascade
from juggletrack.types import Arc, Detection, Run, SessionResult
from tests.helpers import write_test_video

RECOVERY = AnalyzeConfig(recover_noisy_flights=True)


def test_relinking_adds_unique_catches_without_replacing_ordinary_fits_or_times():
    sim = simulate_cascade(n_throws=60, noise=.008, seed=2)
    baseline = analyze_detections(sim.detections)
    recovered = analyze_detections(sim.detections, RECOVERY)
    before, after = baseline.runs[0], recovered.runs[0]
    assert (before.catches, after.catches) == (55, 60)
    assert (before.start_t, before.end_t) == (after.start_t, after.end_t)
    assert recovered.meta["noisy_flights_recovered"] == 5
    assert recovered.arcs[:len(baseline.arcs)] == baseline.arcs
    events = reported_catches(recovered)
    assert all(c in events for c in reported_catches(baseline))
    assert sorted(c.t for c in events) == pytest.approx(sim.catch_times, abs=.14)


def test_noisy_recovery_keeps_both_attempts_when_recording_continues_through_a_pause():
    sim = simulate_cascade(n_throws=60, noise=.008, seed=2)
    dets = sim.detections + [
        d.model_copy(update={"t": d.t + 30, "frame_idx": d.frame_idx + 900})
        for d in sim.detections
    ]
    ordinary = analyze_detections(dets)
    recovered = analyze_detections(dets, RECOVERY)
    assert [r.catches for r in ordinary.runs] == [55, 55]
    assert [r.catches for r in recovered.runs] == [60, 60]
    assert recovered.meta["noisy_flights_recovered"] == 10
    assert recovered.drops == ordinary.drops == []
    assert recovered.arcs[:len(ordinary.arcs)] == ordinary.arcs
    for before, after in zip(ordinary.runs, recovered.runs, strict=True):
        assert set(before.arc_ids) <= set(after.arc_ids)
        assert (before.start_t, before.end_t, before.end_reason) == (after.start_t, after.end_t, after.end_reason)
    events = reported_catches(recovered)
    assert all(c in events for c in reported_catches(ordinary))
    assert sorted(c.t for c in events) == pytest.approx(sim.catch_times + [t + 30 for t in sim.catch_times], abs=.14)
    for options in ({"whole_recording": False}, {"recover_merged_flights": False}):
        assert analyze_detections(dets, RECOVERY, **options) == analyze_detections(dets, **options)


@pytest.mark.parametrize("drop_first", [True, False])
def test_recover_a_separate_attempt_without_changing_the_drop(drop_first):
    steady = simulate_cascade(n_throws=60, noise=.008, seed=2)
    slip = simulate_cascade(n_throws=60, noise=0, drop_at_throw=59, seed=90)
    first, second = (slip, steady) if drop_first else (steady, slip)
    dets = first.detections + [
        d.model_copy(update={"t": d.t + 30, "frame_idx": d.frame_idx + 900})
        for d in second.detections
    ]
    ordinary = analyze_detections(dets)
    recovered = analyze_detections(dets, RECOVERY)
    lost = 0 if drop_first else 1
    assert ordinary.runs[1 - lost].catches == 55
    assert recovered.runs[1 - lost].catches == 59
    assert recovered.runs[lost] == ordinary.runs[lost]
    assert len(recovered.drops) == 1 and recovered.drops == ordinary.drops
    assert recovered.arcs[:len(ordinary.arcs)] == ordinary.arcs
    events = reported_catches(recovered)
    assert all(c in events for c in reported_catches(ordinary))
    expected = first.catch_times + [t + 30 for t in second.catch_times]
    # One landing in the steady run still lacks sufficient evidence.
    expected.pop(9 + (len(first.catch_times) if drop_first else 0))
    assert sorted(c.t for c in events) == pytest.approx(expected, abs=.14)


def test_continuous_detections_across_a_run_break_do_not_isolate_a_drop():
    slip = simulate_cascade(n_throws=60, noise=0, drop_at_throw=59, seed=90)
    steady = simulate_cascade(n_throws=60, noise=.008, seed=2)
    dets = slip.detections + [
        Detection(t=i / 30, frame_idx=i, x=.15, y=.7)
        for i in range(slip.detections[-1].frame_idx + 1, 900 + steady.detections[0].frame_idx)
    ] + [
        d.model_copy(update={"t": d.t + 30, "frame_idx": d.frame_idx + 900})
        for d in steady.detections
    ]
    ordinary = analyze_detections(dets)
    assert len(ordinary.drops) == 1 and len(ordinary.runs) == 2
    assert analyze_detections(dets, RECOVERY) == ordinary


@pytest.mark.parametrize("substitute", ["hold", "offset_throw", "visible_drop"])
def test_recovery_in_a_split_run_rejects_nearby_motion_at_a_missed_catch(substitute):
    sim = simulate_cascade(n_throws=60, noise=.008, seed=0)
    target = 2
    t = sim.catch_times[target]
    assert any(abs(c.t - t) < .14 for c in reported_catches(analyze_detections(sim.detections, RECOVERY)))

    # Remove this ball's next throw. A stationary pair near the catch or a
    # different ball rising beside it must not stand in for the lost prop.
    flight = scheduled_flight(sim.params, target, sim.throw_times[target], caught=False)
    start = sim.throw_times[target + sim.params.n_balls]
    dets = []
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if ball == flight.ball_id and start <= d.t <= start + flight.dur:
            if substitute != "offset_throw":
                continue
            d = d.model_copy(update={"x": d.x + .06})
        dets.append(d)
    if substitute == "hold":
        for dt in (5 / 30, 6 / 30):
            dets.append(Detection(t=t + dt, frame_idx=round((t + dt) * 30),
                                  x=flight.x1 + .021, y=sim.params.hand_y - .018))
    if substitute == "visible_drop":
        for i in range(1, 6):
            time = t + i / 30
            x, y = flight.pos(time, sim.params)
            dets.append(Detection(t=time, frame_idx=round(time * 30), x=x, y=y))
    dets.sort(key=lambda d: d.t)
    result = analyze_detections(dets, RECOVERY)
    assert len(result.runs) == 2
    assert all(abs(c.t - t) > .14 for c in reported_catches(result))
    if substitute == "visible_drop":
        assert result.drops
        assert result == analyze_detections(dets)


def test_restart_needs_one_unambiguous_rethrow_per_landing():
    def flight(ident, start, x):
        return Arc(id=ident, t_start=start, t_end=start + .46, ay=2, by=-.96, cy=.62,
                   bx=0, cx=x, n_points=16, rmse=.001)

    def point(arc, t):
        return Detection(frame_idx=round(100 * t), t=t, x=arc.x_at(t), y=arc.y_at(t))

    left, right = flight(1, 11., .485), flight(2, 11.17, .515)
    rethrow = flight(0, 11.7, .5)
    dets = [point(a, a.t_start + .03 * i) for a in (left, right) for i in range(16)]
    dets.extend(point(rethrow, t) for t in (11.71, 11.74, 11.77, 11.79))

    def recover(proposals, extra=(), existing=()):
        arcs = [rethrow, *existing]
        run = Run(start_t=10, end_t=14, catches=13, throws=13, period_s=.3,
                  arc_ids=[a.id for a in arcs])
        return recover_relinked_flights(
            arcs, proposals, sorted([*dets, *extra], key=lambda d: d.t), .62, run, RECOVERY,
            (2., .5048, 0., .48), require_rethrow=True,
        )[len(arcs):]

    assert recover([left])
    assert recover([right])
    assert not recover([left, right])
    assert not recover([right], existing=[left])

    # A spare can be present long enough for static filtering to remove it.
    held = [Detection(frame_idx=i, t=i / 100, x=.515, y=.65) for i in range(980, 1149, 3)]
    assert not recover([left], extra=held)
    # Evidence of a continuing fall can straddle the next beat at 11.78.
    fall = [point(left, t) for t in (11.77, 11.80)]
    assert not recover([left], extra=fall)


@pytest.mark.parametrize("options", [{"whole_recording": False}, {"recover_merged_flights": False}])
def test_relinking_skips_rolling_windows_and_calibration(options):
    dets = simulate_cascade(n_throws=60, noise=.008, seed=2).detections
    assert analyze_detections(dets, RECOVERY, **options) == analyze_detections(dets, **options)


def test_relinking_does_not_credit_a_miss_hidden_below_the_hand():
    sim = simulate_cascade(
        n_throws=24, fps=15, frame_count=211, seed=3, drop_at_throw=13,
        include_held=True, continue_after_drop=True, noise=.008,
    )
    dets = [d for d in sim.detections if d.t < sim.missed_catch_t or d.y <= sim.params.hand_y]
    result = analyze_detections(dets, RECOVERY)
    assert result.meta["noisy_flights_recovered"] == 1
    assert all(abs(c.t - sim.missed_catch_t) > .14 for c in reported_catches(result))


def test_recovery_needs_distinct_support_and_a_credible_reception():
    trial = Arc(id=1, t_start=1.5, t_end=2.48, ay=1., by=-1., cy=.6,
                bx=0., cx=.5, n_points=50, rmse=0.)
    run = Run(start_t=0., end_t=10., catches=16, throws=16, period_s=.45)
    other = trial.model_copy(update={"id": 0, "cx": .2})

    def point(t, x=.5, y=.6):
        return Detection(t=t, frame_idx=round(t * 100), x=x, y=y)

    path = [point(i / 100, y=trial.y_at(i / 100)) for i in range(150, 249, 2)]
    hold = [point(2.57), point(2.63)]

    def accepted(after, existing=other, flight=path):
        return recover_relinked_flights(
            [existing], [trial], flight + after, .6, run, RECOVERY, (1., .35, 0., 1.),
        )[1:]

    assert accepted(hold) == [trial]
    assert not accepted(hold[:1] * 2)
    assert not accepted([point(2.57, .43), point(2.63, .57)])
    assert not accepted(hold + [point(t, y=trial.y_at(t)) for t in (2.56, 2.60)])
    assert not accepted(hold, existing=other.model_copy(update={"cx": .545}))
    assert not accepted(hold, flight=path[:20])
    assert not accepted(hold, flight=path[15:35])
    assert not accepted(hold, flight=path[:10] + path[-10:])

    # A higher-ranked proposal with no independent evidence must not block
    # the supported fit that follows it.
    displaced = trial.model_copy(update={"cx": .3, "bx": .4, "n_points": 51})
    assert recover_relinked_flights(
        [other], [displaced, trial], path + hold, .6, run, RECOVERY, (1., .35, 0., 1.),
    ) == [other, trial]


def test_replay_announces_experimental_recovery(tmp_path):
    from juggletrack.cli import app

    dets = simulate_cascade(n_throws=60, noise=.008, seed=2).detections
    video, source, out = tmp_path / "take.mp4", tmp_path / "dets.jsonl", tmp_path / "result"
    write_test_video(video, n_frames=max(d.frame_idx for d in dets) + 1, size=(64, 48))
    save_detections_jsonl(dets, source)
    result = CliRunner().invoke(app, [
        "analyze", str(video), "--detections", str(source), "--recover-noisy-flights",
        "--no-overlay", "--out", str(out),
    ])
    assert result.exit_code == 0, result.output
    assert "Experimental recovery added 5 catches" in result.stderr
    session = SessionResult.model_validate_json((out / "analysis.json").read_bytes())
    assert session.runs[0].catches == 60


def _separate_throws(*, hold_confidence=0.85, miss=None, terminal=False):
    """Two short throws in the same direction, with longer flights around them."""
    points = []
    hand = 0.622

    def point(t, x, y, confidence=0.85):
        points.append(Detection(t=t, frame_idx=round(120 * t), x=x, y=y,
                                w=0.015, h=0.02, confidence=confidence))

    def toss(start, duration, x, velocity, top, ay):
        for i in range(13):
            dt = duration * i / 12
            point(start + dt, x + velocity * dt, top + ay * (dt - duration / 2) ** 2)

    surrounding = [(0., .18, .30), (.67, .84, -.29), (2.05, .81, -.28),
                   (2.98, .17, .30), (3.64, .83, -.30), (4.30, .17, .30)]
    for start, x, vx in (surrounding[:3] if terminal else surrounding):
        toss(start, .64, x, vx, hand - .8 * .32 ** 2, .8)

    # Extrapolated positions nearly coincide in the gap. Each flight has
    # its own measured top. Their combined fit has ay below the gravity floor.
    for i, start in enumerate((1.36, 2.037)):
        x = .39 + .14 * (start - 1.36)
        toss(start, .48, x, .14, .546, .62)
        apex = start + .24
        landing = apex + ((hand - .546) / .62) ** .5
        if hold_confidence is not None:
            for delay in (.195, .23):
                point(landing + delay, x + .14 * (landing - start) + .025,
                      hand + .017, hold_confidence)
        if miss == i:
            # A different prop near the hand cannot cancel a visible fall.
            for delay in (.16, .20, .24):
                t = landing + delay
                point(t, x + .14 * (t - start), .546 + .62 * (t - apex) ** 2)
    return sorted(points, key=lambda d: d.t)


@pytest.mark.parametrize("motion", [True, False])
def test_recover_two_throws_mistaken_for_a_single_flat_flight(motion):
    dets = _separate_throws()
    cfg = AnalyzeConfig(estimate_contact_times=motion)
    base = analyze_detections(dets, cfg)
    result = analyze_detections(dets, cfg.model_copy(update={"recover_noisy_flights": True}))
    assert base.runs[0].catches == 6
    assert any(2 * a.ay < cfg.g_range[0] for a in base.arcs)
    assert result.hand_line_y == base.hand_line_y
    assert len(result.runs) == 1 and not result.drops
    assert result.runs[0].catches == 8
    assert result.meta["noisy_flights_recovered"] == 2
    before, after = reported_catches(base), reported_catches(result)
    assert all(c in after for c in before)
    old_ids = {c.arc_id for c in before}
    assert [a for a in result.arcs if a.id in old_ids] == [a for a in base.arcs if a.id in old_ids]
    assert [a.apex_t() for a in result.arcs if a.id not in old_ids] == pytest.approx([1.60, 2.277])


@pytest.mark.parametrize("options", [
    {"hold_confidence": None}, {"hold_confidence": 0.0},
    {"miss": 0}, {"miss": 1}, {"miss": 1, "terminal": True},
])
def test_flat_flight_requires_evidence_at_both_receptions(options):
    dets = _separate_throws(**options)
    assert analyze_detections(dets, RECOVERY) == analyze_detections(dets)


@pytest.mark.parametrize("options", [{"whole_recording": False}, {"recover_merged_flights": False}])
def test_no_stitch_review_for_streaming_or_calibration(options):
    dets = _separate_throws()
    assert analyze_detections(dets, RECOVERY, **options) == analyze_detections(dets, **options)


@pytest.mark.parametrize("phase", range(4))
def test_sparse_cascade_replaces_only_spliced_paths_and_keeps_supported_catches(phase):
    sim = simulate_cascade(n_throws=60)
    rows = [d for d in sim.detections if d.frame_idx % 4 == phase]
    ordinary = analyze_detections(rows)
    before = reported_catches(ordinary)
    assert len(before) == (7 if phase == 0 else 16)
    retry = analyze_detections(rows, RECOVERY)
    after = reported_catches(retry)
    assert len(retry.runs) == 1 and not retry.drops
    arcs = {a.id: a for a in retry.arcs}
    if phase == 0:
        assert ordinary.hand_line_y < .42
        assert retry.hand_line_y == pytest.approx(sim.params.hand_y)
        assert retry.meta["sparse_flights_recovered"] == 57
    else:
        assert all(arcs[a.id] == a for a in ordinary.arcs)
        assert all(c in after for c in before)
    # The last three balls cannot corroborate their own landings.
    # Existing catches on those flights can stay, with their old clock.
    expected = set(range(57))
    if phase:
        expected.update(i for i, t in enumerate(sim.catch_times) if any(abs(c.t - t) < .14 for c in before))
    assert len(after) == len(expected)
    for i, event in zip(sorted(expected), after, strict=True):
        assert event.t == pytest.approx(sim.catch_times[i], abs=.14)
        if phase and event in before:
            continue
        a = arcs[event.arc_id]
        flight = scheduled_flight(sim.params, i, sim.throw_times[i], caught=True)
        for t in (a.t_start, a.apex_t(), a.t_end):
            assert (a.x_at(t), a.y_at(t)) == pytest.approx(flight.pos(t, sim.params))


def test_sparse_crossings_with_jitter_keep_the_original_contact_times():
    sim = simulate_cascade(n_throws=60, noise=.002, seed=218)
    rows = [d for d in sim.detections if d.frame_idx % 4 == 3]
    before = reported_catches(analyze_detections(rows))
    retry = analyze_detections(rows, RECOVERY)
    after = reported_catches(retry)
    assert len(after) > len(before)
    assert all(c in after for c in before)
    assert [c.t for c in after] == pytest.approx(sim.catch_times[:len(after)], abs=.14)


def test_sparse_retry_recovers_the_prefix_before_an_uncertain_exchange():
    sim = simulate_cascade(n_throws=60, noise=.0005, seed=2973)
    rows = [d for d in sim.detections if d.frame_idx % 4 == 0]
    ordinary = analyze_detections(rows)
    retry = analyze_detections(rows, RECOVERY)
    assert len(reported_catches(ordinary)) == 7
    assert retry.drops == ordinary.drops
    assert len(retry.runs) == 1
    reports = reported_catches(retry)
    # The 49th descent extends beyond the repeated support on both legs.
    # Keep the earlier rethrows and stop before the uncertain landing.
    assert len(reports) == 48
    arcs = {a.id: a for a in retry.arcs}
    for i, event in enumerate(reports):
        assert event.t == pytest.approx(sim.catch_times[i], abs=.14)
        arc = arcs[event.arc_id]
        flight = scheduled_flight(sim.params, i, sim.throw_times[i], caught=True)
        for t in (arc.t_start, arc.apex_t(), arc.t_end):
            assert (arc.x_at(t), arc.y_at(t)) == pytest.approx(flight.pos(t, sim.params), abs=.002)


@pytest.mark.parametrize("case", ["slip", "raised", "inside", "spare", "stray", "pause", "cut"])
def test_sparse_retry_leaves_uncertain_cascades_alone(case):
    sim = simulate_cascade(n_throws=60)
    rows = [d for d in sim.detections if d.frame_idx % 4 == 0]
    if case in ("slip", "raised", "inside"):
        # The sixth throw falls just below the hand. A spare takes its
        # place on schedule, so a matching rethrow alone is insufficient.
        flight = scheduled_flight(sim.params, 5, sim.throw_times[5], caught=False)
        x, y = flight.pos(116 / 30, sim.params)
        assert y > sim.params.hand_y
        if case in ("raised", "inside"):
            # A faster launch reaches a higher receiving hand. The
            # fall goes past it sideways before reaching normal depth.
            for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
                if ball == 3 and flight.t0 <= d.t <= sim.catch_times[5]:
                    d.y -= .04 * (d.t - flight.t0)
            y -= .04 * (116 / 30 - flight.t0)
            assert y < sim.params.hand_y
            if case == "inside":
                # The ball deflects inwards as it slips. Its last box
                # is still within the ordinary lateral reach.
                x += .01
                assert x > sim.params.hand_x(0)
        rows.append(Detection(frame_idx=116, t=116 / 30, x=x, y=y))
    elif case == "spare":
        # Another prop of equal box area takes over after the sixth throw.
        rows = []
        for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
            if d.frame_idx % 4:
                continue
            w, h = .024, .024
            if ball == 3:
                w, h = (.012, .048) if d.t < sim.throw_times[8] else (.048, .012)
            rows.append(d.model_copy(update={"w": w, "h": h}))
    elif case == "stray":
        d = rows[len(rows) // 2]
        rows.append(Detection(frame_idx=d.frame_idx, t=d.t, x=.8, y=.8))
    elif case == "pause":
        rows = [d for d in rows if not 12 < d.t < 13]
    else:
        rows = [d for d in rows if d.t < sim.catch_times[35] - .15]
    assert analyze_detections(rows, RECOVERY) == analyze_detections(rows)


def test_sparse_retry_requires_an_opted_in_whole_recording(tmp_path):
    from juggletrack.cli import app

    sim = simulate_cascade(n_throws=60)
    rows = [d for d in sim.detections if d.frame_idx % 4 == 0]
    for mode in ({"whole_recording": False}, {"recover_merged_flights": False}):
        assert analyze_detections(rows, RECOVERY, **mode) == analyze_detections(rows, **mode)

    video, stream, out = tmp_path / "run.mp4", tmp_path / "run.jsonl", tmp_path / "retry"
    write_test_video(video, n_frames=30 * 30, size=(64, 48))
    save_detections_jsonl(sim.detections, stream)
    result = CliRunner().invoke(app, [
        "analyze", str(video), "--detections", str(stream), "--stride", "4",
        "--recover-noisy-flights", "--no-overlay", "--out", str(out),
    ])
    assert result.exit_code == 0, result.output
    assert "replaced mixed paths" in result.output
    replay = SessionResult.model_validate_json((out / "analysis.json").read_bytes())
    assert [r.catches for r in replay.runs] == [57]


def _after_setup(sim, stride=3, phase=0):
    setup = [Detection(frame_idx=i, t=i / 30, x=.5, y=.35) for i in range(phase, 90, stride)]
    moving = [d.model_copy(update={"frame_idx": d.frame_idx + 120, "t": d.t + 4})
              for d in sim.detections if d.frame_idx % stride == phase]
    return setup, moving


def test_parked_apex_retry_only_counts_rethrown_balls(tmp_path):
    from juggletrack.cli import app

    setup, moving = _after_setup(simulate_cascade(n_throws=60))
    clean = analyze_detections(moving)
    assert clean.runs[0].catches == 60
    rows = setup + moving
    assert not analyze_detections(rows).arcs
    assert not analyze_detections(rows, RECOVERY, whole_recording=False).arcs
    assert not analyze_detections(rows, RECOVERY, recover_merged_flights=False).arcs

    video, stream, out = tmp_path / "setup.mp4", tmp_path / "setup.jsonl", tmp_path / "retry"
    write_test_video(video, n_frames=34 * 30, size=(64, 48))
    save_detections_jsonl(rows, stream)
    result = CliRunner().invoke(app, [
        "analyze", str(video), "--detections", str(stream), "--out", str(out),
        "--recover-noisy-flights", "--no-overlay",
    ])
    assert result.exit_code == 0, result.output
    assert "matching rethrow" in result.output
    replay = SessionResult.model_validate_json((out / "analysis.json").read_bytes())
    assert [r.catches for r in replay.runs] == [57]
    assert replay.meta["parked_flights_recovered"] == 57
    assert not replay.drops
    assert [c.t for c in reported_catches(replay)] == pytest.approx(
        [c.t for c in reported_catches(clean)[:57]], abs=1e-9,
    )
    # Replace every masked observation with a stationary impostor.
    # Neither the fits nor the timing pass may use it.
    swapped = [d.model_copy(update={"x": .5, "y": .35})
               if .48 <= d.x < .51 and .33 <= d.y < .36 else d for d in rows]
    retry = analyze_detections(swapped[::-1], RECOVERY)
    assert retry.arcs == replay.arcs and retry.catches == replay.catches
    assert all(a.n_points < b.n_points for a, b in zip(retry.arcs, clean.arcs[:57], strict=True))


@pytest.mark.parametrize("phase", range(4))
def test_sparse_parked_apex_needs_a_rethrow_for_each_recovered_catch(phase):
    sim = simulate_cascade(n_throws=60)
    setup, moving = _after_setup(sim, stride=4, phase=phase)
    rows = setup + moving
    assert not analyze_detections(rows).arcs
    retry = analyze_detections(rows, RECOVERY)
    assert [r.catches for r in retry.runs] == [57]
    assert not retry.drops
    arcs = {a.id: a for a in retry.arcs}
    events = reported_catches(retry)
    assert [c.t for c in events] == pytest.approx([4 + t for t in sim.catch_times[:57]], abs=.14)
    for i, event in enumerate(events):
        a = arcs[event.arc_id]
        flight = scheduled_flight(sim.params, i, sim.throw_times[i], caught=True)
        for t in (a.t_start, a.apex_t(), a.t_end):
            assert (a.x_at(t), a.y_at(t)) == pytest.approx(flight.pos(t - 4, sim.params))

    # A stray observation outside the masked spot vetoes the entire retry.
    d = moving[len(moving) // 2]
    extra = Detection(frame_idx=d.frame_idx, t=d.t, x=.8, y=.8)
    assert not reported_catches(analyze_detections([*rows, extra], RECOVERY))


@pytest.mark.parametrize("lower_launches", [(), (3,), (14,), (6, 14)])
def test_sparse_retry_stops_at_a_visible_miss_even_if_a_spare_is_thrown(lower_launches):
    sim = simulate_cascade(n_throws=20)
    setup, moving = _after_setup(sim, stride=4)
    # A separate, deeper throw must not legitimize a miss, even when
    # that throw happens later or comes from the receiving hand.
    ids = [ball for d, ball in zip(sim.detections, sim.ball_ids, strict=True)
           if d.frame_idx % 4 == 0]
    for j in lower_launches:
        start = 4 + sim.throw_times[j]
        for k, (d, ball) in enumerate(zip(moving, ids, strict=True)):
            if ball == j % 3 + 1 and start <= d.t <= start + sim.params.flight_s:
                dt = d.t - start - sim.params.flight_s / 2
                moving[k] = d.model_copy(update={"y": d.y + .13 * dt ** 2})

    # A same-size replacement follows the schedule, but the sixth ball
    # is still descending below its usual hand height on the next frame.
    flight = scheduled_flight(sim.params, 5, sim.throw_times[5], caught=False)
    frame = 116
    x, y = flight.pos(frame / 30, sim.params)
    assert sim.params.hand_y < y < sim.params.hand_y + RECOVERY.resid_tol
    extra = Detection(frame_idx=frame + 120, t=frame / 30 + 4, x=x, y=y)
    retry = analyze_detections(sorted([*setup, *moving, extra], key=lambda d: d.t), RECOVERY)
    assert [c.t for c in reported_catches(retry)] == pytest.approx(
        [4 + t for t in sim.catch_times[:5]], abs=.14,
    )


def test_two_lower_launches_do_not_hide_an_earlier_miss():
    sim = simulate_cascade(n_throws=24)
    setup, moving = _after_setup(sim, stride=4)

    def sample(i, frame):
        flight = scheduled_flight(sim.params, i, sim.throw_times[i], caught=i != 5)
        x, y = flight.pos(frame / 30, sim.params)
        return Detection(frame_idx=frame + 120, t=frame / 30 + 4, x=x, y=y)

    # Two later balls start one sampled frame earlier, from lower down.
    # Their longer ascents cannot validate the sixth ball's long descent.
    rows = [*setup, *moving, sample(12, 176), sample(20, 284)]
    clean = analyze_detections(sorted(rows, key=lambda d: d.t), RECOVERY)
    assert len(reported_catches(clean)) == 21
    rows.append(sample(5, 116))
    retry = analyze_detections(sorted(rows, key=lambda d: d.t), RECOVERY)
    assert [c.t for c in reported_catches(retry)] == pytest.approx(
        [4 + t for t in sim.catch_times[:5]], abs=.14,
    )


@pytest.mark.parametrize(("stride", "phase", "n"), [(3, 0, 8), (4, 1, 20)])
def test_parked_apex_does_not_count_a_final_miss_cut_just_below_the_hand(stride, phase, n):
    sim = simulate_cascade(n_throws=n, drop_at_throw=n - 1)
    setup, moving = _after_setup(sim, stride, phase)
    # The final ball is still falling. End before it reaches the floor.
    rows = setup + [d for d in moving if d.t <= 4 + sim.missed_catch_t + .09]
    events = reported_catches(analyze_detections(rows, RECOVERY))
    assert events
    assert all(c.t < 4 + sim.missed_catch_t - .14 for c in events)


@pytest.mark.parametrize("stride", [3, 4])
def test_parked_apex_stops_before_a_different_prop_replaces_the_ball(stride):
    sim = simulate_cascade(n_throws=20)
    setup, moving = _after_setup(sim, stride)
    assert analyze_detections(setup + moving, RECOVERY).runs[0].catches == 17
    # The eighth catch would need a rethrow of the same prop on throw 11.
    ids = [ball for d, ball in zip(sim.detections, sim.ball_ids, strict=True)
           if d.frame_idx % stride == 0]
    rows = setup.copy()
    for d, ball in zip(moving, ids, strict=True):
        side = .04 if ball == 2 and d.t >= 4 + sim.throw_times[10] else .012
        rows.append(d.model_copy(update={"w": side, "h": side}))
    retry = analyze_detections(rows, RECOVERY)
    assert [c.t for c in reported_catches(retry)] == pytest.approx([t + 4 for t in sim.catch_times[:7]], abs=.14)


def test_recover_drop_when_later_holds_hide_the_fall_at_the_hand():
    slow = CascadeParams(period_s=1.5, dwell_s=.9, g=.25)
    sim = simulate_cascade(n_throws=24, params=slow, fps=10, drop_at_throw=9, noise=.004,
                           include_held=True, frame_count=237)
    ordinary = analyze_detections(sim.detections)
    assert not ordinary.drops
    before = reported_catches(ordinary)
    miss, = [c for c in before if abs(c.t - sim.missed_catch_t) < .14]

    result = analyze_detections(sim.detections, RECOVERY)
    drop, = result.drops
    assert drop.arc_id == miss.arc_id
    assert drop.t == miss.crossing_t
    assert result.runs[0].end_reason == "drop"
    assert reported_catches(result) == [c for c in before if c != miss]
    assert [a for a in result.arcs if a.id != miss.arc_id] == [
        a for a in ordinary.arcs if a.id != miss.arc_id
    ]
    impact = next(a.missed_fall_t for a in result.arcs if a.id == miss.arc_id)
    assert impact == pytest.approx(sim.drop_t, abs=.1)
    assert analyze_detections(sim.detections, RECOVERY, whole_recording=False) == (
        analyze_detections(sim.detections, whole_recording=False)
    )


def _hidden_last_fall():
    """After a flat flight, the last throw falls past the hand at 5.64 and bounces.

    Balls parked on that path later hide the fall at the hand.
    """
    top, floor, ay = .622 - .8 * .32 ** 2, .9, .8
    apex_t = 5.32
    impact_t = apex_t + ((floor - top) / ay) ** .5
    rebound = .8 * ay * (impact_t - apex_t)

    def fall(t):
        if t <= impact_t:
            return .80 - .14 * (t - 5), top + ay * (t - apex_t) ** 2
        up = t - impact_t
        return .80 - .14 * (impact_t - 5) + .05 * up, floor - rebound * up + ay * up ** 2

    points = [(t, *fall(t)) for t in (5 + i / 20 for i in range(31))]
    parked = [fall(apex_t + .32 + .03 * i) for i in range(1, 7)]
    points += [(7.5 + i / 20, x, y) for i in range(60) for x, y in parked]
    return sorted(_separate_throws() + [
        Detection(frame_idx=round(120 * t), t=t, x=x, y=y, w=.015, h=.02, confidence=.85)
        for t, x, y in points
    ], key=lambda d: d.t)


@pytest.mark.parametrize("motion", [True, False])
def test_hidden_drop_is_found_after_a_flat_flight_is_split(motion):
    dets, cfg = _hidden_last_fall(), AnalyzeConfig(estimate_contact_times=motion)
    ordinary = analyze_detections(dets, cfg)
    assert ordinary.runs[0].catches == 7 and not ordinary.drops

    result = analyze_detections(dets, cfg.model_copy(update={"recover_noisy_flights": True}))
    assert result.meta["noisy_flights_recovered"] == 2
    assert [d.t for d in result.drops] == pytest.approx([5.64], abs=.02)
    assert result.runs[0].catches == 8 and result.runs[0].end_reason == "drop"
    kept = [c for c in reported_catches(ordinary) if c.arc_id != result.drops[0].arc_id]
    assert len(kept) == 6 and all(c in reported_catches(result) for c in kept)


def test_replay_announces_a_catch_changed_to_a_drop(tmp_path, monkeypatch):
    from juggletrack.cli import app
    from juggletrack.pipeline import floor, low_catches

    dets = _hidden_last_fall()
    video, source = tmp_path / "take.mp4", tmp_path / "dets.jsonl"
    write_test_video(video, n_frames=dets[-1].frame_idx + 1, size=(64, 48), fps=120)
    save_detections_jsonl(dets, source)

    def analyze(name, *options):
        result = CliRunner().invoke(app, [
            "analyze", str(video), "--detections", str(source), "--no-overlay",
            "--out", str(tmp_path / name), *options,
        ])
        assert result.exit_code == 0, result.output
        return result

    line = "Experimental recovery changed one catch to a drop"
    assert line not in analyze("ordinary").output
    revised = analyze("revised", "--recover-noisy-flights")
    assert "added 2 catches" in revised.stderr and line in revised.stderr
    assert "1 drop seen" in revised.stdout

    # A save confirmed in the picture takes the drop back.
    monkeypatch.setattr(low_catches, "_verify", lambda *_, **__: dets[-1].t)
    saved = analyze("saved", "--recover-noisy-flights", "--recover-low-catches")
    assert "0 drops seen" in saved.stdout and line not in saved.stderr

    # Another drop, seen by the floor check, does not bring the line back.
    other = analyze_detections(dets).runs[0].arc_ids[1]
    monkeypatch.setattr(floor, "_trace", lambda *_, **__: {other: 5.})
    floored = analyze("floored", "--recover-noisy-flights", "--recover-low-catches", "--check-floor-y", ".95")
    assert "1 drop seen" in floored.stdout and line not in floored.stderr


@pytest.mark.parametrize("case", [
    "continuous", "missing", "larger_spare", "same_area", "visible_save", "inward_save", "cut",
])
def test_parked_fall_needs_one_unambiguous_path_from_hand_to_bounce(case):
    slow = CascadeParams(period_s=1.5, dwell_s=.9, g=.25)
    sim = simulate_cascade(n_throws=24, params=slow, fps=10, drop_at_throw=9, noise=.001)
    rows = []
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        # Ball 1 reaches the hand at 17.6. A spare emerging below it
        # can look like a continuation of that flight.
        tail = ball == 1 and d.t > sim.missed_catch_t
        if tail and ((case == "missing" and d.frame_idx == 179)
                     or (case == "cut" and d.t > sim.drop_t)):
            continue
        w = h = .016
        if case == "larger_spare":
            # A missing size at the last incoming sample cannot be
            # allowed to hide the difference between the two balls.
            if d.frame_idx == 175:
                w = h = 0.
            if tail:
                w = h = .05
        if case == "same_area" and tail:
            w, h = 2 * w, h / 2
        rows.append(d.model_copy(update={"w": w, "h": h}))
    if case in ("visible_save", "inward_save"):
        # The caught ball comes back into view above the hand or by the body.
        x, y = (.412, .575) if case == "visible_save" else (.505, .605)
        rows.extend(Detection(frame_idx=f, t=f / 10, x=x, y=y, w=.016, h=.016)
                    for f in range(179, 186))
    rows.extend(Detection(frame_idx=f, t=f / 10, x=.409, y=.65, w=.016, h=.016)
                for f in range(200, 222))
    rows.sort(key=lambda d: d.t)
    ordinary = analyze_detections(rows)
    assert not ordinary.drops
    result = analyze_detections(rows, RECOVERY)
    if case == "continuous":
        assert [d.t for d in result.drops] == pytest.approx([sim.missed_catch_t], abs=.14)
    else:
        assert result == ordinary


def test_noisy_recovery_completes_an_unreported_truncated_descent():
    sim = simulate_cascade(n_throws=60, noise=.006, seed=3)
    before = analyze_detections(sim.detections)
    after = analyze_detections(sim.detections, RECOVERY)

    original = reported_catches(before)
    recovered = reported_catches(after)
    assert len(original) == 59
    assert len(recovered) == 60
    assert after.meta["noisy_flights_recovered"] == 1
    assert all(c in recovered for c in original)
    added, = [c for c in recovered if c not in original]
    assert added.t == pytest.approx(sim.catch_times[32], abs=.05)
    assert before.drops == after.drops == []
    old_run, = before.runs
    new_run, = after.runs
    assert (old_run.start_t, old_run.end_t, old_run.end_reason, old_run.throws, old_run.arc_ids) == (
        new_run.start_t, new_run.end_t, new_run.end_reason, new_run.throws, new_run.arc_ids,
    )
    for old, new in zip(before.arcs, after.arcs, strict=True):
        assert old.id == new.id
        if old.id == added.arc_id:
            assert old.t_end < new.t_end
        else:
            assert old == new


@pytest.mark.parametrize("substitute", ["hidden", "shifted", "visible"])
def test_noisy_recovery_requires_the_rethrow_after_a_truncated_descent(substitute):
    sim = simulate_cascade(n_throws=60, noise=.006, seed=3)
    target = 32
    t = sim.catch_times[target]
    flight = scheduled_flight(sim.params, target, sim.throw_times[target], caught=False)
    rethrow = sim.throw_times[target + sim.params.n_balls]
    detections = []
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if ball == flight.ball_id and rethrow <= d.t <= rethrow + flight.dur:
            if substitute != "shifted":
                continue
            d = d.model_copy(update={"x": d.x + .06})
        detections.append(d)
    if substitute == "visible":
        for i in range(1, 7):
            time = t + i / 30
            x, y = flight.pos(time, sim.params)
            detections.append(Detection(t=time, frame_idx=round(time * 30), x=x, y=y))
    detections.sort(key=lambda d: d.t)

    result = analyze_detections(detections, RECOVERY)
    assert all(abs(c.t - t) > .14 for c in reported_catches(result))
    if substitute == "visible":
        assert result.drops


def test_noisy_recovery_abstains_when_truncated_flights_share_a_rethrow(monkeypatch):
    from juggletrack.arcs import recover

    original = recover._relink

    def shared_witness(*args, **kwargs):
        accepted, launches = original(*args, **kwargs)
        return accepted, {0} if launches else launches

    sim = simulate_cascade(n_throws=60, noise=.006, seed=1)
    assert len(reported_catches(analyze_detections(sim.detections, RECOVERY))) == 60
    monkeypatch.setattr(recover, "_relink", shared_witness)
    result = analyze_detections(sim.detections, RECOVERY)
    assert len(reported_catches(result)) == 58
    assert all(abs(c.t - sim.catch_times[i]) > .14 for i in (8, 46) for c in reported_catches(result))


@pytest.mark.parametrize("motion", [True, False])
def test_split_descent_keeps_the_apex_spanning_catch(motion):
    sim = simulate_cascade(n_throws=60, noise=.008, seed=31092)
    cfg = AnalyzeConfig(estimate_contact_times=motion)
    ordinary = analyze_detections(sim.detections, cfg)
    result = analyze_detections(sim.detections, cfg.model_copy(update={"recover_noisy_flights": True}))
    # The shorter fit only sees the descent. Two other legitimate
    # landings were missing from the original count of 59.
    landing = sim.catch_times[43]
    original = reported_catches(ordinary)
    first, second = [c for c in original if abs(c.t - landing) < .1]
    by_id = {a.id: a for a in ordinary.arcs}
    assert by_id[first.arc_id].apex_t() > by_id[first.arc_id].t_start
    assert by_id[second.arc_id].apex_t() < by_id[second.arc_id].t_start
    assert ordinary.runs[0].catches == 59
    assert result.runs[0].catches == 60
    assert result.meta["noisy_flights_recovered"] == 2
    assert result.meta["split_descents_removed"] == 1
    assert ordinary.drops == result.drops == []
    reports = reported_catches(result)
    assert [c for c in original if c not in reports] == [second]
    assert [c.t for c in reports] == pytest.approx(sim.catch_times, abs=.05)
    assert by_id[first.arc_id] in result.arcs
    assert reported_catches(SessionResult.model_validate_json(result.model_dump_json())) == reports


def test_split_descent_checks_for_a_second_ball_before_clustering():
    sim = simulate_cascade(n_throws=60, noise=.008, seed=31092)
    flight = scheduled_flight(sim.params, 43, sim.throw_times[43], caught=True)
    # Another ball follows 10 ms later, so closely that clustering
    # combines their boxes. Keep both reports when the paths overlap.
    extra = []
    for d, ball in zip(sim.detections, sim.ball_ids, strict=True):
        if ball == flight.ball_id and 615 <= d.frame_idx <= 628:
            x, y = flight.pos(d.t, sim.params)
            u, v = flight.pos(d.t - .01, sim.params)
            extra.append(d.model_copy(update={"x": d.x + u - x + .004, "y": d.y + v - y, "confidence": .1}))
    assert len(extra) == 14
    dets = sorted(sim.detections + extra, key=lambda d: d.frame_idx)
    result = analyze_detections(dets, RECOVERY)
    assert result.meta["n_detections_clustered"] == len(sim.detections)
    assert len([c for c in reported_catches(result) if abs(c.t - sim.catch_times[43]) < .1]) == 2
    assert "split_descents_removed" not in result.meta


def test_split_descent_counts_once_in_each_attempt_after_a_pause():
    dets = simulate_cascade(n_throws=60, noise=.008, seed=31092).detections
    repeat = [d.model_copy(update={"t": d.t + 32, "frame_idx": d.frame_idx + 960}) for d in dets]
    result = analyze_detections(dets + repeat, RECOVERY)
    assert [r.catches for r in result.runs] == [60, 60]
    assert result.meta["split_descents_removed"] == 2
    assert not result.drops
