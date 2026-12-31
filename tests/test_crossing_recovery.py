"""A hand lift can follow a parabola, but a cascade also crosses between hands."""
import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from typer.testing import CliRunner

from juggletrack.analyze import AnalyzeConfig, analyze_detections
from juggletrack.arcs import extract, recover
from juggletrack.arcs.recover import _lift_after_landing
from juggletrack.events.catches import reported_catches
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.sim import CascadeParams, scheduled_flight, simulate_cascade
from juggletrack.types import Arc, Detection, SessionResult
from tests.helpers import write_test_video

RECOVERY = AnalyzeConfig(recover_noisy_flights=True)


def _raised_carries(seed, miss=None):
    """Issue #52. Sample at 30 fps before slowing playback to one fifth speed."""
    p = CascadeParams(period_s=.4, dwell_s=.5, g=3.3, hand_y=.7)
    sim = simulate_cascade(n_throws=30, params=p, include_held=True, drop_at_throw=miss)
    lift = CubicSpline(np.linspace(0, p.dwell_s, 5), [.7, .73, .62, .73, .7],
                       bc_type=((1, p.v0), (1, -p.v0)))
    rng = np.random.default_rng(seed)
    points = []
    for d, ball in zip(sim.detections, sim.ball_ids):
        if miss is not None and ball == miss % 3 + 1 and d.t > sim.missed_catch_t:
            continue  # the missed ball disappears at hand height
        y = d.y
        for i, start in enumerate(sim.throw_times):
            landing = start + p.flight_s
            if i != miss and ball == i % 3 + 1 and landing < d.t < landing + p.dwell_s:
                y = float(lift(d.t - landing))
                break
        dx, dy = rng.normal(0, .006, 2)
        points.append(d.model_copy(update={"t": 5 * d.t, "x": d.x + dx, "y": y + dy}))
    return sim, points


@pytest.fixture
def median_vote(monkeypatch):
    """Take the median of all fits as their gravity, as when the recovery was written.
    The vote that ships finds these throws itself, so the recovery has nothing to do."""
    def median(ays, band=None):
        return float(np.median(ays))
    monkeypatch.setattr(extract, "_shared_gravity", median)
    monkeypatch.setattr(recover, "_shared_gravity", median)


def _matched_throws(session, sim):
    """Count the throws reported once, on time and on their path, and the other reports."""
    seen, other = set(), 0
    arcs = {a.id: a for a in session.arcs}
    for c in reported_catches(session):
        i = min(range(30), key=lambda j: abs(c.t / 5 - sim.catch_times[j]))
        # A lift can end on the beat of the *next* catch. Check the
        # incoming path rather than counting a timing coincidence.
        flight = scheduled_flight(sim.params, i, sim.throw_times[i], caught=True)
        path = [flight.t0 + part * flight.dur for part in (.2, .4, .6, .8)]
        if i not in seen and abs(c.t / 5 - sim.catch_times[i]) <= .1 and all(
            (arcs[c.arc_id].x_at(5 * t), arcs[c.arc_id].y_at(5 * t))
            == pytest.approx(flight.pos(t, sim.params), abs=.04) for t in path
        ):
            seen.add(i)
        else:
            other += 1
    return len(seen), other


def _check_cascade(session, sim):
    assert len(session.runs) == 1 and not session.drops
    matched, other = _matched_throws(session, sim)
    assert matched >= 20 and not other


def test_hand_lifts_do_not_outvote_the_throws():
    """Issue #52. The lifts are as many as the throws, but agree on no gravity.
    The median of all fits matches 185 of these 360 throws, with 22 other reports."""
    takes = [_matched_throws(analyze_detections(points), sim)
             for sim, points in map(_raised_carries, range(12))]
    matched, other = np.sum(takes, axis=0)
    assert matched >= 240 and other <= 2


@pytest.mark.usefixtures("median_vote")
@pytest.mark.parametrize("seed", [1, 3])
def test_recover_crossing_throws_when_the_median_kept_only_lifts(seed):
    sim, points = _raised_carries(seed)
    ordinary = analyze_detections(points)
    assert "crossing_flights_recovered" not in ordinary.meta
    for kwargs in ({"whole_recording": False}, {"recover_merged_flights": False}):
        assert analyze_detections(points, RECOVERY, **kwargs) == analyze_detections(points, **kwargs)
    session = analyze_detections(points, RECOVERY)
    assert session.meta["crossing_flights_recovered"]
    _check_cascade(session, sim)


@pytest.mark.usefixtures("median_vote")
def test_moving_a_ball_near_the_hand_later_does_not_rescue_a_missing_catch():
    sim, points = _raised_carries(1, miss=14)
    frame = round(sim.missed_catch_t * 30)
    points.extend(
        Detection(frame_idx=i, t=i / 30 * 5, x=.59, y=.735 + .03 * np.sin(.6 * (i - frame)))
        for i in range(frame + 5, frame + 23)
    )
    assert analyze_detections(points, RECOVERY) == analyze_detections(points)


def test_lift_needs_continuity_from_the_incoming_ball():
    arc = Arc(id=0, t_start=0, t_end=1, ay=1., by=-1., cy=.7,
              bx=.2, cx=.4, n_points=30, rmse=.001)
    points = [Detection(frame_idx=i, t=i / 30, x=.6, y=y)
              for i, y in enumerate((.7, .72, .73, .69), 30)]

    def accepted(dets, owners):
        return _lift_after_landing(arc, 1., .7, .4, dets, owners, RECOVERY)

    assert accepted(points, [0, -1, -1, -1])
    assert not accepted(points, [0, -1, 1, 1])
    assert not accepted([points[0], *points[2:]], [0, -1, -1])
    assert not accepted(points, [-1, -1, -1, -1])
    spare = points[1].model_copy(update={"x": .65})
    assert not accepted([*points[:2], spare, *points[2:]], [0, -1, -1, -1, -1])


@pytest.mark.usefixtures("median_vote")
def test_replay_warns_when_the_experiment_replaces_lifts(tmp_path):
    from juggletrack.cli import app

    sim, points = _raised_carries(1)
    video, source, out = tmp_path / "take.mp4", tmp_path / "points.jsonl", tmp_path / "analysis"
    write_test_video(video, n_frames=max(d.frame_idx for d in points) + 1, size=(64, 48), fps=6)
    save_detections_jsonl(points, source)
    result = CliRunner().invoke(app, [
        "analyze", str(video), "--detections", str(source), "--recover-noisy-flights",
        "--no-overlay", "--out", str(out),
    ])
    assert result.exit_code == 0, result.output
    assert "throws across the body" in result.stderr
    session = SessionResult.model_validate_json((out / "analysis.json").read_bytes())
    assert session.meta["crossing_flights_recovered"]
    _check_cascade(session, sim)
