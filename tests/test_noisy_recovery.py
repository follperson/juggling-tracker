import pytest
from typer.testing import CliRunner

from juggletrack.analyze import AnalyzeConfig, analyze_detections
from juggletrack.arcs.recover import recover_relinked_flights
from juggletrack.events.catches import reported_catches
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.sim import simulate_cascade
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
