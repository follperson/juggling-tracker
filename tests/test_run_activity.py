"""Activity after a reported end is evidence, not a replacement run boundary."""
import pytest

from juggletrack.events.catches import derive_events
from juggletrack.events.drops import detect_drops
from juggletrack.events.runs import segment_runs
from juggletrack.practice.activity import run_activity
from juggletrack.types import Arc, ColorRecoveredRun, Run, SessionResult

HAND_Y = 0.65


def flight(i):
    return Arc(id=i, t_start=i * 0.45, t_end=i * 0.45 + 1.1,
               ay=1, by=-1.1, cy=HAND_Y, bx=0.1, cx=0.4, n_points=20, rmse=0.001)


def session_with_drop(n=16, drop_at=4):
    arcs = [flight(i) for i in range(n)]
    fallen = arcs[drop_at].model_copy(update={"t_end": arcs[drop_at].t_end + 0.25})
    arcs[drop_at] = fallen
    arcs.append(Arc(id=100, t_start=fallen.t_end + 0.05, t_end=fallen.t_end + 0.35,
                    ay=1, by=-0.2, cy=0.9, bx=0, cx=fallen.x_at(fallen.t_end),
                    n_points=8, rmse=0.001))
    throws, catches = derive_events(arcs, HAND_Y)
    drops, runs = detect_drops(arcs, segment_runs(arcs, throws, catches, HAND_Y), HAND_Y)
    assert len(drops) == 1
    return SessionResult(arcs=arcs, runs=runs, drops=drops, hand_line_y=HAND_Y)


@pytest.mark.parametrize("n,drop_at", [(8, 4), (16, 4)])
def test_drop_survivors_and_sustained_launches_do_not_rewrite_boundary(n, drop_at):
    session = session_with_drop(n, drop_at)
    before = session.model_dump_json()
    report, = run_activity(session)
    run, = session.runs
    assert run.end_reason == "drop"
    assert run.end_t == pytest.approx(drop_at * 0.45 + 1.1)
    assert report.last_owned_landing_t == pytest.approx((n - 1) * 0.45 + 1.1)
    assert report.last_owned_catch_t == report.last_owned_landing_t
    assert report.catches_after_end == n - drop_at - 1
    assert report.launches_after_end == len([i for i in range(n) if i * 0.45 > run.end_t])
    assert session.model_dump_json() == before


def test_distinct_restart_activity_belongs_to_its_own_run():
    session = session_with_drop(8, 4)
    restart = [flight(i).model_copy(update={"id": i + 200, "t_start": 10 + i * 0.45,
                                          "t_end": 11.1 + i * 0.45}) for i in range(8)]
    session.arcs.extend(restart)
    throws, catches = derive_events(restart, HAND_Y)
    session.runs.extend(segment_runs(restart, throws, catches, HAND_Y))
    first, second = run_activity(session)
    assert first.last_owned_catch_t < 10
    assert first.catches_after_end == 3
    assert second.last_owned_catch_t == pytest.approx(14.25)
    assert second.catches_after_end == second.launches_after_end == 0


def test_activity_uses_recovered_run_height_and_ignores_unowned_arcs():
    arc = flight(0)
    unrelated = flight(50)
    run = ColorRecoveredRun(start_t=0, end_t=0.2, catches=1, throws=1, arc_ids=[0],
                            hand_line_y=HAND_Y)
    report, = run_activity(SessionResult(arcs=[arc, unrelated], runs=[run], hand_line_y=0.1))
    assert report.last_owned_catch_t == pytest.approx(1.1)
    assert report.catches_after_end == 1


def test_empty_and_truncated_flight_activity_does_not_invent_catches():
    arc = flight(0).model_copy(update={"t_end": 0.7})
    run = Run(start_t=0, end_t=0.8, catches=0, throws=1, arc_ids=[0, 123])
    report, empty = run_activity(SessionResult(arcs=[arc], runs=[run, run.model_copy(
        update={"arc_ids": []})], hand_line_y=HAND_Y))
    assert report.last_owned_landing_t == pytest.approx(1.1)
    assert report.last_owned_catch_t is None
    assert report.catches_after_end == 0
    assert empty.last_owned_landing_t is empty.last_owned_catch_t is None


def test_cli_separates_owned_catches_from_reported_end(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from typer.testing import CliRunner

    from juggletrack import cli
    from juggletrack.pipeline import offline

    session = session_with_drop(16, 4)
    before = session.model_dump_json()
    video, detections = tmp_path / "video.mp4", tmp_path / "detections.jsonl"
    video.touch()
    detections.touch()
    monkeypatch.setattr(cli, "_load_replay", lambda *args, **kwargs: [])
    monkeypatch.setattr(offline, "run_offline", lambda *args, **kwargs: (
        session, [], SimpleNamespace(frame_count=100)))
    result = CliRunner().invoke(cli.app, ["analyze", str(video), "--detections", str(detections),
                                         "--out", str(tmp_path / "result"), "--no-overlay"])
    assert result.exit_code == 0, result.output
    assert "run 1: 0.00s to 2.90s  catches 15  end=drop" in result.output
    assert "owned catches continue to 7.85s; 11 after reported end" in result.output
    assert "does not establish an uninterrupted pattern" in result.output
    assert "total: 15 catches, 16 throws" in result.output
    assert session.model_dump_json() == before
