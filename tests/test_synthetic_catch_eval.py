import json
import math

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.synthetic import SceneConfig, generate_scene
from juggletrack.eval.synthetic_catches import score_synthetic_catches
from juggletrack.events.catches import reported_catches
from juggletrack.sim import CascadeParams
from juggletrack.types import Arc, DropEvent, Run, SessionResult
from tests.helpers import cli_words


def inputs(tmp_path, *, mode="cascade", launches=(.5,), frames=90):
    p = CascadeParams()
    end = (frames-1)/30
    catches = [t+p.flight_s for t in launches if t+p.flight_s <= end]
    missed = catches.pop(0) if mode == "drop" else None
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(schema_version=1, synthetic=True, mode=mode,
        config=dict(width=120, height=90, fps=30, frames=frames),
        events=dict(throw_times=launches, catch_times=catches, missed_catch_t=missed),
        physics=p.model_dump() if mode in ("drop", "cascade") else None)))
    return p, manifest, tmp_path / "analysis.json"


def arc(p, idx, t, approach):
    return Arc(id=idx, t_start=t, t_end=t+p.flight_s, ay=p.g/2, by=-p.v0, cy=p.hand_y,
               bx=(p.hand_x(1-approach)-p.hand_x(approach))/p.flight_s, cx=p.hand_x(approach),
               n_points=31, rmse=0.)


def save(analysis, p, arcs):
    s = SessionResult(arcs=arcs, hand_line_y=p.hand_y, runs=[
        Run(start_t=0, end_t=3., arc_ids=[a.id for a in arcs], throws=len(arcs), catches=len(arcs))])
    s.catches = reported_catches(s)
    analysis.write_text(s.model_dump_json())
    return s


def test_score_true_duplicate_wrong_identity_and_distinct_timing(tmp_path):
    p, m, a = inputs(tmp_path, launches=(.5, .95))
    first = arc(p, 4, .5, 0)
    session = save(a, p, [first, first.model_copy(update={"id": 8, "cx": first.cx+.003}),
                          arc(p, 12, .95, 1).model_copy(update={"cx": .96})])
    session.catches[0].t -= .11
    a.write_text(session.model_dump_json())
    score = score_synthetic_catches(m, a, tolerance_px=1.)
    assert score["expected_receptions"] == 2
    assert score["counts"] == dict(catch=1, duplicate=1, miss=0, partial=0, ambiguous=0, unsupported=1)
    assert score["missed_throw_indices"] == [1]
    true = next(q for q in score["reports"] if q["status"] == "catch")
    assert true["reported_error_s"] == pytest.approx(-.11)
    assert true["geometric_error_s"] == pytest.approx(0.)


@pytest.mark.parametrize("mode,frames,status", [("drop", 90, "miss"), ("cascade", 48, "partial")])
def test_matched_miss_and_clipped_flight_never_credit_a_catch(tmp_path, mode, frames, status):
    p, m, a = inputs(tmp_path, mode=mode, frames=frames)
    save(a, p, [arc(p, 1, .5, 0)])
    report = score_synthetic_catches(m, a, tolerance_px=1.)
    assert report["expected_receptions"] == 0
    assert report["counts"][status] == 1


def test_ambiguous_flight_identity_and_insufficient_evidence(tmp_path):
    p, m, a = inputs(tmp_path, launches=(.5, .95))
    save(a, p, [arc(p, 3, .5, 0)])
    ambiguous = score_synthetic_catches(m, a, tolerance_px=1000)
    assert ambiguous["counts"]["ambiguous"] == 1 and ambiguous["counts"]["catch"] == 0
    short = score_synthetic_catches(m, a, tolerance_px=1., min_frames=80)
    assert short["counts"]["unsupported"] == 1


def test_cli_checks_video_provenance_and_keeps_existing_output_on_failure(tmp_path):
    scene = tmp_path / "held"
    m = generate_scene(scene, mode="held", seed=8, config=SceneConfig(
        width=64, height=48, frames=4, radius=2, video=True))
    a, out = tmp_path/"a.json", tmp_path/"report.json"
    s = SessionResult(meta={"detector_source_sha256": m["video_sha256"]})
    a.write_text(s.model_dump_json())
    args = ["synthetic-catch-eval", str(scene/"manifest.json"), str(a), "--out", str(out), "--tolerance-px", "2"]
    run = CliRunner().invoke(app, args)
    assert run.exit_code == 0, run.output
    good = out.read_bytes()
    data = json.loads(good)
    assert data["source_binding"] == "manifest_analysis_digest_match" and data["reported"] == 0
    (scene/"scene.mp4").write_bytes(b"other recording")
    assert CliRunner().invoke(app, args).exit_code != 0 and out.read_bytes() == good
    (scene/"scene.mp4").unlink()  # manifest/analysis digests continue to identify the original rendered input
    assert CliRunner().invoke(app, args).exit_code == 0
    s.meta["detector_source_sha256"] = "f"*64
    a.write_text(s.model_dump_json())
    assert CliRunner().invoke(app, args).exit_code != 0


def test_distinguish_dropped_ball_from_survivor_at_same_report_time(tmp_path):
    p, manifest, analysis = inputs(tmp_path, mode="drop", launches=(.5, .95))
    scripted = json.loads(manifest.read_text())
    missed_t = scripted["events"]["missed_catch_t"]
    impact = .5 + (p.v0 + math.sqrt(p.v0**2 + 2*p.g*(p.floor_y-p.hand_y))) / p.g
    scripted["events"]["floor_impact_t"] = impact
    manifest.write_text(json.dumps(scripted))
    fall = arc(p, 2, .5, 0).model_copy(update={"t_end": impact})
    survivor = arc(p, 7, .95, 1)
    def event(arc_id):
        return DropEvent(t=missed_t+.05, x=.5, arc_id=arc_id)
    session = SessionResult(arcs=[fall, survivor], drops=[event(7), event(2), event(2), event(None)])
    analysis.write_text(session.model_dump_json())
    drops = score_synthetic_catches(manifest, analysis, tolerance_px=1.)["drops"]
    assert (drops["expected"], drops["matched"], drops["reported"], drops["surviving_receptions"]) == (1, 1, 4, 1)
    assert [r["status"] for r in drops["reports"]] == ["retained_flight", "missed_flight", "duplicate", "unsupported"]
    matched = drops["reports"][1]
    assert matched["miss_time_error_s"] == pytest.approx(.05)
    assert matched["floor_time_error_s"] == pytest.approx(missed_t+.05-impact)
    assert matched["fit_frames"] == matched["candidates"][0]["frames"]
    scripted["events"]["floor_impact_t"] += .3
    manifest.write_text(json.dumps(scripted))
    with pytest.raises(ValueError, match="floor impact"):
        score_synthetic_catches(manifest, analysis, tolerance_px=1.)


def test_unreported_scripted_drop_and_report_in_no_flight_scene(tmp_path):
    _, manifest, analysis = inputs(tmp_path, mode="drop")
    analysis.write_text(SessionResult().model_dump_json())
    drops = score_synthetic_catches(manifest, analysis, tolerance_px=1.)["drops"]
    assert (drops["expected"], drops["matched"], drops["reported"]) == (1, 0, 0)
    p, manifest, analysis = inputs(tmp_path, mode="held", launches=())
    event = DropEvent(t=1.1, x=.5, arc_id=4)
    analysis.write_text(SessionResult(arcs=[arc(p, 4, .5, 0)], drops=[event]).model_dump_json())
    drops = score_synthetic_catches(manifest, analysis, tolerance_px=1.)["drops"]
    assert (drops["expected"], drops["matched"], drops["reported"]) == (0, 0, 1)
    assert drops["reports"][0]["status"] == "unsupported"


def test_continued_drop_renderer_and_scorer_keep_surviving_ball_ids(tmp_path):
    config = SceneConfig(width=96, height=72, frames=100, fps=15, radius=4, clutter=0)
    generated = generate_scene(tmp_path/"scene", mode="drop-continue", seed=17, config=config)
    manifest = tmp_path/"scene"/"manifest.json"
    analysis = tmp_path/"analysis.json"
    analysis.write_text(SessionResult().model_dump_json())
    report = score_synthetic_catches(manifest, analysis, tolerance_px=2.)
    miss = next(f for f in report["flights"] if f["outcome"] == "miss")
    late = [f for f in report["flights"] if f["launch_t"] > miss["reception_plane_t"]]
    assert len(late) == report["drops"]["launches_after_miss"] >= 2
    assert miss["ball_id"] not in {f["ball_id"] for f in late}
    assert report["drops"]["expected"] == 1
    assert report["expected_receptions"] == len(generated["events"]["catch_times"])
    # Check late trajectories against the actual rendered instance labels.
    labels = json.loads((tmp_path/"scene"/"annotations.json").read_text())["annotations"]
    physics = CascadeParams(**generated["physics"])
    for flight in late:
        beat = round((flight["launch_t"] - .5)/physics.period_s)
        assert flight["ball_id"] == beat%3+1
        frame = round((flight["launch_t"] + physics.flight_s/3)*config.fps)
        if frame >= config.frames:
            continue
        native = next(row for row in labels if row["image_id"] == frame+1
                      and row["instance_id"] == flight["ball_id"])
        dt = frame/config.fps - flight["launch_t"]
        x0, x1 = physics.hand_x(beat%2), physics.hand_x(1-beat%2)
        assert native["projected_center"][0] == pytest.approx((x0+(x1-x0)*dt/physics.flight_s)*config.width)
    # A spurious extra launch of the dropped prop makes the script inconsistent.
    i = next(i for i,f in enumerate(report["flights"]) if f["launch_t"] > miss["reception_plane_t"])
    generated["events"]["throw_times"][i] -= physics.period_s
    manifest.write_text(json.dumps(generated))
    with pytest.raises(ValueError, match="schedule|beats"):
        score_synthetic_catches(manifest, analysis, tolerance_px=2.)


def test_live_ledger_counts_reused_fit_ids_and_checks_native_issue_frames(tmp_path):
    from juggletrack.data.review import _source_frame_pts

    scene, out = tmp_path/"scene", tmp_path/"result.json"
    raw = generate_scene(scene, mode="cascade", seed=10, config=SceneConfig(
        width=96, height=72, frames=85, fps=15, radius=4, video=True))
    manifest = scene/"manifest.json"
    pts = _source_frame_pts(scene/"scene.mp4")
    physics = CascadeParams.model_validate(raw["physics"])
    ledger = tmp_path/"live.json"
    catches = []
    for i, launch in enumerate(raw["events"]["throw_times"][:2]):
        fitted = arc(physics, 1, launch, i)
        catches.append(dict(phase="feed" if i == 0 else "finalize", frame_idx=len(pts)-1,
                            estimated_event_t=launch+physics.flight_s, state_t=pts[-1]-pts[0],
                            clock_mode="file_pts", fit=fitted.model_dump(), source_pts_s=pts[-1]))
    # A fit ID is only local to a sliding window, even when both identify real catches.
    data = dict(t=pts[-1]-pts[0], catches_total=2, catch_events=dict(schema_version=1,
                source_sha256=raw["video_sha256"], confirmations=catches))
    ledger.write_text(json.dumps(data))
    cmd = ["synthetic-catch-eval", str(manifest), str(ledger), "--tolerance-px", "2", "--out", str(out)]
    result = CliRunner().invoke(app, cmd)
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_bytes())
    assert report["counts"]["catch"] == 2 and report["counts"]["duplicate"] == 0
    assert [r["throw_idx"] for r in report["reports"]] == [0, 1]
    assert [r["phase"] for r in report["reports"]] == ["feed", "finalize"]
    assert report["reports"][0]["issue_delay_s"] == pytest.approx(pts[-1]-catches[0]["estimated_event_t"])
    assert report["reported"] == 2 and report["evaluation_scope"] == "whole_scene"
    saved = out.read_bytes()
    for key, bad in (("source_pts_s", pts[-2]), ("frame_idx", len(pts)), ("state_t", .1)):
        old = catches[0][key]
        catches[0][key] = bad
        ledger.write_text(json.dumps(data))
        assert CliRunner().invoke(app, cmd).exit_code != 0
        catches[0][key] = old
    data["catch_events"]["source_sha256"] = "f"*64
    ledger.write_text(json.dumps(data))
    assert CliRunner().invoke(app, cmd).exit_code != 0
    del data["catch_events"]
    ledger.write_text(json.dumps(data))
    missing = CliRunner().invoke(app, cmd)
    assert missing.exit_code != 0 and "--catch-events" in cli_words(missing.output)
    assert out.read_bytes() == saved
