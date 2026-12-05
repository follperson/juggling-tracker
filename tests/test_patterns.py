import json

import pytest
from typer.testing import CliRunner

from juggletrack.analyze import analyze_detections
from juggletrack.cli import app
from juggletrack.practice.patterns import recognize_patterns
from juggletrack.sim import simulate_cascade
from juggletrack.types import Arc, Run, SessionResult


def alternating(*, cross=True, period=0.4, duration=0.9, offset=0.0, count=10):
    arcs = []
    for i in range(count):
        start_x = (0.25 if i % 2 == 0 else 0.55) + offset
        dx = (0.3 if i % 2 == 0 else -0.3) if cross else 0.02
        arcs.append(Arc(id=i, t_start=1 + i * period, t_end=1 + i * period + duration,
                        ay=1.0, by=-duration, cy=0.7, bx=dx / duration, cx=start_x,
                        n_points=21, rmse=0.001))
    return SessionResult(hand_line_y=0.7, arcs=arcs, runs=[
        Run(start_t=1, end_t=arcs[-1].t_end, catches=count, throws=count,
            arc_ids=[a.id for a in arcs]),
    ])


@pytest.mark.parametrize("cross,family", [(True, "cascade-like"), (False, "asynchronous fountain-like")])
def test_regular_alternating_geometry(cross, family):
    r, = recognize_patterns(alternating(cross=cross, offset=0.15))
    assert (r.family, r.usable_flights, r.beat_s) == (family, 10, pytest.approx(0.4))
    assert (r.crossing, r.same_side) == ((10, 0) if cross else (0, 10))


def test_overlapping_launch_positions_preserve_observed_alternating_landings():
    s = alternating()
    for i, a in enumerate(s.arcs):
        a.cx = 0.5
        a.bx = (-0.2 if i % 2 else 0.2) / a.duration()
    r, = recognize_patterns(s)
    assert r.family == "alternating landings" and r.crossing == r.same_side == 0


def test_single_ball_and_short_sequences_abstain():
    for s in (alternating(duration=0.34), alternating(count=5)):
        assert recognize_patterns(s)[0].family == "undetermined"


def test_clipped_run_uses_no_evidence_past_confirmed_drop():
    s = alternating()
    s.runs[0].end_t = s.arcs[2].t_end
    r, = recognize_patterns(s)
    assert r.family == "undetermined" and r.usable_flights == 3


def test_apex_fragments_do_not_establish_hands():
    s = alternating()
    for a in s.arcs:
        a.t_end -= 0.33
    assert recognize_patterns(s)[0].usable_flights == 0


def test_irregular_and_synchronous_launches_abstain():
    for gaps in ([0.1, 0.7] * 5, [0.0, 0.8] * 5):
        s = alternating()
        t = 1.0
        for a, gap in zip(s.arcs, gaps):
            a.t_start, a.t_end = t, t + 0.9
            t += gap
        s.runs[0].end_t = s.arcs[-1].t_end
        assert recognize_patterns(s)[0].family == "undetermined"


def test_patterns_cli_with_analyzed_cascade(tmp_path):
    session = analyze_detections(simulate_cascade(n_throws=10).detections)
    source = tmp_path / "analysis.json"
    source.write_text(session.model_dump_json())
    out = tmp_path / "report" / "patterns.json"
    result = CliRunner().invoke(app, ["patterns", str(source), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "cascade-like" in result.output
    assert json.loads(out.read_text())[0]["crossing"] == 10
    assert CliRunner().invoke(app, ["patterns", str(source), "--out", str(source)]).exit_code != 0
    assert source.read_text() == session.model_dump_json()


def test_patterns_cli_rejects_unrelated_json(tmp_path):
    source = tmp_path / "labels.json"
    source.write_text('{"runs": []}')
    assert CliRunner().invoke(app, ["patterns", str(source)]).exit_code != 0


def test_analyze_pattern_overlay_and_sidecar_agree(tmp_path, monkeypatch):
    from juggletrack.pipeline import overlay
    from juggletrack.pipeline.offline import save_detections_jsonl
    from tests.helpers import write_test_video

    sim = simulate_cascade(n_throws=10)
    raw = tmp_path / "raw.mp4"
    write_test_video(raw, n_frames=sim.detections[-1].frame_idx + 1)
    path = tmp_path / "replay.jsonl"
    save_detections_jsonl(sim.detections, path)
    lines = []
    draw = overlay.draw_hud

    def collect_line(frame, text, **kwargs):
        lines.append(text)
        draw(frame, text, **kwargs)

    monkeypatch.setattr(overlay, "draw_hud", collect_line)
    out = tmp_path / "run"
    result = CliRunner().invoke(app, ["analyze", str(raw), "--detections", str(path),
                                      "--out", str(out), "--patterns"])
    assert result.exit_code == 0, result.output
    assert "pattern=cascade-like" in result.output and "cascade-like" in lines
    assert json.loads((out / "patterns.json").read_text())[0]["family"] == "cascade-like"
    assert (out / "overlay.mp4").stat().st_size > 0


def test_pattern_flight_evidence_matches_run_geometry():
    session = alternating(cross=False)
    report, = recognize_patterns(session)
    assert report.hand_line_y == 0.7
    assert report.midpoint_x == pytest.approx(0.4)
    assert report.side_margin_x == pytest.approx(0.03)
    assert (report.adjacent_pairs, report.regular_launch_pairs,
            report.alternating_landing_pairs, report.overlapping_pairs) == (9, 9, 9, 9)
    assert report.duration_ratio == pytest.approx(1)
    for flight, arc in zip(report.flights, session.arcs):
        assert flight.arc_id == arc.id
        assert flight.launch_t == pytest.approx(arc.t_start)
        assert flight.landing_t == pytest.approx(arc.t_end)
        assert flight.launch_x == pytest.approx(arc.x_at(arc.t_start))
        assert flight.landing_x == pytest.approx(arc.x_at(arc.t_end))
        assert flight.geometry == "same-side"


def test_sparse_evidence_does_not_claim_to_have_assessed_geometry():
    report, = recognize_patterns(alternating(count=3))
    assert len(report.flights) == 3
    assert report.midpoint_x is None
    assert all(f.geometry == "not-assessed" for f in report.flights)


def test_pattern_details_distinguish_rhythm_from_side_evidence(tmp_path):
    session = alternating()
    for arc in session.arcs:
        arc.bx = 0
        arc.cx = 0.25
    report, = recognize_patterns(session)
    assert report.family == "undetermined"
    assert report.regular_launch_pairs == 9 and report.alternating_landing_pairs == 0
    assert report.reason == "Landing sides do not alternate clearly in launch order."
    source = tmp_path / "analysis.json"
    source.write_text(alternating(cross=False).model_dump_json())
    result = CliRunner().invoke(app, ["patterns", str(source), "--details"])
    assert result.exit_code == 0, result.output
    assert "0 crossing, 10 same-side, 0 unresolved" in result.output
    assert "9/9 regular launches" in result.output
    assert "Arc 0: 1.00–1.90s x=0.250→0.270 same-side" in result.output


def test_timeline_localizes_a_late_rhythm_break_without_changing_aggregate():
    session = alternating(count=12)
    for arc in session.arcs[8:]:
        arc.t_start += 0.25
        arc.t_end += 0.25
    session.runs[0].end_t += 0.25
    plain, = recognize_patterns(session)
    timeline, = recognize_patterns(session, timeline=True)
    assert timeline.model_dump(exclude={"pairs", "excluded_arc_ids"}) == plain.model_dump()
    assert [p.second_arc_id for p in timeline.pairs if p.launch_rhythm == "irregular"] == [8]
    broken = timeline.pairs[7]
    assert (broken.first_arc_id, broken.second_arc_id) == (7, 8)
    assert broken.second_launch_t == pytest.approx(4.45)
    assert broken.landing_sides == "alternating"
    assert plain.family == "cascade-like"  # Aggregate gates tolerate one irregular pair.


def test_timeline_distinguishes_ambiguous_landings_from_same_side():
    session = alternating()
    session.arcs[5].bx = (0.4 - session.arcs[5].cx) / 0.9
    report, = recognize_patterns(session, timeline=True)
    assert report.pairs[4].landing_sides == report.pairs[5].landing_sides == "unknown"
    session.arcs[5].bx = (0.55 - session.arcs[5].cx) / 0.9
    report, = recognize_patterns(session, timeline=True)
    assert report.pairs[4].landing_sides == report.pairs[5].landing_sides == "same-side"
    assert report.pairs[3].landing_sides == "alternating"


def test_timeline_separates_alternating_sides_from_landing_order():
    session = alternating()
    session.arcs[4].by = -1.6
    session.arcs[4].t_end = session.arcs[4].t_start + 1.6
    session.arcs[4].bx = 0.3 / 1.6
    report, = recognize_patterns(session, timeline=True)
    assert report.pairs[4].landing_sides == "alternating"
    assert report.pairs[4].landing_order == "out-of-order"


def test_timeline_sparse_missing_and_empty_evidence_stays_unknown():
    session = alternating(count=3)
    session.runs[0].arc_ids.append(99)
    report, = recognize_patterns(session, timeline=True)
    assert report.excluded_arc_ids == [99]
    assert all(p.launch_rhythm == p.landing_sides == p.landing_order == "unknown"
               for p in report.pairs)
    session.arcs = []
    report, = recognize_patterns(session, timeline=True)
    assert report.pairs == [] and report.excluded_arc_ids == [0, 1, 2, 99]


def test_timeline_clean_and_synchronous_controls():
    clean, = recognize_patterns(alternating(), timeline=True)
    assert all(p.launch_rhythm == "regular" and p.landing_sides == "alternating"
               and p.landing_order == "in-order" for p in clean.pairs)
    session = alternating()
    for i, arc in enumerate(session.arcs):
        arc.t_start = 1 + (i // 2) * 0.8
        arc.t_end = arc.t_start + 0.9
    report, = recognize_patterns(session, timeline=True)
    assert report.family == "undetermined"
    assert all(p.launch_rhythm == "unknown" for p in report.pairs)


def test_timeline_cli_json_is_opt_in(tmp_path):
    source, out = tmp_path / "analysis.json", tmp_path / "patterns.json"
    source.write_text(alternating().model_dump_json())
    plain = CliRunner().invoke(app, ["patterns", str(source), "--out", str(out)])
    assert plain.exit_code == 0, plain.output
    assert "pairs" not in json.loads(out.read_text())[0]
    result = CliRunner().invoke(app, ["patterns", str(source), "--timeline", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "Arcs 0→1: launch 1.00→1.40s, land 1.90→2.30s" in result.output
    assert "rhythm=regular" in result.output
    assert "not pattern change points" in result.output
    assert len(json.loads(out.read_text())[0]["pairs"]) == 9


def test_constructed_geometry_transition_remains_descriptive():
    session = alternating(count=12)
    for arc in session.arcs[6:]:
        arc.bx = 0.02 / 0.9
    report, = recognize_patterns(session, timeline=True)
    assert report.family == "alternating landings"
    assert [f.geometry for f in report.flights] == ["crossing"] * 6 + ["same-side"] * 6
    assert report.pairs[5].landing_sides == "same-side"
    assert all(p.launch_rhythm == "regular" for p in report.pairs)


@pytest.mark.parametrize("n_balls", [3, 4, 5, 6, 7])
def test_ball_candidates_cli_for_constructed_steady_patterns(tmp_path, n_balls):
    # One release each beat, dwell 0.6 beats, same hand every two beats.
    session = alternating(cross=n_balls % 2 == 1, duration=(n_balls - 0.6) * 0.4)
    source, out = tmp_path / "opaque.json", tmp_path / "patterns.json"
    source.write_text(session.model_dump_json())
    result = CliRunner().invoke(app, ["patterns", str(source), "--ball-count", "--timeline",
                                      "--out", str(out)])
    assert result.exit_code == 0, result.output
    evidence = json.loads(out.read_text())[0]["ball_count"]
    assert evidence["candidates"] == [n_balls]
    assert evidence["flight_to_beat"] == pytest.approx(n_balls - 0.6)
    assert evidence["median_flight_s"] == pytest.approx((n_balls - 0.6) * 0.4)
    assert "not verified ball counts" in result.output
    assert "not a confidence interval" in result.output
    assert source.read_text() == session.model_dump_json()


def test_ball_evidence_preserves_defaults_and_timeline():
    session = alternating()
    plain, = recognize_patterns(session)
    detailed, = recognize_patterns(session, ball_count=True)
    timeline, = recognize_patterns(session, ball_count=True, timeline=True)
    assert detailed.model_dump(exclude={"ball_count"}) == plain.model_dump()
    assert timeline.model_dump(exclude={"ball_count", "pairs", "excluded_arc_ids"}) == plain.model_dump()
    assert "ball_count" not in plain.model_dump()


def test_ball_candidates_refuse_missing_irregular_and_unsupported_evidence():
    missing = alternating()
    missing.runs[0].arc_ids.append(99)
    irregular = alternating()
    for arc in irregular.arcs[6:]:
        arc.t_start += 0.4
        arc.t_end += 0.4
    irregular.runs[0].end_t += 0.4
    mixed = alternating()
    for arc in mixed.arcs[5:]:
        arc.bx = 0.02 / 0.9
    synchronous = alternating()
    for i, arc in enumerate(synchronous.arcs):
        arc.t_start = 1 + (i // 2) * 0.8
        arc.t_end = arc.t_start + 0.9
    for session in (missing, irregular, mixed, synchronous, alternating(count=3)):
        report, = recognize_patterns(session, ball_count=True)
        assert report.ball_count.candidates is None
    assert recognize_patterns(missing, ball_count=True)[0].ball_count.flight_to_beat is not None


def test_ball_candidates_can_be_ambiguous_under_empirical_variability():
    session = alternating(duration=1.5, count=21)
    for i, arc in enumerate(session.arcs):
        # Moderate periodic tempo variability, inside existing rhythm tolerance.
        arc.t_start = 1 + (i // 2) * 0.8 + (0.3 if i % 2 else 0)
        arc.t_end = arc.t_start + 1.5
    session.runs[0].end_t = session.arcs[-1].t_end
    report, = recognize_patterns(session, ball_count=True)
    assert report.ball_count.candidates == [3, 5, 7]


def test_wholly_missing_releases_cannot_be_certified_by_fitted_clock():
    session = alternating(duration=2.56, count=28)  # seven balls, dwell .6 beats
    session.arcs = session.arcs[::3]
    session.runs[0].arc_ids = [a.id for a in session.arcs]
    report, = recognize_patterns(session, ball_count=True)
    # Every third release still alternates and looks steady: an unavoidable alias.
    assert report.ball_count.candidates == [3]
    assert "no missed releases" in report.ball_count.qualification


def test_window_review_localizes_constructed_geometry_without_changing_whole_run(tmp_path):
    session = alternating(count=40)
    for arc in session.arcs[20:]:
        arc.bx = 0.02 / 0.9
    plain, = recognize_patterns(session)
    reviewed, = recognize_patterns(session, window_seconds=8, timeline=True, ball_count=True)
    assert reviewed.model_dump(exclude={'window_review', 'pairs', 'excluded_arc_ids', 'ball_count'}) == plain.model_dump()
    windows = reviewed.window_review.windows
    assert [w.evidence.family for w in windows[:2]] == ['cascade-like', 'asynchronous fountain-like']
    assert all(w.evidence.ball_count.candidates is None for w in windows[:2])  # boundary coverage
    assert all(w.evidence.excluded_arc_ids == w.boundary_excluded_arc_ids + w.unusable_arc_ids
               for w in windows[:2])
    assigned = [i for w in windows for i in w.assigned_arc_ids]
    assert sorted(assigned) == list(range(40)) and len(set(assigned)) == 40
    assert any(w.boundary_excluded_arc_ids for w in windows)
    source, out = tmp_path/'analysis.json', tmp_path/'patterns.json'
    source.write_text(session.model_dump_json())
    result = CliRunner().invoke(app, ['patterns', str(source), '--window-seconds', '8',
                                      '--details', '--timeline', '--ball-count', '--out', str(out)])
    assert result.exit_code == 0, result.output
    assert 'not exact change points' in result.output
    assert json.loads(out.read_text())[0]['window_review']['windows'][0]['evidence']['pairs']
    assert source.read_text() == session.model_dump_json()


@pytest.mark.parametrize('cross,family', [(True, 'cascade-like'), (False, 'asynchronous fountain-like')])
def test_window_steady_controls(cross, family):
    report, = recognize_patterns(alternating(count=40, cross=cross), window_seconds=8)
    assert all(w.evidence.family == family for w in report.window_review.windows[:2])


@pytest.mark.parametrize('edge', ['leading', 'trailing', 'both'])
def test_window_requires_complete_observed_support_without_changing_default(edge, tmp_path):
    session = alternating(count=6)
    session.runs[0].end_t = 9
    if edge in ('trailing', 'both'):
        session.arcs[0].t_end = 8
    if edge in ('leading', 'both'):
        arc = session.arcs[0]
        # Translate the fit origin while keeping exactly the same fitted flight.
        delta = -.1
        arc.cy = arc.y_at(arc.t_start + delta)
        arc.cx = arc.x_at(arc.t_start + delta)
        arc.by += 2 * arc.ay * delta
        arc.t_start += delta
    before = session.model_dump_json()
    plain, = recognize_patterns(session, timeline=True, ball_count=True)
    reviewed, = recognize_patterns(session, window_seconds=4, timeline=True, ball_count=True)
    assert reviewed.model_dump(exclude={'window_review'}) == plain.model_dump()
    assert plain.family == 'cascade-like' and plain.usable_flights == 6
    window, = reviewed.window_review.windows
    assert window.start_t == 1 and window.end_t == 5
    assert window.assigned_arc_ids == list(range(6))
    assert window.boundary_excluded_arc_ids == window.observed_boundary_arc_ids == [0]
    assert window.unusable_arc_ids == []
    assert window.evidence.family == 'undetermined' and window.evidence.usable_flights == 5
    assert window.evidence.run_arcs == 6 and window.evidence.excluded_arc_ids == [0]
    assert window.evidence.ball_count.candidates is None
    assert all(f.arc_id != 0 for f in window.evidence.flights)
    assert session.model_dump_json() == before
    source, output = tmp_path / 'analysis.json', tmp_path / 'windows.json'
    source.write_text(before)
    result = CliRunner().invoke(app, ['patterns', str(source), '--window-seconds', '4',
                                      '--timeline', '--ball-count', '--out', str(output)])
    assert result.exit_code == 0, result.output
    assert '5/6 usable' in result.output
    assert 'observed spans crossing a boundary: [0]' in result.output
    saved = json.loads(output.read_text())[0]
    assert saved['family'] == 'cascade-like'
    assert saved['window_review']['windows'][0]['evidence']['family'] == 'undetermined'
    assert source.read_text() == before


def test_window_exact_observed_edges_remain_usable_and_empty_scope_stays_empty():
    session = alternating(count=6)
    # First observation starts exactly at the left bound; final lands at the right.
    seconds = session.runs[0].end_t - session.runs[0].start_t
    report, = recognize_patterns(session, window_seconds=seconds)
    window, = report.window_review.windows
    assert window.evidence.family == 'cascade-like' and window.evidence.usable_flights == 6
    assert window.observed_boundary_arc_ids == window.boundary_excluded_arc_ids == []
    session.runs[0].arc_ids = []
    report, = recognize_patterns(session, window_seconds=seconds)
    assert report.family == 'undetermined' and report.window_review.windows == []
    session.runs = []
    assert recognize_patterns(session, window_seconds=seconds) == []


def test_window_sparse_fragments_missing_and_boundary_denominators():
    session = alternating(count=10)
    session.arcs[0].t_end -= .35
    session.arcs[-1].t_start += 1000000
    session.arcs[-1].t_end += 1000000
    session.runs[0].end_t += 1000000
    session.runs[0].arc_ids.append(99)
    report, = recognize_patterns(session, window_seconds=4)
    review = report.window_review
    assert review.unassigned_arc_ids == [99]
    assert len(review.windows) <= len(session.arcs)
    assert review.windows[-1].window_index > 10000 and review.windows[-1].partial
    first = review.windows[0]
    assert 0 in first.unusable_arc_ids
    assert first.evidence.run_arcs == len(first.assigned_arc_ids)
    assert first.evidence.usable_flights < first.evidence.run_arcs
    assert review.windows[-1].evidence.family == 'undetermined'


@pytest.mark.parametrize('seconds', [0, -1, float('nan'), float('inf'), 1e-320])
def test_window_invalid_or_unrepresentable_duration_rejected(seconds, tmp_path):
    with pytest.raises(ValueError):
        recognize_patterns(alternating(), window_seconds=seconds)
    source = tmp_path/'analysis.json'
    source.write_text(alternating().model_dump_json())
    result = CliRunner().invoke(app, ['patterns', str(source), '--window-seconds', str(seconds)])
    assert result.exit_code != 0


def test_window_review_uses_analyzed_source_clock():
    session = analyze_detections(simulate_cascade(n_throws=40).detections)
    original = session.model_dump_json()
    report, = recognize_patterns(session, window_seconds=8)
    assert report.window_review.start_t == max(0, session.runs[0].start_t)
    assert report.window_review.windows[0].evidence.family == 'cascade-like'
    assert session.model_dump_json() == original
    assert all(w.start_t <= f.launch_t < f.landing_t <= w.end_t
               for w in report.window_review.windows for f in w.evidence.flights)


def test_window_midpoint_edge_and_final_endpoint_assignment():
    session = alternating(count=3, period=1, duration=1)
    # Observed-span midpoints 1.5, 2.5 and 3.5; edges 1.5, 2.5, 3.5.
    session.runs[0].start_t = 1.5
    session.runs[0].end_t = 3.5
    report, = recognize_patterns(session, window_seconds=1)
    first, final = report.window_review.windows
    assert first.assigned_arc_ids == [0]
    assert final.assigned_arc_ids == [1, 2]
    assert first.boundary_excluded_arc_ids == first.observed_boundary_arc_ids == [0]
    assert first.unusable_arc_ids == []  # observed support crosses the selected window edge
    assert not first.partial and not final.partial
    assert all(w.evidence.family == 'undetermined' for w in (first, final))


def test_window_nonbinary_boundaries_match_assignment_and_partial_flags():
    session = alternating(count=6)
    start, seconds = .1, .4
    # This exact reported boundary divides to 9.999999999999998.
    edge = start + 10 * seconds
    assert (edge - start) / seconds < 10
    for i, arc in enumerate(session.arcs):
        midpoint = start + i * seconds if i != 5 else edge
        arc.t_start = arc.t_end = midpoint
    session.runs[0].start_t = start
    session.runs[0].end_t = start + 12 * seconds
    report, = recognize_patterns(session, window_seconds=seconds)
    windows = report.window_review.windows
    assert [w.window_index for w in windows] == [0, 1, 2, 3, 4, 10]
    assert not any(w.partial for w in windows)
    assert windows[-1].start_t == edge and windows[-1].assigned_arc_ids == [5]
    for window in windows:
        for arc_id in window.assigned_arc_ids:
            midpoint = session.arcs[arc_id].t_start
            assert window.start_t <= midpoint < window.end_t
    # The final endpoint stays in the terminal bucket, rather than creating
    # a zero-width extra bin at exactly the run end.
    session.arcs[-1].t_start = session.arcs[-1].t_end = session.runs[0].end_t
    report, = recognize_patterns(session, window_seconds=seconds)
    assert report.window_review.windows[-1].window_index == 11
    assert not report.window_review.windows[-1].partial
    session.runs[0].end_t += .03
    report, = recognize_patterns(session, window_seconds=seconds)
    assert report.window_review.windows[-1].window_index == 12
    assert report.window_review.windows[-1].partial


def test_analyze_window_sidecar_detached_report_and_overlay_agree(tmp_path, monkeypatch):
    from juggletrack.pipeline import overlay
    from juggletrack.pipeline.offline import save_detections_jsonl
    from tests.helpers import write_test_video

    sim = simulate_cascade(n_throws=30)
    raw = tmp_path/'raw.mp4'
    write_test_video(raw, n_frames=sim.detections[-1].frame_idx + 1)
    replay = tmp_path/'detections.jsonl'
    save_detections_jsonl(sim.detections, replay)
    lines = []
    original = overlay.draw_hud

    def collect(frame, text, **kwargs):
        if kwargs.get('y') == 48:
            lines.append(text)
        original(frame, text, **kwargs)

    monkeypatch.setattr(overlay, 'draw_hud', collect)
    runner = CliRunner()
    out = tmp_path/'analyzed'
    result = runner.invoke(app, ['analyze', str(raw), '--detections', str(replay),
                                 '--out', str(out), '--pattern-window-seconds', '4'])
    assert result.exit_code == 0, result.output
    detached = tmp_path/'detached.json'
    result = runner.invoke(app, ['patterns', str(out/'analysis.json'), '--window-seconds', '4',
                                 '--out', str(detached)])
    assert result.exit_code == 0, result.output
    assert json.loads(detached.read_text()) == json.loads((out/'patterns.json').read_text())
    assert any(line.startswith('window 0: cascade-like') for line in lines)
    assert any('undetermined' in line for line in lines)
    assert (out/'overlay.mp4').stat().st_size > 0


@pytest.mark.parametrize('seconds', ['0', '-1', 'nan', 'inf', '1e-320'])
def test_analyze_window_rejects_invalid_duration_before_work(tmp_path, monkeypatch, seconds):
    from juggletrack.pipeline import offline
    from tests.helpers import write_test_video

    raw = tmp_path/'raw.mp4'
    write_test_video(raw, n_frames=2)
    monkeypatch.setattr(offline, 'run_offline', lambda *a, **k: pytest.fail('analysis must not start'))
    out = tmp_path/'must-not-exist'
    result = CliRunner().invoke(app, ['analyze', str(raw), '--out', str(out),
                                      '--pattern-window-seconds', seconds])
    assert result.exit_code != 0
    assert not out.exists()
