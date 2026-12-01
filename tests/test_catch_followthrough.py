"""Follow-through is delayed observed evidence, never a corrected catch count."""
import hashlib
import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.detect.catch_followthrough import followthrough_candidates, inspect_catch_followthrough
from juggletrack.events.catches import derive_events
from juggletrack.types import Arc, Detection, Run, SessionResult


def session():
    arc = Arc(id=2, t_start=0., t_end=.55, ay=1.2, by=-.2, cy=.2,
              bx=-.1, cx=.5, n_points=15, rmse=.002)
    event = derive_events([arc], .45)[1][0]
    return SessionResult(arcs=[arc], hand_line_y=.45,
                         runs=[Run(start_t=0., end_t=event.t, catches=1, throws=1, arc_ids=[2])])


def observations(carried=False):
    arc = session().arcs[0]
    return [Detection(frame_idx=i, t=i/30, x=arc.x_at(i/30),
                      y=(arc.y_at(17/30)+.8*(i/30-17/30) if carried and i >= 17
                         else arc.y_at(i/30)), confidence=.8, w=.04, h=.03)
            for i in range(15, 28)]


def test_observed_descent_issues_delayed_unresolved_proposal_without_changing_session():
    s = session()
    before = s.model_dump_json()
    result = followthrough_candidates(s, observations(), 1080, 1920)
    p, = result['proposals']
    assert p['status'] == 'unresolved'
    assert p['physical_identity'] == 'unresolved_may_be_a_different_prop'
    assert p['issued_t'] > result['assessments'][0]['reported_catch_t']
    assert p['evidence_t'] == p['issued_t']
    assert p['witness']['points'] >= 6
    assert p['witness']['span_s'] >= .15
    assert s.model_dump_json() == before


def test_carried_linear_descent_does_not_pass_observed_gravity_gate():
    result = followthrough_candidates(session(), observations(carried=True), 1080, 1920)
    a, = result['assessments']
    assert a['prefix_fits']
    assert max(q['below_line_height'] for q in a['prefix_fits']) > .12
    assert result['proposals'] == []
    assert a['status'] == 'no_observed_flag'


def test_missing_observations_are_unassessed_and_never_bridged_or_filled():
    result = followthrough_candidates(session(), [], 1080, 1920)
    assert result['assessments'][0]['status'] == 'insufficient_seed'
    ds = observations()
    result = followthrough_candidates(session(), ds[:3]+ds[7:], 1080, 1920)
    assert result['assessments'][0]['status'] == 'insufficient_observations'
    assert len(result['assessments'][0]['observed_path']) == 1
    assert not result['proposals']


def test_duplicate_boxes_cannot_inflate_observed_frame_support():
    ds = [d for d in observations()[:5] for _ in range(10)]
    result = followthrough_candidates(session(), ds, 1080, 1920)
    assert result['coverage']['fit_supported'] == 0
    assert len(result['assessments'][0]['observed_path']) <= 5


@pytest.mark.parametrize('field,value', [('x', float('nan')), ('confidence', -1.), ('t', -1.)])
def test_invalid_observations_are_rejected(field, value):
    ds = observations()
    ds[0] = ds[0].model_copy(update={field: value})
    with pytest.raises(ValueError, match='finite normalized'):
        followthrough_candidates(session(), ds, 1080, 1920)


def bound_files(tmp_path, monkeypatch):
    from juggletrack.data import review
    from juggletrack.video import reader

    video, dets, analysis = (tmp_path/n for n in ['source.mp4', 'detections.jsonl', 'analysis.json'])
    video.write_bytes(b'source content')
    dets.write_text('\n'.join(d.model_dump_json() for d in observations())+'\n')
    s = session()
    s.meta.update(width=1080, height=1920, detector_binding_version=1,
                  detector_source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                  detector_detections_filename=dets.name,
                  detector_detections_sha256=hashlib.sha256(dets.read_bytes()).hexdigest())
    analysis.write_text(s.model_dump_json())
    monkeypatch.setattr(review, '_source_frame_pts', lambda _: [10+i/30 for i in range(40)])

    class Reader:
        info = SimpleNamespace(width=1080, height=1920)

        def __init__(self, _):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(reader, 'VideoReader', Reader)
    return video, analysis, dets


def test_bound_inspection_records_absolute_pts_and_refuses_clock_mismatch(tmp_path, monkeypatch):
    from juggletrack.data import review

    video, analysis, dets = bound_files(tmp_path, monkeypatch)
    result = inspect_catch_followthrough(video, analysis, dets)
    p, = result['proposals']
    assert p['issued_source_pts_s'] == pytest.approx(p['issued_t']+10)
    assert p['issued_frame_idx'] == p['evidence_frame_idx']
    assert p['issued_frame_source_pts_s'] == pytest.approx(p['evidence_source_pts_s'])
    assert result['assessments'][0]['observed_path'][0]['source_pts_s'] > 10
    assert result['reverse_method'] == 'raw_reverse_beam_v1'
    reverse = p['reverse_identity']
    assert reverse['physical_identity'] == 'unresolved'
    assert reverse['hypotheses']
    first, last = p['suggested_review_frames']
    assert first <= p['evidence_frame_idx'] < last
    assert p['reverse_summary'] == result['assessments'][0]['proposal']['reverse_summary']
    assert 'reverse_identity' not in result['assessments'][0]['proposal']
    for hypothesis in reverse['hypotheses']:
        for point in hypothesis['observed_path']:
            assert point['source_pts_s'] == pytest.approx(10+point['t'])
    monkeypatch.setattr(review, '_source_frame_pts', lambda _: [10+i/25 for i in range(40)])
    with pytest.raises(ValueError, match='timestamps disagree'):
        inspect_catch_followthrough(video, analysis, dets)


@pytest.mark.parametrize('fit_errors, status', [
    ([], 'insufficient_overlap'),
    ([(2, .09), (3, .01)], 'outside_incoming_fit'),
    ([(2, .03), (3, .06)], 'near_multiple_fits'),
    ([(2, .03), (3, .10)], 'near_incoming_fit'),
])
def test_reverse_summary_keeps_ambiguous_and_unassessed_cases(fit_errors, status):
    from juggletrack.detect.catch_followthrough import _reverse_summary

    fits = [dict(arc_id=i, median_error_height=error, points=5) for i, error in fit_errors]
    summary = _reverse_summary(dict(method={'compare_radius_height': .06}, nominated_arc_id=2,
                                    hypotheses=[{'fits': fits}]), 1000)
    assert summary['status'] == status
    assert summary['overlapping_positions'] == (5 if fit_errors else 0)
    assert summary['tolerance_px'] == 60


@pytest.mark.parametrize('reported_t, expected_frame', [(1.015, 31), (1.5, None)])
def test_availability_waits_for_reported_clock(tmp_path, monkeypatch, reported_t, expected_frame):
    from juggletrack.events.catches import reported_catches

    video, analysis, dets = bound_files(tmp_path, monkeypatch)
    s = SessionResult.model_validate_json(analysis.read_bytes())
    s.catches = reported_catches(s)
    s.catches[0].t = reported_t
    analysis.write_text(s.model_dump_json())
    proposal, = inspect_catch_followthrough(video, analysis, dets)['proposals']
    assert proposal['evidence_t'] < reported_t
    assert proposal['issued_t'] == reported_t
    assert proposal['issued_frame_idx'] == expected_frame


def test_different_source_or_unbound_stream_rejected(tmp_path, monkeypatch):
    video, analysis, dets = bound_files(tmp_path, monkeypatch)
    video.write_bytes(b'different source')
    with pytest.raises(ValueError, match='different source digest'):
        inspect_catch_followthrough(video, analysis, dets)
    video.write_bytes(b'source content')
    dets.write_text(dets.read_text()+'\n')
    with pytest.raises(ValueError, match='source-bound'):
        inspect_catch_followthrough(video, analysis, dets)


def test_source_change_during_pts_read_is_rejected(tmp_path, monkeypatch):
    from juggletrack.data import review

    video, analysis, dets = bound_files(tmp_path, monkeypatch)

    def changed_source(_):
        video.write_bytes(b'replaced while inspecting')
        return [10+i/30 for i in range(40)]

    monkeypatch.setattr(review, '_source_frame_pts', changed_source)
    with pytest.raises(ValueError, match='source changed during follow-through'):
        inspect_catch_followthrough(video, analysis, dets)


def test_accepted_analysis_must_bind_the_selected_detector_bytes(tmp_path, monkeypatch):
    video, analysis, dets = bound_files(tmp_path, monkeypatch)
    other = tmp_path/'accepted.json'
    payload = json.loads(analysis.read_text())
    payload['meta']['detector_detections_sha256'] = '0'*64
    other.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='does not bind this exact'):
        inspect_catch_followthrough(video, other, dets)


def test_cli_publishes_new_report_and_preserves_existing_output(tmp_path, monkeypatch):
    video, analysis, dets = bound_files(tmp_path, monkeypatch)
    out = tmp_path/'review.json'
    args = ['inspect-catch-followthrough', str(video), '--analysis', str(analysis),
            '--detections', str(dets), '--out', str(out)]
    runner = CliRunner()
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert '1 unresolved proposals' in result.output
    assert json.loads(out.read_text())['coverage']['proposals'] == 1
    saved = out.read_bytes()
    assert runner.invoke(app, args).exit_code != 0
    assert out.read_bytes() == saved
