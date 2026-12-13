import hashlib
import json

from typer.testing import CliRunner

from juggletrack.cli import app
from tests.helpers import write_test_video


def test_scores_bound_producer_timeline_and_protects_inputs(tmp_path):
    video = tmp_path / 'session.mp4'
    write_test_video(video, n_frames=48, fps=12)
    raw = tmp_path / 'detections.jsonl'
    raw.write_bytes(b'')

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    (tmp_path / 'analysis.json').write_text(json.dumps({'meta': dict(
        detector_binding_version=1, detector_source_sha256=digest(video),
        detector_detections_sha256=digest(raw), detector_detections_filename=raw.name,
    )}))
    timeline = tmp_path / 'timeline.json'
    cli = CliRunner()
    live = cli.invoke(app, ['live', str(video), '--detections', str(raw), '--no-display',
                            '--drop-timeline', str(timeline), '--provisional-drops'])
    assert live.exit_code == 0, live.output
    labels = tmp_path / 'review.json'
    review = dict(schema_version=1, source_sha256=digest(video), review_method='human',
                  trials=[dict(id='hold', kind='no_loss', first_frame=1, last_frame=47)])
    labels.write_text(json.dumps(review))
    out = tmp_path / 'score.json'
    args = ['drop-warning-eval', str(video), str(timeline), str(raw), str(labels), '--out']
    evaluated = cli.invoke(app, [*args, str(out)])
    assert evaluated.exit_code == 0, evaluated.output
    assert "Marked loss geometry" not in evaluated.output
    report = json.loads(out.read_text())
    for name, source in [('source', video), ('timeline', timeline), ('detections', raw), ('review', labels)]:
        assert report[name + '_sha256'] == digest(source)
    details = cli.invoke(app, [*args, str(tmp_path / 'details.json'), '--show-issues'])
    assert details.exit_code == 0, details.output
    assert 'Unreviewed source frames (excluded): 0–0' in details.output
    assert 'Live counter: 0 recorded issues' in details.output
    assert 'Provisional diagnostic: 0 recorded issues' in details.output
    assert report['review_method'] == 'human'
    for signal in report['signals'].values():
        assert signal['scorable_no_loss_trial_count'] == 1
        assert signal['no_loss_false_alarm_count'] == 0
    for collision in (out, labels, raw, video, timeline):
        before = digest(collision)
        assert cli.invoke(app, [*args, str(collision)]).exit_code != 0
        assert digest(collision) == before

    new_out = tmp_path / 'unbound.json'
    labels.write_text(json.dumps(dict(review, source_sha256='0' * 64)))
    assert cli.invoke(app, [*args, str(new_out)]).exit_code != 0
    assert not new_out.exists()
    labels.write_text(json.dumps(review))
    raw.write_bytes(b'changed stream')
    assert cli.invoke(app, [*args, str(new_out)]).exit_code != 0
    assert not new_out.exists()


def test_drop_warning_eval_rejects_duplicate_keys_and_nonfinite_numbers(tmp_path):
    video = tmp_path / 'session.mp4'
    write_test_video(video, n_frames=12, fps=12)
    raw = tmp_path / 'detections.jsonl'
    raw.write_bytes(b'')

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    (tmp_path / 'analysis.json').write_text(json.dumps({'meta': dict(
        detector_binding_version=1, detector_source_sha256=digest(video),
        detector_detections_sha256=digest(raw), detector_detections_filename=raw.name)}))
    timeline = tmp_path / 'timeline.json'
    cli = CliRunner()
    live = cli.invoke(app, ['live', str(video), '--detections', str(raw), '--no-display',
                            '--drop-timeline', str(timeline), '--provisional-drops'])
    assert live.exit_code == 0, live.output
    labels = tmp_path / 'review.json'
    labels.write_text(json.dumps(dict(schema_version=1, source_sha256=digest(video),
                                      review_method='human',
                                      trials=[dict(id='hold', kind='no_loss', first_frame=1,
                                                   last_frame=10)], metadata={'ok': True})))
    args = ['drop-warning-eval', str(video), str(timeline), str(raw), str(labels), '--out']
    accepted = tmp_path / 'accepted-metadata.json'
    result = cli.invoke(app, [*args, str(accepted)])
    assert result.exit_code == 0, result.output
    assert json.loads(accepted.read_text())['review_sha256'] == digest(labels)

    for path, label in ((labels, 'review'), (timeline, 'timeline')):
        original = path.read_text()
        for extra, reason in (('{"x":1,"x":2}', 'duplicate JSON key'),
                              ('NaN', 'nonfinite JSON number'),
                              ('Infinity', 'nonfinite JSON number'),
                              ('1e999', 'nonfinite JSON number')):
            path.write_text(original.replace('{', '{"extra":' + extra + ',', 1))
            out = tmp_path / 'rejected-score.json'
            result = cli.invoke(app, [*args, str(out)])
            assert result.exit_code != 0
            assert reason in result.output
            assert label in result.output
            assert not out.exists()
        path.write_text(original)


def test_marks_evaluate_actual_live_first_fit_and_reject_malformed_review(tmp_path):
    from juggletrack.data.review import _source_frame_pts
    from juggletrack.sim import simulate_cascade
    from juggletrack.types import Arc

    sim = simulate_cascade(n_throws=10, drop_at_throw=7, fps=30, seed=2)
    video = tmp_path / 'source.mp4'
    write_test_video(video, n_frames=max(d.frame_idx for d in sim.detections)+1, size=(400, 200))
    raw = tmp_path / 'detections.jsonl'
    raw.write_text(''.join(d.model_dump_json()+'\n' for d in sim.detections))

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    (tmp_path / 'analysis.json').write_text(json.dumps({'meta': dict(
        detector_binding_version=1, detector_source_sha256=digest(video),
        detector_detections_sha256=digest(raw), detector_detections_filename=raw.name)}))
    timeline = tmp_path / 'timeline.json'
    cli = CliRunner()
    live = cli.invoke(app, ['live', str(video), '--detections', str(raw), '--no-display',
                            '--drop-timeline', str(timeline), '--provisional-drops'])
    assert live.exit_code == 0, live.output
    recorded = json.loads(timeline.read_text())
    start = next(row for row in recorded['provisional']['transitions'] if row['action'] == 'start')
    fit = Arc(id=0, **start['candidate']['support'])
    pts = _source_frame_pts(video)
    frames = [f for f, t in enumerate(pts) if fit.t_start <= t-pts[0] <= fit.t_end
              and f <= start['frame_idx'] and 0 <= fit.x_at(t-pts[0]) < 1
              and 0 <= fit.y_at(t-pts[0]) < 1]
    assert len(frames) >= 2
    marks = [dict(frame_idx=f, x_px=fit.x_at(pts[f]-pts[0])*400,
                  y_px=fit.y_at(pts[f]-pts[0])*200, radius_px=.1) for f in frames[:2]]
    trial = dict(id='flight', kind='loss', first_frame=0, last_frame=len(pts)-1,
                 onset_first_frame=start['frame_idx'], onset_last_frame=start['frame_idx'],
                 source_marks=marks)
    review = dict(schema_version=1, source_sha256=digest(video), review_method='human', trials=[trial])
    labels = tmp_path / 'review.json'
    labels.write_text(json.dumps(review))
    out = tmp_path / 'marked.json'
    args = ['drop-warning-eval', str(video), str(timeline), str(raw), str(labels), '--out']
    result = cli.invoke(app, [*args, str(out)])
    assert result.exit_code == 0, result.output
    details = cli.invoke(app, [*args, str(tmp_path / 'details.json'), '--show-issues'])
    assert details.exit_code == 0, details.output
    assert 'within onset bracket (issue minus onset' in details.output
    assert 'issue minus onset' not in result.output
    evidence = json.loads(out.read_text())['trials'][0]['provisional_source_evidence']
    assert evidence['source_width_px'] == 400 and evidence['source_height_px'] == 200
    assert evidence['starts'][0]['status'] == 'compatible'
    assert 'Marked loss geometry: 1 scorable trial(s), 0 unscorable trial(s).' in result.output
    assert 'Recorded starts in scorable trials:' in result.output
    assert all(row['distance_px'] < .001 for row in evidence['starts'][0]['marks'])

    marks[0]['x_px'] += 10
    labels.write_text(json.dumps(review))
    negative = tmp_path / 'contradictory.json'
    assert cli.invoke(app, [*args, str(negative)]).exit_code == 0
    evidence = json.loads(negative.read_text())['trials'][0]['provisional_source_evidence']
    assert evidence['starts'][0]['status'] == 'contradictory'
    assert evidence['starts'][0]['marks'][0]['distance_px'] > 9.9

    # Reject review coordinates against decoded source dimensions, regardless of
    # a review's claim about the image size. Never leave a partial report.
    review.update(source_width_px=9999)
    for bad in (dict(marks[0], x_px=400), dict(marks[0], radius_px=-1),
                dict(marks[0], frame_idx=True)):
        trial['source_marks'] = [bad]
        labels.write_text(json.dumps(review))
        rejected = tmp_path / 'invalid.json'
        assert cli.invoke(app, [*args, str(rejected)]).exit_code != 0
        assert not rejected.exists()


def test_marked_summary_reports_no_starts_and_unavailable_telemetry(tmp_path):
    video = tmp_path / 'session.mp4'
    write_test_video(video, n_frames=12, fps=12)
    raw = tmp_path / 'detections.jsonl'
    raw.write_bytes(b'')

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    (tmp_path / 'analysis.json').write_text(json.dumps({'meta': dict(
        detector_binding_version=1, detector_source_sha256=digest(video),
        detector_detections_sha256=digest(raw), detector_detections_filename=raw.name)}))
    timeline = tmp_path / 'timeline.json'
    cli = CliRunner()
    live = cli.invoke(app, ['live', str(video), '--detections', str(raw), '--no-display',
                           '--drop-timeline', str(timeline), '--provisional-drops'])
    assert live.exit_code == 0, live.output
    labels = tmp_path / 'review.json'
    labels.write_text(json.dumps(dict(
        schema_version=1, source_sha256=digest(video), review_method='human',
        trials=[dict(id='source-loss', kind='loss', first_frame=0, last_frame=11,
                     onset_first_frame=5, onset_last_frame=6,
                     source_marks=[dict(frame_idx=f, x_px=100, y_px=100, radius_px=2)
                                   for f in (2, 4)])])))
    args = ['drop-warning-eval', str(video), str(timeline), str(raw), str(labels), '--out']
    out = tmp_path / 'no-starts.json'
    result = cli.invoke(app, [*args, str(out)])
    assert result.exit_code == 0, result.output
    assert 'Marked loss geometry: 1 scorable trial(s), 0 unscorable trial(s).' in result.output
    assert ('Recorded starts in scorable trials: 0 compatible, 0 contradictory, 0 inconclusive.'
            in result.output)
    evidence = json.loads(out.read_text())['trials'][0]['provisional_source_evidence']
    assert evidence['recorded_start_count'] == 0

    recorded = json.loads(timeline.read_text())
    del recorded['provisional']
    timeline.write_text(json.dumps(recorded))
    out = tmp_path / 'unavailable.json'
    result = cli.invoke(app, [*args, str(out)])
    assert result.exit_code == 0, result.output
    assert 'Marked loss geometry: 0 scorable trial(s), 1 unscorable trial(s).' in result.output
    assert ('Recorded starts in scorable trials: 0 compatible, 0 contradictory, 0 inconclusive.'
            in result.output)
    evidence = json.loads(out.read_text())['trials'][0]['provisional_source_evidence']
    assert evidence['status_counts'] is None


def test_assisted_replay_requires_verified_parent_and_preserves_raw_gate(tmp_path):
    video = tmp_path / 'practice.mp4'
    write_test_video(video, n_frames=48, fps=12)
    raw = tmp_path / 'detections.jsonl'
    raw.write_bytes(b'')
    edited = tmp_path / 'edited.jsonl'
    edited.write_text('{"frame_idx":12,"t":1,"x":0.5,"y":0.1}\n')
    timeline = tmp_path / 'timeline.json'
    labels = tmp_path / 'review.json'
    report = tmp_path / 'report.json'

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    labels.write_text(json.dumps(dict(
        schema_version=1, source_sha256=digest(video), review_method='human',
        trials=[dict(id='quiet', kind='no_loss', first_frame=1, last_frame=47)])))
    cli = CliRunner()
    live = cli.invoke(app, ['live', str(video), '--detections', str(edited), '--no-display',
                            '--drop-timeline', str(timeline), '--provisional-drops'])
    assert live.exit_code == 0, live.output
    args = ['drop-warning-eval', str(video), str(timeline), str(edited), str(labels),
            '--out', str(report)]
    assisted = [*args, '--parent-detections', str(raw)]
    assert cli.invoke(app, args).exit_code != 0
    assert cli.invoke(app, assisted).exit_code != 0
    meta = dict(detector_binding_version=1, detector_source_sha256=digest(video),
                detector_detections_sha256=digest(raw), detector_detections_filename=raw.name)
    analysis = tmp_path / 'analysis.json'
    analysis.write_text(json.dumps({'meta': dict(meta, detector_source_sha256='0' * 64)}))
    assert cli.invoke(app, assisted).exit_code != 0
    analysis.write_text(json.dumps({'meta': meta}))
    raw.write_bytes(b'\n')
    assert cli.invoke(app, assisted).exit_code != 0
    raw.write_bytes(b'')
    original = edited.read_bytes()
    edited.write_bytes(original + b'\n')
    assert cli.invoke(app, assisted).exit_code != 0
    edited.write_bytes(original)
    assert not report.exists()
    complete = timeline.read_bytes()
    timeline.write_text(json.dumps(dict(json.loads(complete), frames_processed=12)))
    short = cli.invoke(app, assisted)
    assert short.exit_code != 0 and 'cover all changed frames' in short.output
    timeline.write_bytes(complete)
    result = cli.invoke(app, assisted)
    assert result.exit_code == 0, result.output
    assert 'Reviewer-assisted replay' in result.output
    score = json.loads(report.read_text())
    assert score['purpose'] == 'reviewer_assisted_warning_comparison'
    assert score['detections_sha256'] == digest(edited)
    assert score['source_sha256'] == digest(video)
    audit = score['assisted_comparison']
    assert audit['parent_detections_sha256'] == digest(raw)
    assert audit['edited_binding'] == 'unbound'
    assert audit['changed_frames'] == [dict(frame_idx=12, order_only=False, before=[], after=[
        dict(frame_idx=12, t=1., x=.5, y=.1, w=0., h=0., confidence=1.)])]
    assert json.loads(timeline.read_text())['detector_source_binding'] == 'unbound'
    assert cli.invoke(app, assisted).exit_code != 0
