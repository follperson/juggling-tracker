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
    report = json.loads(out.read_text())
    for name, source in [('source', video), ('timeline', timeline), ('detections', raw), ('review', labels)]:
        assert report[name + '_sha256'] == digest(source)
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
