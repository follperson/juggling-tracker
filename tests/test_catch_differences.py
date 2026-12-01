"""Exercise source-bound comparison through the public CLI without mocking video I/O."""
import hashlib
import json

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.review import _source_frame_pts
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.types import Arc, Detection, Run, SessionResult, TimedCatch
from tests.helpers import write_test_video


def flight(ident=4, start=0., bx=.2):
    return Arc(id=ident, t_start=start, t_end=start+1., ay=1.2, by=-1.2,
               cy=.5, bx=bx, cx=.3, n_points=11, rmse=0.)


def session(arc=None):
    if arc is None:
        return SessionResult()
    return SessionResult(arcs=[arc], hand_line_y=.5, runs=[Run(
        start_t=arc.t_start, end_t=arc.t_end, arc_ids=[arc.id], throws=1, catches=1)])


@pytest.fixture
def inputs(tmp_path):
    video = tmp_path/'source.mp4'
    write_test_video(video, n_frames=31, fps=10., size=(320, 240))
    times = _source_frame_pts(video)
    arc = flight()
    points = [Detection(frame_idx=i, t=t-times[0], x=arc.x_at(t-times[0]),
                        y=arc.y_at(t-times[0])) for i, t in enumerate(times[:11])]
    return video, times, points, tmp_path/'primary', tmp_path/'alternate'


def write_run(directory, video, times, result, points):
    directory.mkdir(exist_ok=True)
    stream = directory/'detections.jsonl'
    save_detections_jsonl(points, stream)
    result = result.model_copy(deep=True)
    result.meta.update(detector_binding_version=1, detector_source_sha256=sha256_file(video),
                       detector_detections_filename=stream.name,
                       detector_detections_sha256=sha256_file(stream), frames_decoded=len(times),
                       width=320, height=240)
    (directory/'analysis.json').write_text(result.model_dump_json(indent=2))


def prepare(inputs, primary=None, alternate=None, primary_points=None, alternate_points=None):
    video, times, points, p, a = inputs
    primary_points = ([d.model_copy(update={'confidence': .9, 'x': d.x+2/320}) for d in points]
                      if primary_points is None else primary_points)
    write_run(p, video, times, primary or session(), primary_points)
    write_run(a, video, times, alternate or session(flight()),
              points if alternate_points is None else alternate_points)


def invoke(inputs, out):
    video, _, _, p, a = inputs
    return CliRunner().invoke(app, ['review-catch-differences', str(video),
                                   '--primary', str(p), '--alternate', str(a), '--out', str(out)])


def test_normal_cli_zero_primary_queues_two_source_witnesses_without_mutating_runs(inputs, tmp_path):
    prepare(inputs)
    video, times, _, p, a = inputs
    original = {path: path.read_bytes() for d in (p, a) for path in d.iterdir()}
    out = tmp_path/'nested'/'review.json'
    result = invoke(inputs, out)
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    assert report['kind'] == 'catch_difference_review'
    assert report['source_sha256'] == sha256_file(video)
    assert report['frames_decoded'] == len(times) == 31
    assert report['primary']['reported_catches'] == 0
    assert report['alternate']['reported_catches'] == 1
    assert report['candidate_count'] == 1
    candidate, = report['candidates']
    assert candidate['arc']['id'] == candidate['event']['arc_id'] == 4
    for stream in ('primary', 'alternate'):
        for phase in ('ascending', 'descending'):
            evidence = candidate['witnesses'][stream][phase]
            assert evidence['supported'] and len(evidence['points']) >= 3
            assert evidence['extent_px'] >= report['tolerance_px']
            for point in evidence['points']:
                assert point['source_pts_s'] == times[point['frame_idx']]
    assert all(path.read_bytes() == payload for path, payload in original.items())


@pytest.mark.parametrize('accepted', [flight(), flight(8, .3), flight(8, .1, -.2)],
                         ids=['same-flight', 'shifted-same-direction', 'near-opposite-landing'])
def test_duplicates_and_near_collisions_with_primary_abstain(inputs, tmp_path, accepted):
    prepare(inputs, primary=session(accepted))
    out = tmp_path/'review.json'
    result = invoke(inputs, out)
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    assert report['candidates'] == []
    assert report['rejected'] == {'conflicts_with_primary': 1}


@pytest.mark.parametrize('weak_stream', ['primary', 'alternate'])
@pytest.mark.parametrize('weakness', ['no-fall', 'repeated-frames', 'wrong-position'])
def test_each_detector_must_independently_witness_both_phases(inputs, tmp_path, weak_stream, weakness):
    points = inputs[2]
    if weakness == 'no-fall':
        weak = points[:6]
    elif weakness == 'repeated-frames':
        weak = [points[0]]*6 + points[6:]
    else:
        weak = [d.model_copy(update={'x': d.x+.15}) for d in points]
    prepare(inputs, **{f'{weak_stream}_points': weak})
    out = tmp_path/'review.json'
    result = invoke(inputs, out)
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    assert report['candidates'] == []
    assert report['rejected'] == {'insufficient_rise_or_fall': 1}


def test_negligible_horizontal_travel_is_not_a_crossing_candidate(inputs, tmp_path):
    arc = flight(bx=.001)
    points = [d.model_copy(update={'x': arc.x_at(d.t)}) for d in inputs[2]]
    prepare(inputs, alternate=session(arc), alternate_points=points)
    out = tmp_path/'review.json'
    assert invoke(inputs, out).exit_code == 0
    assert json.loads(out.read_text())['rejected'] == {'insufficient_horizontal_travel': 1}


@pytest.mark.parametrize('corruption', ['stream-hash', 'source-hash', 'off-clock', 'frame-range'])
def test_content_and_source_clock_corruption_fail_without_overwriting_report(inputs, tmp_path, corruption):
    prepare(inputs)
    directory = inputs[4]
    analysis = directory/'analysis.json'
    data = json.loads(analysis.read_text())
    if corruption == 'stream-hash':
        data['meta']['detector_detections_sha256'] = '0'*64
    elif corruption == 'source-hash':
        data['meta']['detector_source_sha256'] = '0'*64
    else:
        points = inputs[2].copy()
        points[0] = points[0].model_copy(update={'t': .025} if corruption == 'off-clock'
                                               else {'frame_idx': 999})
        stream = directory/'detections.jsonl'
        save_detections_jsonl(points, stream)
        data['meta']['detector_detections_sha256'] = hashlib.sha256(stream.read_bytes()).hexdigest()
    analysis.write_text(json.dumps(data))
    out = tmp_path/'review.json'
    out.write_bytes(b'previous report')
    result = invoke(inputs, out)
    assert result.exit_code == 2, result.output
    assert out.read_bytes() == b'previous report'
    assert not list(tmp_path.glob('tmp*'))


@pytest.mark.parametrize('destination', ['video', 'analysis', 'detections', 'hardlink', 'directory'])
def test_output_cannot_replace_any_source_even_through_a_hardlink(inputs, tmp_path, destination):
    prepare(inputs)
    video, _, _, p, _ = inputs
    target = {'video': video, 'analysis': p/'analysis.json',
              'detections': p/'detections.jsonl', 'directory': p}.get(destination)
    if destination == 'hardlink':
        target = tmp_path/'alias.json'
        target.hardlink_to(p/'analysis.json')
    originals = {path: path.read_bytes() for path in (video, p/'analysis.json', p/'detections.jsonl')}
    result = invoke(inputs, target)
    assert result.exit_code == 2, result.output
    assert all(path.read_bytes() == payload for path, payload in originals.items())


def test_conflicting_alternate_flights_are_both_ambiguous(inputs, tmp_path):
    first, second = flight(), flight(9, .1, -.2)
    alternate = SessionResult(arcs=[first, second], hand_line_y=.5, runs=[
        Run(start_t=0., end_t=1.1, arc_ids=[4, 9], throws=2, catches=2)])
    points = [*inputs[2], *[Detection(frame_idx=i, t=t-inputs[1][0],
              x=second.x_at(t-inputs[1][0]), y=second.y_at(t-inputs[1][0]))
              for i, t in enumerate(inputs[1]) if .1 <= t-inputs[1][0] <= 1.1]]
    prepare(inputs, alternate=alternate, primary_points=[
        d.model_copy(update={'confidence': .9, 'x': d.x+2/320}) for d in points], alternate_points=points)
    out = tmp_path/'review.json'
    result = invoke(inputs, out)
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    assert report['candidates'] == []
    assert report['rejected'] == {'ambiguous_alternate_pair': 2}


def test_identical_detector_stream_is_one_witness_and_cannot_add_catches(inputs, tmp_path):
    prepare(inputs, primary_points=inputs[2])
    out = tmp_path/'review.json'
    result = invoke(inputs, out)
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())['candidates'] == []


def test_analytic_landing_beyond_decoded_source_abstains_even_with_two_phases(inputs, tmp_path):
    arc = flight(start=2.).model_copy(update={'by': -1.26})
    times = inputs[1]
    points = [Detection(frame_idx=i, t=t-times[0], x=arc.x_at(t-times[0]),
                        y=arc.y_at(t-times[0])) for i, t in enumerate(times) if i >= 20]
    prepare(inputs, alternate=session(arc), primary_points=[
        d.model_copy(update={'confidence': .9, 'x': d.x+2/320}) for d in points], alternate_points=points)
    out = tmp_path/'review.json'
    result = invoke(inputs, out)
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    assert report['alternate']['reported_catches'] == 1
    assert report['candidates'] == []


def test_reported_motion_clock_outside_source_abstains_despite_valid_crossing(inputs, tmp_path):
    arc = flight()
    alternate = session(arc)
    alternate.catches = [TimedCatch(t=3.2, x=.5, arc_id=arc.id, crossing_t=1.,
                                     crossing_x=arc.x_at(1.), timing_source='ball_motion')]
    prepare(inputs, alternate=alternate)
    out = tmp_path/'review.json'
    result = invoke(inputs, out)
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    assert report['alternate']['reported_catches'] == 1
    assert report['candidates'] == []


@pytest.mark.parametrize('difference', ['confidence-only', 'outside-flight', 'only-two-local-frames'])
def test_local_copies_do_not_become_independent_witnesses(inputs, tmp_path, difference):
    points = inputs[2]
    if difference == 'confidence-only':
        primary_points = [d.model_copy(update={'confidence': .4}) for d in points]
    elif difference == 'outside-flight':
        primary_points = [*points, Detection(frame_idx=20, t=2., x=.8, y=.8)]
    else:
        primary_points = [d.model_copy(update={'x': d.x+2/320}) if i < 2 else d
                          for i, d in enumerate(points)]
    prepare(inputs, primary_points=primary_points)
    out = tmp_path/'review.json'
    result = invoke(inputs, out)
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    assert report['primary']['detections_sha256'] != report['alternate']['detections_sha256']
    assert report['candidates'] == []


def test_export_catch_review_uses_report_source_frames_and_primary_analysis(inputs, tmp_path):
    from html.parser import HTMLParser

    class ManifestParser(HTMLParser):
        def handle_starttag(self, tag, attrs):
            self.in_manifest = tag == 'script' and dict(attrs).get('id') == 'data'

        def handle_data(self, data):
            if self.in_manifest:
                self.manifest = json.loads(data)

        def handle_endtag(self, tag):
            self.in_manifest = False

    video, times, _, primary, _ = inputs
    prepare(inputs)
    report = tmp_path / 'report.json'
    assert invoke(inputs, report).exit_code == 0
    folder = tmp_path / 'decisions'
    args = ['catch-review-page', str(video), str(report), '--primary-analysis',
            str(primary / 'analysis.json'), '--out', str(folder)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    parser = ManifestParser()
    parser.in_manifest = False
    parser.feed((folder / 'index.html').read_text())
    m = parser.manifest
    assert m['primary_count'] == 0 and m['report_sha256'] == sha256_file(report)
    candidate, = m['candidates']
    assert m['frames'][str(candidate['nearest'])]['pts'] == times[10]
    assert all((folder / 'frames' / f'{idx}.jpg').exists() for idx in candidate['frames'])
    # A retry cannot replace an existing review folder.
    assert CliRunner().invoke(app, args).exit_code != 0
    assert (folder / 'index.html').is_file()


@pytest.mark.parametrize('mutation', ['primary', 'source', 'arc', 'clock'])
def test_invalid_catch_review_inputs_leave_no_output(inputs, tmp_path, mutation):
    video, _, _, primary, _ = inputs
    prepare(inputs)
    report = tmp_path / 'report.json'
    assert invoke(inputs, report).exit_code == 0
    data = json.loads(report.read_text())
    if mutation == 'primary':
        data['primary']['analysis_sha256'] = '0'*64
    elif mutation == 'source':
        data['source_sha256'] = '0'*64
    elif mutation == 'arc':
        data['candidates'][0]['event']['arc_id'] += 1
    else:
        data['source_pts_offset_s'] += .01
    report.write_text(json.dumps(data))
    folder = tmp_path / 'review'
    result = CliRunner().invoke(app, ['catch-review-page', str(video), str(report),
        '--primary-analysis', str(primary/'analysis.json'), '--out', str(folder)])
    assert result.exit_code != 0 and not folder.exists()
