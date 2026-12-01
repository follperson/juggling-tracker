import copy
import json
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.prefix_gallery import export_prefix_review
from juggletrack.pipeline.prefix_review import PrefixReview, apply_prefix_review
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.video.reader import VideoReader
from tests.helpers import write_test_video
from tests.test_source_review import known_pts


class _GalleryScripts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_script = False
        self.scripts = []

    def handle_starttag(self, tag, attrs):
        if tag == 'script':
            self.in_script = True

    def handle_endtag(self, tag):
        if tag == 'script':
            self.in_script = False

    def handle_data(self, text):
        if self.in_script:
            self.scripts.append(text)


def _run_gallery_script(page, assertions):
    """Run exported page startup and real handlers against a small DOM seam."""
    if not shutil.which('node'):
        pytest.skip('node unavailable')
    parser = _GalleryScripts()
    parser.feed(page)
    dom = r'''const elements = {};
function element() {
  return {
    value: '0', checked: false, style: {}, children: [],
    append(...items) { this.children.push(...items); },
    replaceChildren(...items) { this.children = items; },
    setAttribute(key, value) { this[key] = value; },
    click() {}
  };
}
global.document = {
  getElementById(id) { return elements[id] ??= element(); },
  createElement: element
};
'''
    return subprocess.run(['node', '-e', dom+'\n'.join(parser.scripts)+'\n'+assertions],
                          check=True, capture_output=True, text=True).stdout


@pytest.fixture
def case(tmp_path):
    video, report = tmp_path/'raw.mp4', tmp_path/'report.json'
    write_test_video(video, n_frames=6, fps=10, size=(80, 60))
    hashes = dict(video=sha256_file(video), primary='b'*64, proposals='c'*64)
    row = dict(source='supplemental_prefix', fit=dict(id=0, t_start=0., t_end=.1, ay=1., by=-.1,
                   cy=.5, bx=0., cx=.5, n_points=3, rmse=0.), evidence={}, x=.5, hand_line_y=.5,
               estimated_event_t=.1, issued_t=.5, issued_frame=5, phase='feed')
    raw = dict(confirmations=[row])
    data = apply_prefix_review(raw, hashes)
    data['inputs'] = dict(source_sha256=hashes['video'], frames=6, first_source_pts_s=0.,
                          primary={'detections_sha256': hashes['primary']},
                          proposals={'detections_sha256': hashes['proposals']})
    report.write_text(json.dumps(data))
    return video, report, data, raw, hashes


def test_native_consecutive_context_separate_issue_and_decision_roundtrip(case, tmp_path, monkeypatch):
    video, report, data, raw, hashes = case
    known_pts(monkeypatch, [0, .04, .1, .18, .31, .5])
    out = tmp_path/'review'
    result = export_prefix_review(video, report, out, before=.07, after=.09)
    entry = result['candidates'][0]
    assert entry['context_frames'] == [1, 3]
    assert [r['frame_idx'] for r in entry['frames']] == [1, 2, 3, 5]
    assert entry['candidate']['issued_t'] == .5
    assert result['review']['decisions'][0]['outcome'] == 'unreviewed'
    with VideoReader(video) as reader:
        source = list(reader.frames())[2][2]
    assert np.array_equal(source, cv2.imread(str(out/'frames/frame_00000002.png')))
    review = copy.deepcopy(result['review'])
    review['review_method'] = 'human'
    review['decisions'][0]['outcome'] = 'retained'
    assert apply_prefix_review(raw, hashes, PrefixReview.model_validate(review))['catches_total'] == 1
    page = (out/'index.html').read_text()
    assert 'Save decisions JSON' in page and 'isolated issue frame outside context' in page
    assert data['prefix_review'] == result['review']


@pytest.mark.parametrize('fault', ['source', 'id', 'candidate', 'duplicate', 'missing', 'outcome',
                                  'method', 'clock', 'frame', 'contact', 'shifted_contact'])
def test_reject_inconsistent_inputs(case, tmp_path, fault):
    video, report, data, _, _ = case
    if fault == 'source':
        data['inputs']['source_sha256'] = 'd'*64
    elif fault == 'id':
        data['prefix_review']['input_id'] = 'e'*64
    elif fault == 'candidate':
        data['prefix_candidates'][0]['fit']['t_start'] = .05
    elif fault == 'duplicate':
        data['prefix_review']['decisions'] *= 2
    elif fault == 'missing':
        data['prefix_review']['decisions'] = []
    elif fault == 'outcome':
        data['prefix_review']['decisions'][0]['outcome'] = 'yes'
    elif fault == 'method':
        data['prefix_review']['decisions'][0]['outcome'] = 'retained'
        data['prefix_candidates'][0]['review_outcome'] = 'retained'
    elif fault == 'clock':
        data['inputs']['first_source_pts_s'] = 3
    elif fault == 'frame':
        data['prefix_candidates'][0]['issued_frame'] = 4
    elif fault == 'shifted_contact':
        data['prefix_candidates'][0]['estimated_event_t'] += .1
    else:
        data['prefix_candidates'][0]['estimated_event_t'] = float('nan')
    report.write_text(json.dumps(data))
    original = report.read_bytes()
    with pytest.raises(ValueError):
        export_prefix_review(video, report, tmp_path/'bad')
    assert not (tmp_path/'bad').exists()
    assert report.read_bytes() == original


def test_cli_and_input_protection(case, tmp_path):
    video, report, _, _, _ = case
    runner = CliRunner()
    args = ['prefix-review', str(video), str(report), '--before', '.1', '--after', '.1']
    result = runner.invoke(app, [*args, '--out', str(tmp_path/'review')])
    assert result.exit_code == 0, result.output
    assert '1 prefix candidates' in result.output
    original = report.read_bytes()
    assert runner.invoke(app, [*args, '--out', str(report)]).exit_code == 2
    assert report.read_bytes() == original
    assert runner.invoke(app, [*args, '--out', str(tmp_path/'review')]).exit_code == 2
    result = runner.invoke(app, [*args, '--out', str(tmp_path/'small'), '--max-frames', '1'])
    assert result.exit_code == 2 and not (tmp_path/'small').exists()


def test_browser_load_validation_rejects_wrong_partial_and_duplicate_reviews(case, tmp_path):
    video, report, _, _, _ = case
    export_prefix_review(video, report, tmp_path/'review')
    page = (tmp_path/'review/index.html').read_text()
    _run_gallery_script(page, '''
validated(data.review);
for (const change of [v => v.input_id = 'a'.repeat(64), v => v.decisions = [],
    v => v.decisions.push(v.decisions[0]), v => v.decisions[0].outcome = 'retained',
    v => v.decisions[0].outcome = 'yes']) {
  const v = structuredClone(data.review);
  change(v);
  let rejected = false;
  try { validated(v); } catch (e) { rejected = true; }
  if (!rejected) throw Error('accepted invalid review');
}
const v = structuredClone(data.review);
v.review_method = 'human';
v.decisions[0].outcome = 'uncertain';
validated(v);
$('marks').checked = true;
for (let i = 0; i < data.candidates[0].frames.length; i++) {
  $('seek').value = i;
  $('seek').oninput();
}
''')


@pytest.mark.parametrize('phase', [0, 1])
def test_parent_native_gallery_keeps_sample_identity_and_marks_skipped_frames(tmp_path, phase):
    from juggletrack.data.review import _source_frame_pts
    from juggletrack.data.sample_video import sample_video

    parent = tmp_path/'parent.mp4'
    write_test_video(parent, n_frames=10, fps=10, size=(80, 60))
    sample_dir = tmp_path/'sample'
    receipt = sample_video(parent, sample_dir, stride=2, phase=phase)
    video = sample_dir/'video.mp4'
    hashes = dict(video=sha256_file(video), primary='b'*64, proposals='c'*64)
    pts = _source_frame_pts(video)
    row = dict(source='supplemental_prefix',
               fit=dict(id=0, t_start=0., t_end=pts[2], bx=0., cx=.5, ay=1., by=-pts[1],
                        cy=.5, n_points=3, rmse=0.), x=.5, hand_line_y=.5,
               evidence=dict(supplemental_frames=[0, 1, 2]), estimated_event_t=pts[1],
               issued_t=pts[4], issued_frame=4, phase='feed')
    data = apply_prefix_review(dict(confirmations=[row]), hashes)
    data['inputs'] = dict(source_sha256=hashes['video'], frames=len(pts), first_source_pts_s=pts[0],
                         primary={'detections_sha256': hashes['primary']},
                         proposals={'detections_sha256': hashes['proposals']})
    report = tmp_path/'report.json'
    report.write_text(json.dumps(data))
    out = tmp_path/'parent-review'
    args = ['prefix-review', str(video), str(report), '--parent-video', str(parent),
            '--sample-receipt', str(sample_dir/'frames.json'), '--out', str(out),
            '--before', '.1', '--after', '.1']
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    manifest = json.loads((out/'manifest.json').read_text())
    entry = manifest['candidates'][0]
    _run_gallery_script((out/'index.html').read_text(), '''
const expected = `1: contact ${data.candidates[0].review_contact_t.toFixed(3)}s`;
if ($('candidate').children[0].textContent !== expected) {
  throw Error('candidate dropdown disagrees with parent contact clock');
}
''')
    assert manifest['review'] == data['prefix_review']
    assert manifest['source_sha256'] == sha256_file(parent)
    assert entry['review_contact_t'] == pytest.approx(pts[1]+receipt['source_session_offset_s'])
    assert entry['review_issue_frame'] == 8+phase
    assert entry['context_frames'] == [1+phase, 3+phase]
    assert [f['frame_idx'] for f in entry['frames']] == [1+phase, 2+phase, 3+phase, 8+phase]
    for frame in entry['frames']:
        assert frame['sample_observation'] == ((frame['frame_idx']-phase) % 2 == 0)
        assert not frame['candidate_support'] or frame['sample_observation']
    known = dict(data['prefix_review'])
    known['review_method'] = 'human'
    known['decisions'][0]['outcome'] = 'retained'
    assert apply_prefix_review(dict(confirmations=[row]), hashes,
                               PrefixReview.model_validate(known))['catches_total'] == 1
    saved = (out/'manifest.json').read_bytes()
    assert CliRunner().invoke(app, args).exit_code == 2
    assert (out/'manifest.json').read_bytes() == saved


def test_parent_options_must_be_paired(case, tmp_path):
    video, report, _, _, _ = case
    with pytest.raises(ValueError, match='both'):
        export_prefix_review(video, report, tmp_path/'bad', parent_video=video)
    assert not (tmp_path/'bad').exists()


def test_overlapping_candidates_decode_and_write_union_only_once(case, tmp_path, monkeypatch):
    video, report, data, raw, hashes = case
    second = copy.deepcopy(raw['confirmations'][0])
    second.update(estimated_event_t=.2, evidence={'supplemental_frames': [2]})
    second['fit'].update(t_start=.1, t_end=.2)
    raw['confirmations'].append(second)
    updated = apply_prefix_review(raw, hashes)
    updated['inputs'] = data['inputs']
    report.write_text(json.dumps(updated))
    original = video.read_bytes(), report.read_bytes()
    decoded, written = [], []
    frames, imwrite = VideoReader.frames, cv2.imwrite

    def counted(reader):
        decoded.append(True)
        yield from frames(reader)

    def save(path, image):
        written.append(Path(path).name)
        return imwrite(path, image)

    monkeypatch.setattr(VideoReader, 'frames', counted)
    monkeypatch.setattr(cv2, 'imwrite', save)
    out = tmp_path/'shared'
    manifest = export_prefix_review(video, report, out, before=.1, after=.1)
    assert len(decoded) == 1
    assert written == [f'frame_{i:08d}.png' for i in (0, 1, 2, 3, 5)]
    assert len(list(out.rglob('*.png'))) == 5
    first, second = manifest['candidates']
    for entry in (first, second):
        native = json.loads((out/entry['directory']/'manifest.json').read_text())
        assert native['target_t'] == entry['review_contact_t']
        assert 'Source frame review' in (out/entry['directory']/'index.html').read_text()
        for frame in entry['frames']:
            path = out/entry['directory']/frame['image']
            assert sha256_file(path) == frame['image_sha256']
    shared_a = next(f for f in first['frames'] if f['frame_idx'] == 2)
    shared_b = next(f for f in second['frames'] if f['frame_idx'] == 2)
    assert (out/first['directory']/shared_a['image']).resolve() == (
        out/second['directory']/shared_b['image']).resolve()
    assert (video.read_bytes(), report.read_bytes()) == original


@pytest.mark.parametrize('field', ['estimated_event_t', 'issued_t', 't_start', 't_end'])
@pytest.mark.parametrize('value', [None, float('nan'), float('inf'), '0.1', 'missing'])
def test_missing_and_nonfinite_candidate_times_rejected(case, tmp_path, field, value):
    from juggletrack.pipeline.prefix_review import _digest

    video, report, data, _, _ = case
    row = data['prefix_candidates'][0]
    target = row['fit'] if field.startswith('t_') else row
    if value == 'missing':
        target.pop(field)
    else:
        target[field] = value
    # Keep identity internally consistent so finite-time validation is exercised.
    try:
        row['candidate_id'] = _digest([data['prefix_review']['input_id'], row['fit'], row['evidence']])
    except ValueError:
        pass  # Nonfinite fit values are rejected during identity canonicalization.
    data['prefix_review']['decisions'][0]['candidate_id'] = row['candidate_id']
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        export_prefix_review(video, report, tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


def test_shared_frame_write_failure_cleans_everything_and_preserves_inputs(case, tmp_path, monkeypatch):
    video, report, _, _, _ = case
    original = video.read_bytes(), report.read_bytes()
    write = cv2.imwrite
    count = 0

    def fail(path, image):
        nonlocal count
        count += 1
        if count == 2:
            return False
        return write(path, image)

    monkeypatch.setattr(cv2, 'imwrite', fail)
    with pytest.raises(OSError, match='could not write'):
        export_prefix_review(video, report, tmp_path/'failed')
    assert not (tmp_path/'failed').exists()
    assert (video.read_bytes(), report.read_bytes()) == original


def test_shared_frame_source_change_rejected_and_cleaned(case, tmp_path, monkeypatch):
    video, report, _, _, _ = case
    original = video.read_bytes(), report.read_bytes()
    calls = 0

    def changed(path):
        nonlocal calls
        if path == video:
            calls += 1
            if calls == 2:
                return '0'*64
        return sha256_file(path)

    monkeypatch.setattr('juggletrack.data.native_frames.sha256_file', changed)
    with pytest.raises(ValueError, match='source changed during'):
        export_prefix_review(video, report, tmp_path/'failed')
    assert not (tmp_path/'failed').exists()
    assert (video.read_bytes(), report.read_bytes()) == original


def test_fit_marker_uses_local_fit_time_with_parent_offset(case, tmp_path):
    from juggletrack.types import Arc

    if not shutil.which('node'):
        pytest.skip('node unavailable')
    video, report, _, _, _ = case
    out = tmp_path/'review'
    export_prefix_review(video, report, out)
    page = (out/'index.html').read_text()
    arc = Arc(id=1, t_start=16.505, t_end=17., ay=2.3, by=-.8, cy=.5,
              bx=-.27, cx=.407, n_points=8, rmse=.01)
    sample_t, offset = 16.705, .03327777777777778
    e = dict(candidate={'fit': arc.model_dump(), 'estimated_event_t': sample_t},
             directory='candidate-001', review_contact_t=sample_t+offset,
             review_issue_frame=10, context_frames=[0, 10],
             frames=[dict(frame_idx=3, source_pts_s=sample_t+offset, t=sample_t+offset,
                          sample_t=sample_t, image='test.png', sample_observation=False,
                          candidate_support=False)])
    actual = json.loads(_run_gallery_script(page,
        f"data.candidates[0] = {json.dumps(e)};\n"+'''
$('marks').checked = true;
$('seek').value = 0;
showFrame();
const result = {x: $('center').cx, y: $('center').cy, note: $('fitnote').textContent};
data.candidates[0].frames[0].sample_t = data.candidates[0].candidate.fit.t_start - .01;
showFrame();
result.hiddenBefore = $('center').style.display;
data.candidates[0].frames[0].sample_t = data.candidates[0].candidate.fit.t_end + .01;
showFrame();
result.hiddenAfter = $('center').style.display;
console.log(JSON.stringify(result));
'''))
    assert actual['x'] == pytest.approx(arc.x_at(sample_t))
    assert actual['y'] == pytest.approx(arc.y_at(sample_t))
    assert actual['hiddenBefore'] == actual['hiddenAfter'] == 'none'
    assert 'Interpolated fit on parent-only frame' in actual['note']


def test_empty_report_disables_frame_controls_and_hides_stage(case, tmp_path):
    video, report, data, _, hashes = case
    empty = apply_prefix_review(dict(confirmations=[]), hashes)
    empty['inputs'] = data['inputs']
    report.write_text(json.dumps(empty))
    out = tmp_path/'empty'
    manifest = export_prefix_review(video, report, out)
    assert manifest['candidates'] == []
    assert list(out.rglob('*.png')) == []
    page = (out/'index.html').read_text()
    assert 'aria-label="Selected source frame"' in page
    _run_gallery_script(page, '''
for (const id of ['outcome', 'candidate', 'prev', 'play', 'next', 'seek', 'marks']) {
  if (!$(id).disabled) throw Error('enabled empty control ' + id);
}
if ($('stage').style.display !== 'none') throw Error('empty image stage still visible');
$('marks').onchange();
''')
