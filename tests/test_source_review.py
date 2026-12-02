import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.review import export_source_review
from juggletrack.video.reader import VideoReader
from tests.helpers import cli_words, write_test_video


@pytest.fixture()
def video(tmp_path):
    path = tmp_path / 'raw.mp4'
    write_test_video(path, n_frames=6, fps=10, size=(80, 60))
    return path


def known_pts(monkeypatch, pts):
    """Exact ffprobe stream-clock metadata; real native pixels still decode."""
    from types import SimpleNamespace

    original_frames = VideoReader.frames

    def frames(reader):
        for idx, _, frame in original_frames(reader):
            yield idx, pts[idx] - pts[0], frame

    monkeypatch.setattr(VideoReader, 'frames', frames)
    monkeypatch.setattr('subprocess.run', lambda *a, **kw: SimpleNamespace(stdout=json.dumps({
        'streams': [{'time_base': '1/1000'}],
        'frames': [{'pts': round(t * 1000)} for t in pts],
    })))


def test_irregular_pts_nonzero_epoch_and_native_pixels(video, tmp_path, monkeypatch):
    known_pts(monkeypatch, [2, 2.04, 2.09, 2.17, 2.21, 2.32])
    out = tmp_path / 'review'
    result = export_source_review(video, out, at=.17, before=.08, after=.04)
    assert result['nearest_frame_idx'] == 3
    assert 'href="#frame-3"' in (out / 'index.html').read_text()
    assert result['source_pts_offset_s'] == 2
    assert result['target_source_pts_s'] == pytest.approx(2.17)
    assert result['timestamp_mode'] == 'ffprobe_frame_pts_no_fallback'
    assert [r['frame_idx'] for r in result['frames']] == [2, 3, 4]
    assert [r['source_pts_s'] for r in result['frames']] == pytest.approx([2.09, 2.17, 2.21])
    assert [r['t'] for r in result['frames']] == pytest.approx([.09, .17, .21])
    with VideoReader(video) as reader:
        pixels = list(reader.frames())[2][2]
    assert np.array_equal(cv2.imread(str(out / result['frames'][0]['image'])), pixels)
    assert 'session 0.170000s' in (out / 'index.html').read_text()
    assert str(video) not in (out / 'manifest.json').read_text()


def test_start_end_bounds_empty_and_cap(video, tmp_path, monkeypatch):
    known_pts(monkeypatch, [0, .1, .2, .3, .4, .5])
    first = export_source_review(video, tmp_path / 'first', at=0, before=2, after=0)
    assert [r['frame_idx'] for r in first['frames']] == [0]
    last = export_source_review(video, tmp_path / 'last', at=.5, before=0, after=2)
    assert [r['frame_idx'] for r in last['frames']] == [5]
    for i, opts in enumerate([{'at': 9}, {'at': .05, 'before': 0, 'after': 0},
                              {'at': .2, 'max_frames': 1}, {'at': float('nan')},
                              {'at': -.1}, {'at': .2, 'before': -.1}]):
        out = tmp_path / f'invalid{i}'
        with pytest.raises(ValueError):
            export_source_review(video, out, **opts)
        assert not out.exists()


@pytest.mark.parametrize('pts', [[2, 2], [2, 1], []])
def test_bad_pts_refused_without_fallback(video, tmp_path, monkeypatch, pts):
    known_pts(monkeypatch, pts)
    out = tmp_path / 'bad'
    with pytest.raises(ValueError, match='PTS unavailable'):
        export_source_review(video, out, at=.3)
    assert not out.exists()


def test_cli_gui_free_and_collisions(video, tmp_path, monkeypatch):
    def no_gui(*args, **kwargs):
        pytest.fail('source-review must not open a window')
    monkeypatch.setattr(cv2, 'imshow', no_gui)
    known_pts(monkeypatch, [0, .1, .2, .3, .4, .5])
    out = tmp_path / 'cli'
    args = ['source-review', str(video), '--at', '.2', '--before', '.11',
            '--after', '.11', '--out', str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert '3 source frames' in result.output
    saved = (out / 'manifest.json').read_bytes()
    assert [r['frame_idx'] for r in json.loads(saved)['frames']] == [1, 2, 3]
    assert CliRunner().invoke(app, args).exit_code != 0
    assert (out / 'manifest.json').read_bytes() == saved
    link = tmp_path / 'linked'
    link.symlink_to(out, target_is_directory=True)
    with pytest.raises(FileExistsError):
        export_source_review(video, link, at=.2)
    assert (out / 'manifest.json').read_bytes() == saved
    raw = video.read_bytes()
    with pytest.raises(FileExistsError):
        export_source_review(video, video, at=.2)
    assert video.read_bytes() == raw


def test_real_vfr_container_offset(video, tmp_path):
    import shutil
    import subprocess

    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        pytest.skip('real VFR fixture requires ffmpeg and ffprobe')
    source = tmp_path / 'offset-vfr.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-vf',
                    'settb=1/1000,setpts=5000+N*40+floor(N/2)*20',
                    '-fps_mode', 'vfr', '-enc_time_base', '1/1000', '-c:v', 'mpeg4', str(source)], check=True)
    result = export_source_review(source, tmp_path / 'vfr-review', at=.2,
                                  before=.21, after=.2)
    assert result['source_pts_offset_s'] == pytest.approx(5)
    times = [r['source_pts_s'] for r in result['frames']]
    assert times[0] == pytest.approx(5)
    assert len({round(b-a, 3) for a, b in zip(times, times[1:])}) > 1
    assert [r['t'] for r in result['frames']] == pytest.approx([t-5 for t in times])


def test_exact_inclusive_decoded_frame_range(video, tmp_path, monkeypatch):
    known_pts(monkeypatch, [5, 5.04, 5.09, 5.17, 5.21, 5.32])
    out = tmp_path / 'frames'
    result = export_source_review(video, out, frames=(2, 4))
    assert [row['frame_idx'] for row in result['frames']] == [2, 3, 4]
    assert result['selection_mode'] == 'inclusive_decoded_frame_range'
    assert result['requested_frames'] == [2, 4]
    assert result['timestamp_mode'] == 'ffprobe_frame_pts_no_fallback'
    assert result['nearest_frame_idx'] == 3
    with VideoReader(video) as reader:
        original = list(reader.frames())
    for row in result['frames']:
        saved = cv2.imread(str(out / row['image']))
        assert np.array_equal(saved, original[row['frame_idx']][2])


def test_frame_range_validation_and_cli(video, tmp_path, monkeypatch):
    known_pts(monkeypatch, [0, .1, .2, .3, .4, .5])
    for i, frames in enumerate([(4, 2), (-1, 2), (0, 120)]):
        with pytest.raises(ValueError):
            export_source_review(video, tmp_path / f'invalid{i}', frames=frames)
    with pytest.raises(ValueError, match='before/after'):
        export_source_review(video, tmp_path / 'api-ambiguous', frames=(1, 3), before=.15)
    result = CliRunner().invoke(app, ['source-review', str(video), '--frames', '1', '3',
                                      '--out', str(tmp_path / 'cli')])
    assert result.exit_code == 0, result.output
    assert [row['frame_idx'] for row in json.loads(
        (tmp_path / 'cli' / 'manifest.json').read_text())['frames']] == [1, 2, 3]
    ambiguous = CliRunner().invoke(app, ['source-review', str(video), '--frames', '1', '3',
                                         '--before', '.2', '--out', str(tmp_path / 'ambiguous')])
    assert ambiguous.exit_code != 0
    assert '--before/--after' in cli_words(ambiguous.output)


def test_missing_ffprobe_clean_failure(video, tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError()
    monkeypatch.setattr('subprocess.run', unavailable)
    out = tmp_path / 'missing'
    with pytest.raises(ValueError, match='requires ffprobe'):
        export_source_review(video, out, at=.2)
    assert not out.exists()


def test_decoder_clock_disagreement_is_explicit(video, tmp_path, monkeypatch):
    original_frames = VideoReader.frames
    known_pts(monkeypatch, [0, .1, .2, .3, .4, .5])

    def drifted(reader):
        for idx, t, frame in original_frames(reader):
            yield idx, t + .01, frame
    monkeypatch.setattr(VideoReader, 'frames', drifted)
    out = tmp_path / 'disagree'
    with pytest.raises(ValueError, match='decoder clocks disagree'):
        export_source_review(video, out, at=.2)
    assert not out.exists()


def test_offset_zero_window_and_last_tick(video, tmp_path, monkeypatch):
    known_pts(monkeypatch, [5, 5.04, 5.08, 5.16, 5.20, 5.24])
    result = export_source_review(video, tmp_path / 'exact', at=.24, before=0, after=0)
    assert [r['frame_idx'] for r in result['frames']] == [5]
    with pytest.raises(ValueError, match='outside'):
        export_source_review(video, tmp_path / 'after-end', at=.24001)


def test_seed_track_validated_and_kept_out_of_source_labels(video, tmp_path, monkeypatch):
    import hashlib
    known_pts(monkeypatch, [5, 5.04, 5.08, 5.16, 5.20, 5.24])
    report_path = tmp_path / 'track.json'
    with VideoReader(video) as reader:
        frames = list(reader.frames())
    def rgb(idx):
        return hashlib.sha256(cv2.cvtColor(frames[idx][2], cv2.COLOR_BGR2RGB).tobytes()).hexdigest()
    report = {'schema_version': 1, 'purpose': 'experimental_pixel_track_not_catch_events',
              'source_sha256': hashlib.sha256(video.read_bytes()).hexdigest(),
              'width': 80, 'height': 60, 'clock': 'session_seconds_zero_at_first_source_pts',
              'timestamp_mode': 'ffprobe_frame_pts_no_fallback', 'source_pts_offset_s': 5, 'frames': [
                  {'frame_idx': 2, 't': .08, 'status': 'observed', 'center_px': [20, 30],
                   'frame_rgb_sha256': rgb(2)},
                  {'frame_idx': 3, 't': .16, 'status': 'abstained_ambiguous_components',
                   'frame_rgb_sha256': rgb(3)},
                  {'frame_idx': 4, 't': .20, 'status': 'abstained_clock_gap'},
              ]}
    report_path.write_text(json.dumps(report))
    out = tmp_path / 'seeded'
    export_source_review(video, out, at=.16, before=.08, after=.04, seed_track=report_path)
    page = (out / 'index.html').read_text()
    embedded = json.loads(page.split('<script id="seedOverlay" type="application/json">')[1].split('</script>')[0])
    assert embedded['frames'][0]['center'] == {'x': .25, 'y': .5}
    assert embedded['frames'][1]['center'] is None
    assert embedded['frames'][2] == {'frame_idx': 4, 'status': 'abstained_clock_gap', 'center': None}
    assert 'checked' not in page[page.index('id="showSeed"')-50:page.index('id="showSeed"')+100]
    assert "review.model_evidence = seedEvidence" in page
    assert "review.frames = manifest.frames.map((f,i) => ({...f,...marks[i]}))" in page

    # The first smaller-component match can precede the exported gallery.
    report['frames'].insert(0, {'frame_idx': 1, 't': .04, 'status': 'observed',
                                 'area_gate': 'causal_history_fallback',
                                 'center_px': [18, 28], 'frame_rgb_sha256': rgb(1)})
    report_path.write_text(json.dumps(report))
    later = tmp_path / 'after-smaller-match'
    export_source_review(video, later, at=.08, before=0, after=.08, seed_track=report_path)
    page = (later / 'index.html').read_text()
    embedded = json.loads(page.split('<script id="seedOverlay" type="application/json">')[1].split('</script>')[0])
    assert embedded['frames'][0]['size_history_from_frame'] == 1
    assert 'size_history_from_frame' not in embedded['frames'][1]


def test_seed_track_mismatch_and_invalid_geometry_refused(video, tmp_path, monkeypatch):
    known_pts(monkeypatch, [0, .1, .2, .3, .4, .5])
    base = {'schema_version': 1, 'purpose': 'experimental_pixel_track_not_catch_events',
            'source_sha256': __import__('hashlib').sha256(video.read_bytes()).hexdigest(),
            'width': 80, 'height': 60, 'clock': 'session_seconds_zero_at_first_source_pts',
            'timestamp_mode': 'ffprobe_frame_pts_no_fallback', 'source_pts_offset_s': 0,
            'frames': [{'frame_idx': 2, 't': .2, 'status': 'observed',
                        'center_px': [80, 20], 'frame_rgb_sha256': '0'*64}]}
    path = tmp_path / 'track.json'
    for i, mutate, message in [
            (0, lambda r: r.update(source_sha256='bad'), 'source identity'),
            (1, lambda r: r['frames'][0].update(center_px=[80, 20]), 'RGB digest'),
            (2, lambda r: r['frames'][0].update(status='catch'), 'unknown row status')]:
        report = json.loads(json.dumps(base))
        mutate(report)
        path.write_text(json.dumps(report))
        out = tmp_path / f'refused{i}'
        with pytest.raises(ValueError, match=message):
            export_source_review(video, out, at=.2, before=0, after=0, seed_track=path)
        assert not out.exists()


def test_rejection_overlay_geometry_limits_and_reasons():
    from copy import deepcopy
    from juggletrack.data.review import _rejection_overlay

    raw = dict(search_box_px=[1, 2, 70, 60], total=6,
               thresholds=dict(minimum_area_px=8, maximum_area_px=90,
                               maximum_side_px=30, maximum_prediction_distance_px=24),
               examples=[dict(box_px=[6, 11, 39, 60], area_px=270,
                              prediction_distance_px=25, touches_search_edges=['bottom'],
                              reasons=['touches_search_edge', 'area_above_maximum', 'side_above_maximum'])])
    example = _rejection_overlay(raw, 80, 60)['examples'][0]
    assert example['box_px'] == [6, 11, 39, 60]
    assert example['area_px'] == 270
    assert 'bottom' in example['explanation'] and '90.0 px²' in example['explanation']
    assert 'center' not in example
    for edit in ({'box_px': [0, 0, 30, 30]}, {'reasons': ['unknown']},
                 {'area_px': 0}, {'touches_search_edges': ['unlisted']}):
        bad = deepcopy(raw)
        bad['examples'][0].update(edit)
        with pytest.raises(ValueError):
            _rejection_overlay(bad, 80, 60)
    for search in (None, raw['search_box_px']):
        assert _rejection_overlay(dict(raw, total=0, examples=[], search_box_px=search), 80, 60) == {
            'total': 0, 'examples': [], 'search_box_px': search}


def test_seed_assistance_provenance_stays_sticky_across_export_and_restore(tmp_path):
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which('node')
    if not node:
        pytest.skip('seed provenance lifecycle requires node')
    page = (Path(__file__).parents[1] / 'src/juggletrack/data/source_review.html').read_text()
    helpers = page[page.index('function assistedMethod('):page.index('function incomplete(')]
    manifest = {'source_sha256': 'a'*64, 'width': 80, 'height': 60,
                'clock': 'session_seconds_zero_at_first_source_pts',
                'timestamp_mode': 'ffprobe_frame_pts_no_fallback',
                'frames': [{'frame_idx': 7, 'source_pts_s': 5.07, 't': .07}]}
    evidence = {'kind': 'experimental_pixel_track_overlay', 'tracker_report_sha256': 'b'*64,
                'source_sha256': manifest['source_sha256'], 'width': 80, 'height': 60,
                'clock': manifest['clock'], 'timestamp_mode': manifest['timestamp_mode'],
                'frames': [{'frame_idx': 7, 'source_pts_s': 5.07, 't': .07,
                            'status': 'observed', 'center': {'x': .25, 'y': .5}}]}
    script = f'''const manifest={json.dumps(manifest)};
const seedOverlay={json.dumps(evidence)};
let seedShown=false, seedSeen=false, seedEvidence=null, guideSeen=false;
const ui={{method:{{value:'human'}}}}; const $=id=>ui[id];
{helpers}
// Show, hide, and explicitly try to choose Human after seeing model evidence.
if (setSeedShown(true) !== 'model_assisted') throw Error('show did not mark assistance');
if (setSeedShown(false) !== 'model_assisted') throw Error('hide cleared assistance provenance');
$('method').value='human'; $('method').value=assistedMethod($('method').value);
if ($('method').value !== 'model_assisted') throw Error('Human selection erased assistance');
const marks=[{{state:null,center:{{x:.42,y:.58}}}}]; // a pending mark must not be touched by evidence handling
const before=JSON.stringify(marks);
const exported=addEvidence({{review_method:$('method').value,frames:[]}});
if (exported.review_method !== 'model_assisted' || exported.model_evidence.tracker_report_sha256 !== 'b'.repeat(64)) throw Error('export lost provenance');
if (JSON.stringify(marks)!==before) throw Error('export changed pending marks');
seedEvidence=null; seedSeen=false;
const oldReview={{review_method:'model_assisted',model_evidence:exported.model_evidence}};
const restoredEvidence=validateModelEvidence(oldReview.model_evidence);
if (restoreEvidence(oldReview,restoredEvidence) !== 'model_assisted' || !seedEvidence) throw Error('restore lost evidence');
const bad=structuredClone(oldReview.model_evidence); bad.tracker_report_sha256='c'.repeat(64);
let refused=false; try {{ validateModelEvidence(bad); }} catch {{ refused=true; }}
if (!refused || JSON.stringify(marks)!==before) throw Error('mismatched evidence was accepted or changed marks');
'''
    result = subprocess.run([node, '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_offline_focal_review_metadata_and_import_validation(video, tmp_path, monkeypatch):
    """Exercise the shipped JS validator against valid and corrupted portable reviews."""
    import re
    import shutil
    import subprocess

    node = shutil.which('node')
    if not node:
        pytest.skip('JavaScript import validation requires node')
    run = subprocess.run
    known_pts(monkeypatch, [5, 5.04, 5.08, 5.16, 5.20, 5.24])
    out = tmp_path / 'focal'
    manifest = export_source_review(video, out, at=.16, before=.08, after=.08)
    page = (out / 'index.html').read_text()
    embedded = re.search(r'<script id="manifest" type="application/json">(.*?)</script>',
                         page, re.S)
    assert json.loads(embedded[1]) == manifest
    assert 'fetch(' not in page and 'https://' not in page
    declarations = page[page.index('const states ='):page.index('let marks =')]
    validator = page[page.index('function validateReview('):page.index("$('import').onchange")]
    script = ('const manifest = ' + json.dumps(manifest) + ';\n'
              + 'const marks = manifest.frames.map(() => ({}));\n'
              + declarations + validator + '''
const review = {schema_version:1, kind:'focal_flight_review', review_method:'synthetic',
  focal_id:'ball-1', ...Object.fromEntries(sourceKeys.map(k => [k,manifest[k]])),
  frames:manifest.frames.map(f => ({...f,state:null,center:null}))};
review.frames[0].state = 'held'; review.frames[0].center = {x:.2,y:.8};
review.frames[1].state = 'occluded'; review.frames[2].state = 'uncertain';
if (validateReview(review)[0].center.x !== .2) throw Error('valid review refused');
const paired = {...structuredClone(review), schema_version:2, receiving_hand:'screen_left',
  frames:review.frames.map(f => ({...f,palm:{state:null,center:null}}))};
paired.frames[0].palm = {state:'visible',center:{x:.4,y:.7}};
if (validateReview(paired)[0].palm.center.x !== .4) throw Error('valid paired review refused');
const marksBefore = JSON.stringify(marks);
const palms = manifest.frames.map(() => ({state:null,center:null}));
const palmsBefore = JSON.stringify(palms);
const mutations = [
  r => r.source_sha256 = 'other', r => r.width++, r => r.clock = 'fps',
  r => r.frames.pop(), r => r.frames.reverse(), r => r.frames[0].source_pts_s += .001,
  r => r.frames[0].state = 'catch', r => r.frames[0].center = null,
  r => r.frames[0].center.x = 1, r => r.frames[0].center.y = -1,
  r => r.frames[1].center = {x:.1,y:.2}, r => r.frames[0].state = null,
  r => r.review_method = 'automated', r => r.focal_id = '',
];
const pairedMutations = [
  r => delete r.frames[0].palm,
  r => r.receiving_hand = 'screen_middle',
  r => r.frames[0].palm = {state:'occluded',center:{x:.1,y:.2}},
];
for (const [base,mutate] of [...mutations.map(m => [review,m]),
                               ...pairedMutations.map(m => [paired,m])]) {
  const bad = structuredClone(base); mutate(bad);
  let refused = false; try { validateReview(bad); } catch { refused = true; }
  if (!refused) throw Error('invalid import accepted: ' + mutate.toString());
  if (JSON.stringify(marks) !== marksBefore || JSON.stringify(palms) !== palmsBefore)
    throw Error('invalid import mutated existing marks');
}
''')
    # known_pts replaces the shared subprocess module's run; use the saved real runner.
    result = run([node, '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_trace_guide_irregular_clock_and_refusal_guards():
    """Actual PTS constrain a bounded curve; contrary observations revoke the aid."""
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which('node')
    if not node:
        pytest.skip('trace geometry requires node')
    page = (Path(__file__).parents[1] / 'src/juggletrack/data/source_review.html').read_text()
    helpers = page[page.index('function buildTraceGuide('):page.index('function renderGuide(')]
    result = subprocess.run([node, '-e', helpers + '''
const check = (value,message) => {if (!value) throw Error(message);};
const times=[7,7.06,7.19,7.31,7.5];
const frames=times.map((t,i)=>({source_pts_s:t,frame_idx:i*3}));
const center=t=>({x:.2+.4*(t-7),y:.4+3*(t-7-.25)**2});
const marks=times.map(t=>({state:'airborne',center:center(t)}));
const guide=buildTraceGuide(frames,marks,[0,2,4],1080,1920);
for (const t of times) {
 const p=guide.at(t),truth=center(t);
 check(Math.hypot(p.x-truth.x,p.y-truth.y)<1e-12,'must fit physical curve on irregular PTS');
}
check(guide.first===7 && guide.last===7.5,'explicit source-time bounds');
check(traceBlockReason(guide,frames,marks)==='','valid observed span');
const changed=structuredClone(marks);changed[2].center.x+=.01;
check(Boolean(traceBlockReason(guide,frames,changed)),'anchor correction must invalidate frozen curve');
for (const state of ['held','falling','uncertain','occluded']) {
 const changed=structuredClone(marks);changed[1]={state,center:null};
 check(Boolean(traceBlockReason(guide,frames,changed)),'contrary observation must block '+state);
}
const unreviewed=structuredClone(marks);unreviewed[1]={state:null,center:null};
check(traceBlockReason(guide,frames,unreviewed)==='','guide must leave unreviewed rows unreviewed');
function refuses(observations,indices,message) {
 let failed=false;try{buildTraceGuide(frames,observations,indices,1080,1920);}catch{failed=true;}
 check(failed,message);
}
refuses(marks,[0,0,4],'duplicate anchors');
refuses(marks,[0,1,4],'badly spaced middle anchor');
const flat=marks.map(m=>({state:'airborne',center:{x:m.center.x,y:.4}}));
refuses(flat,[0,2,4],'no observed curvature');
const outside=times.map(t=>({state:'airborne',center:{x:.5,y:-.1+4*(t-7-.25)**2}}));
refuses(outside,[0,2,4],'offscreen apex must reject');
const descent=times.map(t=>({state:'airborne',center:{x:.5,y:.1+(t-7+.1)**2}}));
refuses(descent,[0,2,4],'descent-only span does not constrain apex');
const shallow=times.map(t=>({state:'airborne',center:{x:.5,y:.4+.01*(t-7-.25)**2}}));
refuses(shallow,[0,2,4],'subtolerance apex must reject');
'''], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_source_pin_keeps_frame_identity_without_changing_annotations():
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which('node')
    if not node:
        pytest.skip('source pin lifecycle requires node')
    page = (Path(__file__).parents[1] / 'src/juggletrack/data/source_review.html').read_text()
    helpers = page[page.index('function frameCaption('):page.index('function render()')]
    script = '''const assert = require('node:assert/strict');
const manifest={width:1080,height:1920,frames:[
  {frame_idx:543,source_pts_s:22.588144,t:22.588144,image:'frame-543.png'},
  {frame_idx:546,source_pts_s:22.712911,t:22.712911,image:'frame-546.png'}]};
const ui=Object.fromEntries(['reference','comparison','clearPin','pin',
  'referenceImage','referencePosition'].map(id=>[id,{
  classList:{toggle(){}},removeAttribute(key){delete this[key]}}]));
const $=id=>ui[id], announce=()=>{};
let current=0,pinned=null;
const marks=[{state:'airborne',center:{x:.5,y:.3}},{state:null,center:null}];
const palms=[{state:'visible',center:{x:.5,y:.4}},{state:null,center:null}];
const evidence={review_method:'human',model_evidence:null};
const before=JSON.stringify({marks,palms,evidence});
''' + helpers + '''
$('pin').onclick();
current=1;
assert.equal($('referenceImage').src,'frame-543.png');
assert.match($('referencePosition').textContent,/Frame 543 .*source 22.588144s/);
assert.equal($('referenceImage').onclick,undefined);
$('pin').onclick();
assert.equal($('referenceImage').src,'frame-546.png');
assert.match($('referencePosition').textContent,/Frame 546 .*source 22.712911s/);
$('clearPin').onclick();
assert.equal($('reference').hidden,true);
assert.equal($('clearPin').disabled,true);
assert.equal($('referenceImage').src,undefined);
assert.equal(JSON.stringify({marks,palms,evidence}),before);
'''
    result = subprocess.run([node, '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_seed_region_geometry_uses_displayed_content_and_half_open_pixels():
    """Portrait scaling, borders/scroll offsets, reversed drags and edge bounds."""
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which('node')
    if not node:
        pytest.skip('region geometry requires node')
    page = (Path(__file__).parents[1] / 'src/juggletrack/data/source_review.html').read_text()
    helpers = page[page.index('function nativeRegionPoint('):page.index('function regionImageRect(')]
    result = subprocess.run([node, '-e', helpers + '''
const rect={left:115,top:-530,width:270,height:480};
const first=nativeRegionPoint(140.25,-479.875,rect,1080,1920);
const last=nativeRegionPoint(160.125,-450,rect,1080,1920);
const box=integerRegionBox(last,first,1080,1920);
if (JSON.stringify(box)!==JSON.stringify([101,200,181,320])) throw Error(JSON.stringify(box));
const edge=nativeRegionPoint(999,9999,rect,1080,1920);
if (edge.x!==1080 || edge.y!==1920) throw Error('edge not clamped');
if (JSON.stringify(integerRegionBox({x:1072,y:1912},edge,1080,1920))!==
    '[1072,1912,1080,1920]') throw Error('half-open terminal pixel refused');
for (const [a,b] of [[{x:1,y:1},{x:7,y:20}], [{x:-1,y:1},{x:20,y:20}],
                     [{x:1,y:1},{x:20,y:1921}], [{x:NaN,y:1},{x:20,y:20}]]) {
  let refused=false;try {integerRegionBox(a,b,1080,1920);} catch {refused=true;}
  if (!refused) throw Error('invalid region accepted');
}
'''], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_seed_region_reset_releases_capture_after_clearing_active_pointer():
    """Cancel cannot reenter through lost capture or retain an invisible tool."""
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which('node')
    if not node:
        pytest.skip('region reset requires node')
    page = (Path(__file__).parents[1] / 'src/juggletrack/data/source_review.html').read_text()
    reset = page[page.index('function resetRegion('):page.index("$('drawRegion').onclick")]
    result = subprocess.run([node, '-e', '''
let regionMode=true,regionStart={x:4,y:5},regionBox=[1,2,20,30],regionPointer=7,ignoreRegionClick=false;
let capture=7,released=false,hidden=false;
const nodes={source:{hasPointerCapture:id=>capture===id,releasePointerCapture:id=>{
  if (regionPointer!==null || regionMode || regionStart!==null) throw Error('capture released before reset');
  capture=null;released=true;
}},stage:{classList:{remove:name=>{hidden=name==='region-select';}}},
 drawRegion:{setAttribute:()=>{}},cancelRegion:{},saveRegion:{},regionStatus:{}};
const $=id=>nodes[id];const renderRegionBox=box=>{if (box!==null) throw Error('stale box');};
''' + reset + '''
resetRegion();
if (!released || !hidden || regionBox!==null || regionPointer!==null || regionMode ||
    !ignoreRegionClick || !nodes.saveRegion.disabled || !nodes.cancelRegion.disabled)
  throw Error('cancel retained active region state');
resetRegion(); // Repeated close/cancel remains harmless without a captured pointer.
'''], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_color_conflict_gallery_preserves_stop_without_source_label_center(video, tmp_path, monkeypatch):
    import hashlib
    known_pts(monkeypatch, [5, 5.04, 5.08, 5.16, 5.20, 5.24])
    with VideoReader(video) as reader:
        decoded = list(reader.frames())
    diagnostic = dict(prediction_pixel_px=[20, 30], rejected_box_px=[10, 20, 40, 50],
                      reasons=['area_above_maximum'])
    report = dict(schema_version=1, purpose='experimental_pixel_track_not_catch_events',
                  source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(), width=80, height=60,
                  clock='session_seconds_zero_at_first_source_pts',
                  timestamp_mode='ffprobe_frame_pts_no_fallback', source_pts_offset_s=5,
                  frames=[dict(frame_idx=3, t=.16, status='abstained_ambiguous_components',
                      color_conflict=diagnostic,
                      frame_rgb_sha256=hashlib.sha256(decoded[3][2][:,:,::-1].tobytes()).hexdigest())])
    path = tmp_path / 'conflict.json'
    path.write_text(json.dumps(report))
    out = tmp_path / 'gallery'
    export_source_review(video, out, at=.16, before=0, after=0, seed_track=path)
    page = (out/'index.html').read_text()
    embedded = json.loads(page.split('<script id="seedOverlay" type="application/json">')[1].split('</script>')[0])
    assert embedded['frames'] == [dict(frame_idx=3, status='abstained_ambiguous_components',
                                      center=None, color_conflict=diagnostic)]
    report['frames'][0]['center_px'] = [20, 30]
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='without a center'):
        export_source_review(video, tmp_path/'bad-gallery', at=.16, before=0, after=0, seed_track=path)
