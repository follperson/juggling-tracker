"""Native seed comparisons must be bound without changing editable frame selection."""
import hashlib
import json

import cv2
import numpy as np
import pytest

from juggletrack.data.review import export_source_review
from juggletrack.video.reader import VideoReader
from tests.helpers import write_test_video
from tests.test_source_review import known_pts


def overlay(out):
    page = (out / 'index.html').read_text()
    return json.loads(page.split('<script id="seedOverlay" type="application/json">')[1].split('</script>')[0])


@pytest.fixture()
def source(tmp_path, monkeypatch):
    video = tmp_path / 'raw.mp4'
    write_test_video(video, n_frames=6, fps=10, size=(80, 60))
    known_pts(monkeypatch, [5, 5.1, 5.2, 5.3, 5.4, 5.5])
    with VideoReader(video) as reader:
        native = list(reader.frames())
    def rgb(idx):
        return hashlib.sha256(native[idx][2][:, :, ::-1].tobytes()).hexdigest()
    report = dict(schema_version=1, purpose='experimental_pixel_track_not_catch_events',
                  source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                  width=80, height=60, clock='session_seconds_zero_at_first_source_pts',
                  timestamp_mode='ffprobe_frame_pts_no_fallback', source_pts_offset_s=5,
                  seed_origin='source_region', seed_box_px=[10, 10, 30, 30],
                  seed=dict(frame_idx=0, t=0, x=.25, y=1/3, w=.25, h=1/3),
                  frames=[dict(frame_idx=0, t=0, status='seed', center_px=[20, 20], frame_rgb_sha256=rgb(0)),
                          dict(frame_idx=2, t=.2, status='abstained_no_pixel_component', frame_rgb_sha256=rgb(2),
                               rejected_components=dict(search_box_px=[0, 0, 80, 60], total=0, examples=[], thresholds={}),
                               foreground_preview=dict(status='proposals', total=1, proposals=[
                                   dict(box_px=[15, 15, 35, 35], center_px=[25, 25], area_px=100,
                                        prediction_distance_px=2, segmentation='fixed_seed_foreground_annulus')]))])
    path = tmp_path / 'track.json'
    return video, path, report, native


def test_stop_only_reuses_decode_with_out_of_range_exact_native_seed(source, tmp_path, monkeypatch):
    video, path, report, native = source
    path.write_text(json.dumps(report))
    calls = []
    original = VideoReader.frames

    def counted(reader):
        calls.append([])
        for row in original(reader):
            calls[-1].append(row[0])
            yield row

    monkeypatch.setattr(VideoReader, 'frames', counted)
    out = tmp_path / 'stop'
    manifest = export_source_review(video, out, frames=(2, 2), max_frames=1, seed_track=path)
    context = json.loads((out/'manifest.json').read_text())['seed_context']
    assert [r['frame_idx'] for r in manifest['frames']] == [2]
    assert len(calls) == 1 and calls[0] == [0, 1, 2, 3]
    assert context['frame_idx'] == 0 and context['source_pts_s'] == 5 and context['t'] == 0
    assert context['box_px'] == [10, 10, 30, 30] and context['origin'] == 'source_region'
    assert context['frame_rgb_sha256'] == report['frames'][0]['frame_rgb_sha256']
    crop = cv2.imread(str(out / context['image']))
    assert np.array_equal(crop, native[0][2][10:30, 10:30])
    assert context['crop_rgb_sha256'] == hashlib.sha256(crop[:, :, ::-1].tobytes()).hexdigest()
    assert not (out / 'frame_00000000.png').exists()
    assert overlay(out)['frames'][0]['center'] is None


def test_detector_seed_enclosing_clipped_box_and_exact_center_binding(source, tmp_path):
    video, path, report, native = source
    del report['seed_origin'], report['seed_box_px']
    report.update(seed_row=4, detections_sha256='b'*64)
    report['seed'].update(x=.06, y=.5, w=.2, h=.4)
    report['frames'][0]['center_px'] = [4.8, 30]
    path.write_text(json.dumps(report))
    out = tmp_path / 'detector'
    export_source_review(video, out, frames=(2, 2), seed_track=path)
    context = json.loads((out/'manifest.json').read_text())['seed_context']
    assert context['origin'] == 'detector_box_enclosing_clipped'
    assert context['box_px'] == [0, 18, 13, 42]
    assert np.array_equal(cv2.imread(str(out/context['image'])), native[0][2][18:42, :13])


@pytest.mark.parametrize('damage', ['legacy', 'box', 'time', 'rgb', 'center', 'origin', 'missing_seed'])
def test_incomplete_or_malformed_out_of_range_seed_never_fabricates_context(source, tmp_path, damage):
    video, path, report, _ = source
    if damage == 'legacy':
        del report['seed_box_px']
    elif damage == 'box':
        report['seed_box_px'] = [10.5, 10, 30, 30]
    elif damage == 'time':
        report['seed']['t'] = .01
    elif damage == 'rgb':
        report['frames'][0]['frame_rgb_sha256'] = '0'*64
    elif damage == 'center':
        report['frames'][0]['center_px'] = [21, 20]
    elif damage == 'origin':
        report['seed_origin'] = 'unverified'
    else:
        report['frames'].pop(0)
    path.write_text(json.dumps(report))
    out = tmp_path / damage
    export_source_review(video, out, frames=(2, 2), seed_track=path)
    assert 'seed_context' not in json.loads((out/'manifest.json').read_text())
    assert 'seed_context' not in overlay(out)
    assert not list(out.glob('seed_*'))
    assert overlay(out)['frames'][0]['foreground_preview']['proposals']


def test_missing_optional_asset_does_not_block_normal_gallery(source, tmp_path, monkeypatch):
    video, path, report, _ = source
    path.write_text(json.dumps(report))
    write = cv2.imwrite
    monkeypatch.setattr(cv2, 'imwrite', lambda path, image: False if '/seed_' in path else write(path, image))
    out = tmp_path / 'missing-asset'
    export_source_review(video, out, frames=(2, 2), seed_track=path)
    assert 'seed_context' not in json.loads((out/'manifest.json').read_text())
    assert 'seed_context' not in overlay(out)
    assert (out/'frame_00000002.png').exists()


def test_single_frame_source_without_stopped_preview_keeps_gallery_unchanged(tmp_path, monkeypatch):
    video = tmp_path/'one.mp4'
    write_test_video(video, n_frames=1, fps=10, size=(80, 60))
    known_pts(monkeypatch, [7])
    out = tmp_path/'one'
    result = export_source_review(video, out, frames=(0, 0), max_frames=1)
    assert len(result['frames']) == 1 and result['frames'][0]['source_pts_s'] == 7
    assert overlay(out) is None and not list(out.glob('seed_*'))


def test_pre_feature_annotation_roundtrip_ignores_optional_crop_context(source, tmp_path):
    """Saved model evidence remains identical when a later gallery gains a crop."""
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which('node')
    if not node:
        pytest.skip('saved annotation compatibility requires node')
    video, path, report, _ = source
    path.write_text(json.dumps(report))
    out = tmp_path/'with-context'
    manifest = export_source_review(video, out, frames=(2, 2), seed_track=path)
    evidence = overlay(out)
    assert 'seed_context' in manifest and 'seed_context' not in evidence
    old = dict(schema_version=1, kind='focal_flight_review', review_method='synthetic', focal_id='saved-before-feature',
               **{key: manifest[key] for key in ['source_sha256', 'width', 'height', 'clock',
                                                'timestamp_mode', 'source_pts_offset_s', 'target_t']},
               model_evidence=evidence, frames=[dict(manifest['frames'][0], state='uncertain', center=None)])
    saved = tmp_path/'pre-feature-annotation.json'
    saved.write_text(json.dumps(old))
    page = (Path(__file__).parents[1]/'src/juggletrack/data/source_review.html').read_text()
    declarations = page[page.index('const states ='):page.index('let marks =')]
    helpers = page[page.index('function assistedMethod('):page.index('function incomplete(')]
    validator = page[page.index('function validateReview('):page.index("$('import').onchange")]
    script = ('const manifest='+json.dumps(manifest)+';const seedOverlay='+json.dumps(evidence)+';\n'
              + 'const saved='+saved.read_text()+';\n'+declarations+'''
let marks=manifest.frames.map(()=>({state:null,center:null}));
let seedShown=false,seedSeen=false,seedEvidence=null,guideSeen=false;
const ui={method:{value:'synthetic'}}; const $=id=>ui[id];
'''+helpers+validator+'''
const imported=validateReview(saved); const proof=validateModelEvidence(saved.model_evidence);
marks=imported; restoreEvidence(saved,proof);
const reexport=addEvidence({...saved,frames:manifest.frames.map((f,i)=>({...f,...marks[i]}))});
if (JSON.stringify(reexport)!==JSON.stringify(saved)) throw Error('saved annotation changed on roundtrip');
if ('seed_context' in reexport.model_evidence) throw Error('optional crop contaminated model evidence');
''')
    process = subprocess.Popen([node, '-e', script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    _, stderr = process.communicate(timeout=15)
    assert process.returncode == 0, stderr
