"""Unconfirmed foreground paths never become primary tracker observations."""
import copy
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from juggletrack.data.review import _validated_seed_overlay, _write_source_review_page


@pytest.fixture
def panel(tmp_path):
    images, hashes = [], {}
    for index in range(10, 14):
        image = np.full((30, 40, 3), index, dtype=np.uint8)
        name = f'frame_{index:08d}.png'
        cv2.imwrite(str(tmp_path/name), image)
        hashes[index] = hashlib.sha256(image[:, :, ::-1].tobytes()).hexdigest()
        time = 1+(index-10)*.04
        images.append(dict(frame_idx=index, t=time, source_pts_s=time, offset_s=time-1,
                           image=name))
    manifest = dict(source_sha256='a'*64, width=40, height=30,
                    clock='session_seconds_zero_at_first_source_pts',
                    timestamp_mode='ffprobe_frame_pts_no_fallback', source_pts_offset_s=0.,
                    frames=images, nearest_frame_idx=10, target_t=1.)
    report = dict(schema_version=1, purpose='experimental_pixel_track_not_catch_events',
                  **{k: manifest[k] for k in ['source_sha256', 'width', 'height', 'clock',
                                             'timestamp_mode', 'source_pts_offset_s']},
                  max_frames=4,
                  frames=[dict(frame_idx=10, t=1., status='seed', center_px=[20., 15.],
                               frame_rgb_sha256=hashes[10]),
                          dict(frame_idx=11, t=1.04, status='abstained_no_pixel_component',
                               frame_rgb_sha256=hashes[11])],
                  merged_seed_preview=dict(kind='unconfirmed_foreground_track',
                      parent=dict(box_px=[0, 0, 40, 30], area_px=1000),
                      frames=[dict(frame_idx=i, t=1+(i-10)*.04, status='proposed',
                                   center_px=[float(i), 15.], frame_rgb_sha256=hashes[i])
                              for i in [11, 12]] +
                             [dict(frame_idx=13, t=1.12, status='stopped',
                                   stop_reason='abstained_no_pixel_component',
                                   frame_rgb_sha256=hashes[13])]))
    path = tmp_path/'track.json'
    def validate(value=report, source=manifest):
        path.write_text(json.dumps(value))
        return _validated_seed_overlay(path, source, tmp_path)
    return report, manifest, validate, tmp_path


def test_preview_is_separate_and_preserves_primary_terminal_stop(panel):
    report, manifest, validate, out = panel
    original = copy.deepcopy(report)
    overlay = validate()
    baseline = copy.deepcopy(report)
    del baseline['merged_seed_preview']
    assert overlay['frames'] == validate(baseline)['frames']
    assert overlay['frames'][-1] == dict(frame_idx=11,
                                       status='abstained_no_pixel_component', center=None)
    assert overlay['merged_seed_preview'] == report['merged_seed_preview']
    assert report == original
    _write_source_review_page(out, manifest, overlay)
    page = (out/'index.html').read_text()
    assert '<input id="showMerged" type="checkbox">' in page
    assert 'id="mergedMarker" hidden' in page
    assert 'Unconfirmed foreground position' in page
    assert overlay['tracker_report_sha256'] == hashlib.sha256(json.dumps(original).encode()).hexdigest()


def test_sparse_gallery_validates_full_sequence_then_intersects_source(panel):
    report, manifest, validate, _ = panel
    gallery = dict(manifest, frames=manifest['frames'][2:])
    overlay = validate(report, gallery)
    assert overlay['frames'] == []
    assert [r['frame_idx'] for r in overlay['merged_seed_preview']['frames']] == [12, 13]
    late = validate(report, dict(manifest, frames=manifest['frames'][3:]))
    assert late['merged_seed_preview']['frames'][0]['status'] == 'stopped'
    broken = copy.deepcopy(report)
    broken['merged_seed_preview']['frames'][0]['center_px'] = [float('nan'), 1]
    with pytest.raises(ValueError):
        validate(broken, gallery)


@pytest.mark.parametrize('mutation', [
    lambda r: r['merged_seed_preview'].update(kind='observed'),
    lambda r: r['merged_seed_preview'].update(extra=True),
    lambda r: r['merged_seed_preview']['parent'].update(box_px=[0, 0, 41, 30]),
    lambda r: r['merged_seed_preview']['parent'].update(area_px=True),
    lambda r: r['merged_seed_preview']['parent'].update(area_px=1201),
    lambda r: r.update(max_frames=3),
    lambda r: r.update(max_frames=True),
    lambda r: r['frames'][1].update(status='observed', center_px=[11, 15]),
    lambda r: r['merged_seed_preview']['frames'][0].update(frame_idx=12),
    lambda r: r['merged_seed_preview']['frames'][0].update(status='stopped'),
    lambda r: r['merged_seed_preview']['frames'][1].update(frame_idx=13),
    lambda r: r['merged_seed_preview']['frames'][1].update(t=1.03),
    lambda r: r['merged_seed_preview']['frames'][1].update(t=float('inf')),
    lambda r: r['merged_seed_preview']['frames'][1].update(t=1.081),
    lambda r: r['merged_seed_preview']['frames'][1].update(center_px=[40, 15]),
    lambda r: r['merged_seed_preview']['frames'][1].update(center_px=[True, 15]),
    lambda r: r['merged_seed_preview']['frames'][1].update(frame_rgb_sha256='b'*64),
    lambda r: r['merged_seed_preview']['frames'][1].update(frame_rgb_sha256='B'*64),
    lambda r: r['merged_seed_preview']['frames'][1].pop('frame_rgb_sha256'),
    lambda r: r['merged_seed_preview']['frames'][1].update(stop_reason='abstained_clock_gap'),
    lambda r: r['merged_seed_preview']['frames'][-1].update(center_px=[13, 15]),
    lambda r: r['merged_seed_preview']['frames'][-1].update(stop_reason='observed'),
    lambda r: r['merged_seed_preview']['frames'][-1].update(stop_reason=[]),
    lambda r: r['merged_seed_preview']['frames'][0].update(status=[]),
    lambda r: r.update(source_sha256='b'*64),
    lambda r: r['merged_seed_preview']['frames'].append(
        dict(frame_idx=14, t=1.16, status='proposed', center_px=[14, 15], frame_rgb_sha256='a'*64)),
])
def test_refuses_malformed_or_unbound_preview(panel, mutation):
    report, _, validate, _ = panel
    bad = copy.deepcopy(report)
    mutation(bad)
    with pytest.raises(ValueError):
        validate(bad)


def test_clock_gap_stop_can_omit_pixels_but_other_stops_cannot(panel):
    report, _, validate, _ = panel
    preview = report['merged_seed_preview']
    preview['frames'][-1]['stop_reason'] = 'abstained_clock_gap'
    del preview['frames'][-1]['frame_rgb_sha256']
    assert validate()['merged_seed_preview']['frames'][-1]['status'] == 'stopped'
    preview['frames'][-1]['stop_reason'] = 'abstained_ambiguous_components'
    with pytest.raises(ValueError):
        validate()


def test_provisional_toggle_is_explicit_sticky_and_cannot_confirm_primary():
    node = shutil.which('node')
    if not node:
        pytest.skip('frontend behavior requires node')
    page = (Path(__file__).parents[1]/'src/juggletrack/data/source_review.html').read_text()
    functions = page[page.index('function addEvidence('):page.index('function restoreEvidence(')]
    validation = page[page.index('function validateModelEvidence('):page.index('function incomplete(')]
    eligibility = page[page.index('function canConfirmTrackCenter('):page.index('function updateConfirmTrackCenter(')]
    script = r"""
const assert=require('node:assert/strict');
const nodes={};const $=id=>nodes[id] ||= {hidden:true,style:{},value:'human',textContent:'',complete:true,
 naturalWidth:40,naturalHeight:30,currentSrc:'http://example.test/f.png',getAttribute(){return 'f.png'}};
const document={baseURI:'http://example.test/'};
const frame={frame_idx:11,t:1.04,source_pts_s:1.04,image:'f.png'};
const manifest={width:40,height:30,frames:[frame]};
let seedOverlay={frames:[{frame_idx:11,status:'abstained_no_pixel_component',center:null}],
 merged_seed_preview:{kind:'unconfirmed_foreground_track',parent:{box_px:[0,0,40,30],area_px:1000},
 frames:[{frame_idx:11,t:1.04,status:'proposed',center_px:[20,15],frame_rgb_sha256:'a'.repeat(64)}]}};
let mergedShown=false,seedShown=true,seedSeen=false,seedEvidence=null,regionMode=false,current=0;
const visible=['airborne','held','falling'];const marks=[{state:'airborne',center:null}];
function assistedMethod(method){return seedSeen&&method==='human'?'model_assisted':method}
""" + functions + validation + eligibility + r"""
renderMergedPreview(frame);assert.equal($('mergedMarker').hidden,true);assert.equal(seedSeen,false);
assert.deepEqual(addEvidence({review_method:'human'}),{review_method:'human'});
assert.equal(setMergedShown(true),'model_assisted');renderMergedPreview(frame);
assert.equal($('mergedMarker').hidden,false);assert.equal($('mergedMarker').style.left,'50%');
assert.equal($('mergedMarker').style.top,'50%');assert.match($('mergedStatus').textContent,/source frame 11/);
assert.equal(seedEvidence,seedOverlay);assert.equal(canConfirmTrackCenter(),false);
assert.equal(addEvidence({review_method:'human'}).model_evidence,seedOverlay);
assert.equal(setMergedShown(false),'model_assisted');renderMergedPreview(frame);
assert.equal($('mergedMarker').hidden,true);assert.equal(seedSeen,true);
assert.equal(canConfirmTrackCenter(),false);assert.deepEqual(marks,[{state:'airborne',center:null}]);
const byFrame=new Map([[11,frame]]);validateMergedEvidence(seedOverlay.merged_seed_preview,byFrame);
const bad=structuredClone(seedOverlay.merged_seed_preview);bad.frames[0].center_px=[40,15];
assert.throws(()=>validateMergedEvidence(bad,byFrame));
setMergedShown(true);regionMode=true;renderMergedPreview(frame);assert.equal($('mergedMarker').hidden,true);
Object.assign(manifest,{source_sha256:'a'.repeat(64),clock:'session_seconds_zero_at_first_source_pts',
 timestamp_mode:'ffprobe_frame_pts_no_fallback',source_pts_offset_s:0});
Object.assign(seedOverlay,{...manifest,frames:seedOverlay.frames,kind:'experimental_pixel_track_overlay',
 tracker_report_sha256:'b'.repeat(64)});
assert.deepEqual(validateModelEvidence(seedOverlay).merged_seed_preview,seedOverlay.merged_seed_preview);
const changed=structuredClone(seedOverlay);changed.merged_seed_preview.frames[0].center_px[0]=19;
assert.throws(()=>validateModelEvidence(changed),/differs from the supplied overlay/);

"""
    result = subprocess.run([node, '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
