"""Exercise the standalone review's real browser handlers against a small DOM seam."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest


PAGE = Path(__file__).parents[1]/'src/juggletrack/data/seed_motion_review.html'


def review():
    return dict(width=100, height=80, source_sha256='a'*64, source_pts_offset_s=5.,
                frames=[dict(frame_idx=i+10, t=i*.04, source_pts_s=5+i*.04,
                             image=f'source/frame_{i}.png',
                             **({'box_px': [10+i*10, 20, 30+i*10, 40]} if i < 2 else {}))
                        for i in range(3)],
                projected_center_px=[40, 30], tracker_status='abstained_no_pixel_component',
                candidates=[dict(ordinary_rank=2, box_px=[30, 20, 50, 40], center_px=[40, 30],
                                 area_px=300, distance_to_projection_px=0., ordinary_selected=False),
                            dict(ordinary_rank=1, box_px=[10, 20, 16, 26], center_px=[13, 23],
                                 area_px=30, distance_to_projection_px=28., ordinary_selected=True)])


def run_page(data, assertions):
    node = shutil.which('node')
    if not node:
        pytest.skip('frontend handler checks require node')
    page = PAGE.read_text()
    script = page.split('<script>')[1].split('</script>')[0]
    dom = r'''
const elements = {};
function element(tag='div') {
  return {tag,children:[],style:{setProperty(key,value){this[key]=value;}},disabled:false,
    checked:false,hidden:false,textContent:'',
    set id(value){this._id=value;elements[value]=this;},get id(){return this._id;},
    append(...items){this.children.push(...items);},setAttribute(key,value){this[key]=value;},
    click(){if(!this.disabled && this.onclick)this.onclick();}};
}
global.document={getElementById(id){return elements[id]??=element();},
  createElement:element,querySelector(){return {content:'b'.repeat(64)};}};
elements.motionReview=element();elements.motionReview.textContent=JSON.stringify(DATA);
elements.overlays=element();elements.overlays.checked=true;
elements.download=element();elements.download.disabled=true;
let downloads=[];
global.Blob=class {constructor(parts){this.parts=parts;}};
global.URL={createObjectURL(blob){downloads.push(JSON.parse(blob.parts.join('')));return 'blob:test';},revokeObjectURL(){}};
function assert(value,message){if(!value)throw Error(message);}
function loadAll(){images.forEach(image=>{image.naturalWidth=DATA.width;image.naturalHeight=DATA.height;image.onload();});}
'''
    # Keep DATA available to the helper without depending on the page's lexical variables.
    dom = 'const DATA='+json.dumps(data)+';\n'+dom
    subprocess.run([node, '-e', dom+script+'\n'+assertions], check=True,
                   capture_output=True, text=True, timeout=15)


def test_unselected_until_explicit_click_and_export_bound_to_exact_review():
    run_page(review(), r'''
assert(!ready && selected===null && $('download').disabled,'startup must be unselected');
assert(overlayNodes.length===4,'both boxes, projection and hidden selection overlay');
assert($('candidateBox').hidden,'no candidate rectangle before selection');
choose(0);exportSelection();assert(downloads.length===0,'cannot select unloaded images');
loadAll();assert(ready && selected===null && $('download').disabled,'loading does not select');
buttons[0].click();assert(selected===0 && !$('download').disabled,'explicit selection enables export');
assert(!review.candidates[0].ordinary_selected,'projection ordering differs from ordinary ordering');
$('download').click();assert(downloads.length===1,'one explicit download');
const artifact=downloads[0];
assert(artifact.schema_version===2 && artifact.kind==='source_track_seed_region','artifact type');
assert(artifact.motion_review_sha256==='b'.repeat(64),'exact review hash');
assert(artifact.source_sha256===DATA.source_sha256 && artifact.source_pts_offset_s===5,'source binding');
assert(artifact.frame_idx===12 && artifact.source_pts_s===5.08,'successor native frame and PTS');
assert(artifact.candidate_rank===2,'export ordinary rank, not motion suggestion index');
assert(JSON.stringify(artifact.box_px)==='[30,20,50,40]','exact half-open bounds');
assert(!('initial_velocity' in artifact),'no implicit tracking');
buttons[1].click();assert($('download').disabled,'under-8px candidate cannot export');
exportSelection();assert(downloads.length===1,'undersized export blocked in handler');
''')


def test_reset_overlay_toggle_and_image_error_clear_selection():
    run_page(review(), r'''
loadAll();choose(0);$('reset').click();
assert(selected===null && $('download').disabled && $('candidateBox').hidden,'reset');
choose(0);$('overlays').checked=false;$('overlays').onchange();
assert(selected===null && $('download').disabled && overlayNodes.every(node=>node.hidden),'hide clears all');
choose(0);exportSelection();assert(downloads.length===0,'hidden overlays cannot authorize selection');
$('overlays').checked=true;$('overlays').onchange();
assert(selected===null && $('candidateBox').hidden,'show does not restore selection');
choose(0);images[2].onerror();
assert(!ready && selected===null && $('download').disabled,'load error clears authorization');
exportSelection();assert(downloads.length===0,'error blocks export');
images[2].naturalWidth=99;images[2].onload();assert(!ready,'native dimension mismatch blocks export');
images[2].naturalWidth=100;images[2].onload();
assert(ready && selected===null && $('download').disabled,'image recovery still requires new selection');
$('native').checked=true;$('native').onchange();assert($('frames').className==='frames native','native scroll mode');
''')


@pytest.mark.parametrize('projection', [None, [1000, -10]])
def test_no_candidates_or_offscreen_projection(projection):
    data = review()
    data.update(projected_center_px=projection, candidates=[])
    run_page(data, r'''
loadAll();assert(selected===null && $('download').disabled,'empty suggestions remain unselected');
assert(overlayNodes.length===3,'no offscreen or unavailable projection marker');
assert($('selection').textContent.includes('No candidates'),'manual gallery route explained');
exportSelection();assert(downloads.length===0,'nothing to export');
''')


def test_bad_relative_image_path_fails_closed():
    data = review()
    data['frames'][2]['image'] = '../outside.png'
    run_page(data, r'''
assert(!ready && selected===null && $('download').disabled,'invalid metadata closed');
assert($('status').textContent.includes('Cannot open this review'),'error visible');
''')


def test_exporter_placeholders_and_original_gallery_route():
    page = PAGE.read_text()
    assert page.count('<!--MOTION-REVIEW-->') == 1
    assert page.count('<!--REVIEW-SHA-->') == 1
    assert 'content="<!--REVIEW-SHA-->"' in page
    assert '<script id="motionReview" type="application/json">' in page
    assert 'href="source/index.html"' in page
    assert '<canvas' not in page
