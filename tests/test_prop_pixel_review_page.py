"""Check native source export and the standalone page's actual interaction handlers."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from juggletrack.data.review import _write_source_review_page, export_source_review
from tests.helpers import write_test_video


PAGE = Path(__file__).parents[1] / 'src/juggletrack/data/prop_pixel_review.html'


def run_page(assertions):
    node = shutil.which('node')
    if not node:
        pytest.skip('standalone page checks require node')
    manifest = dict(width=100, height=80, source_sha256='a'*64, nearest_frame_idx=10,
                    frames=[dict(frame_idx=i+10, source_pts_s=5+i*.04,
                                 image=f'frame_{i}.png', image_sha256=str(i)*64)
                            for i in range(2)])
    dom = r'''
const elements={},images=[],downloads=[];
function element(){return {children:[],style:{setProperty(){}},value:'',disabled:false,textContent:'',
  classList:{toggle(){}},append(...xs){this.children.push(...xs);},
  replaceChildren(...xs){this.children=xs;},setAttribute(k,v){this[k]=v;},
  getBoundingClientRect(){return {left:10,top:20,width:200,height:160};},
  click(){if(this.onclick&&!this.disabled)this.onclick();}};}
global.document={getElementById(id){return elements[id]??=element();},
  createElement:element,createElementNS:element};
elements.manifest=element();elements.manifest.textContent=JSON.stringify(DATA);
elements.label=element();elements.label.value='target';
global.Image=class{constructor(){images.push(this);}};
let beforeUnload;
global.window={addEventListener(name,fn){beforeUnload=fn;}};
global.Blob=class{constructor(parts){this.parts=parts;}};
global.URL={createObjectURL(blob){downloads.push(JSON.parse(blob.parts.join('')));return 'blob:test';},revokeObjectURL(){}};
global.setTimeout=()=>{};
function assert(v,m){if(!v)throw Error(m);}
function loaded(i){images[i].naturalWidth=100;images[i].naturalHeight=80;images[i].onload();}
function field(id,v){elements[id].value=v;elements[id].onchange();}
function triangle(){overlay.onclick({clientX:30,clientY:40});overlay.onclick({clientX:70,clientY:40});overlay.onclick({clientX:50,clientY:80});finishPolygon();}
'''
    script = PAGE.read_text().split('<script>')[1].split('</script>')[0]
    subprocess.run([node, '-e', 'const DATA='+json.dumps(manifest)+';\n'+dom+script+
                    '\n'+assertions], check=True, capture_output=True, text=True, timeout=15)


def test_source_export_embeds_native_png_hashes_and_independent_page(tmp_path, monkeypatch):
    video = tmp_path / 'original.mp4'
    write_test_video(video, n_frames=3, fps=10, size=(80, 60))
    monkeypatch.setattr('juggletrack.data.review._source_frame_pts', lambda _: [2., 2.1, 2.2])
    out = tmp_path / 'gallery'
    manifest = export_source_review(video, out, frames=(0, 2))
    assert 'href="prop-pixels.html"' in (out / 'index.html').read_text()
    page = (out / 'prop-pixels.html').read_text()
    embedded = page.split('<script id="manifest" type="application/json">')[1].split('</script>')[0]
    assert json.loads(embedded) == manifest
    for frame in manifest['frames']:
        assert frame['image_sha256'] == hashlib.sha256((out / frame['image']).read_bytes()).hexdigest()
    assert 'fetch(' not in page and '<script src=' not in page
    # Older/shared gallery writers need not have put a digest in their manifest yet.
    for frame in manifest['frames']:
        frame.pop('image_sha256')
    _write_source_review_page(out, manifest)
    old_page = (out / 'prop-pixels.html').read_text()
    fallback = old_page.split('<script id="manifest" type="application/json">')[1].split('</script>')[0]
    assert all(len(f['image_sha256']) == 64 for f in json.loads(fallback)['frames'])


def test_native_coordinates_explicit_provenance_disjoint_regions_and_download():
    run_page(r'''
assert(!ready && $('download').disabled,'loading blocked');
$('download').onclick();assert(!downloads.length,'handler also blocks');loaded(0);
triangle();assert(!draft().polygons.length,'target requires explicit visibility');
field('focal','A');field('visibility','visible');triangle();
assert(JSON.stringify(draft().polygons[0].points)==='[[10,10],[30,10],[20,30]]','scaled native coordinates');
$('download').onclick();assert(!downloads.length,'explicit method required');field('method','human');
triangle();assert(draft().polygons.length===2,'disjoint same-label regions');
$('download').onclick();assert(downloads.length===1,'download one review');
const r=downloads[0];assert(r.kind==='prop_pixel_review'&&r.schema_version===1,'schema');
assert(r.frame_idx===10&&r.source_pts_s===5&&r.frame_png_sha256==='0'.repeat(64),'frame binding');
assert(r.source_sha256==='a'.repeat(64)&&r.width===100&&r.height===80,'source binding');
assert(r.focal_id==='A'&&r.review_method==='human'&&r.visibility==='visible','explicit provenance');
assert(!draft().dirty,'saved draft');
assert(JSON.stringify(nativePoint({clientX:999,clientY:999},{left:0,top:0,width:200,height:160}))==='[99,79]','bounds');
''')


def test_stale_loads_draft_preservation_errors_and_visibility_gate():
    run_page(r'''
const first=images[0];selectFrame(1);loaded(0);
assert(!ready&&$('download').disabled,'stale load cannot enable new frame');loaded(1);
field('focal','B');field('method','model_assisted');field('visibility','visible');
overlay.onclick({clientX:30,clientY:40});selectFrame(0);loaded(2);selectFrame(1);
assert(draft().pending.length===1&&draft().focal==='B','frame drafts retained');
loaded(3);$('download').onclick();assert(!downloads.length,'unfinished polygon blocked');
$('undo').onclick();triangle();field('visibility','absent');
$('download').onclick();assert(!downloads.length,'absent cannot contain target');
$('undo').onclick();$('download').onclick();assert(downloads.length===1,'explicit absent exports no target');
assert(downloads[0].visibility==='absent'&&!downloads[0].polygons.length,'absence schema');
field('visibility','uncertain');images[3].onerror();$('download').onclick();
assert(downloads.length===1,'load error blocks save');loaded(3);
$('download').onclick();assert(downloads.length===2&&downloads[1].visibility==='uncertain','uncertain retained');
field('focal','changed');let prevented=false;beforeUnload({preventDefault(){prevented=true;}});
assert(prevented,'unsaved edits warn on close');
selectFrame(0);images[4].naturalWidth=99;images[4].naturalHeight=80;images[4].onload();
assert(!ready,'dimension mismatch blocked');
''')


def test_pixel_containing_click_and_overlay_pixel_centers():
    run_page(r'''
loaded(0);field('visibility','visible');
const rect={left:10,top:20,width:200,height:160};
for(const [x,y,expected] of [[0,0,[0,0]],[.75,.75,[0,0]],[.9999,1.9999,[0,1]],
    [1,2,[1,2]],[99.9999,79.9999,[99,79]],[100,80,[99,79]],[-.1,-.1,[0,0]]]){
  const got=nativePoint({clientX:rect.left+2*x,clientY:rect.top+2*y},rect);
  assert(JSON.stringify(got)===JSON.stringify(expected),'containing pixel '+x+','+y);
}
overlay.onclick({clientX:11.5,clientY:21.5});
assert(JSON.stringify(draft().pending)==='[[0,0]]','fractional pointer stores index');
assert(overlay.children[0].points==='0.5,0.5','path centered on native pixel');
assert(overlay.children[1].cx===.5&&overlay.children[1].cy===.5,'corner dot centered');
triangle();finishPolygon();
const polygon=overlay.children[0];
assert(polygon.points.startsWith('0.5,0.5 '),'completed polygon keeps half-pixel display offset');
assert(draft().polygons[0].points[0][0]===0,'display offset never exported');
''')
