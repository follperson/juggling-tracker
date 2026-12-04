"""Check source-only startup, clocks, and conditional overlay behavior in the gallery."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest


PAGE = Path(__file__).parents[1] / 'src/juggletrack/data/motion_seed_review.html'


def report():
    component = dict(box_px=[10, 20, 30, 40], center_px=[20, 30])
    return dict(
        source_sha256='a' * 64, width=100, height=80,
        selection=dict(kind='pair', rank=1, box_px=[10, 20, 40, 50],
                       center_px=[24, 34], previous_components=[component],
                       components=[component, dict(box_px=[30, 30, 40, 50])]),
        observed_frame=91, available_frame=96, observed_t=3.0, available_t=3.17,
        frames=[
            dict(frame_idx=90, image='source/90.png', t=2.97, source_pts_s=7.97,
                 frame_rgb_sha256='b' * 64),
            dict(frame_idx=91, image='source/91.png', t=3.0, source_pts_s=8.0,
                 frame_rgb_sha256='c' * 64, track=dict(status='seed', center_px=[25, 35])),
            dict(frame_idx=92, image='source/92.png', t=3.03, source_pts_s=8.03,
                 frame_rgb_sha256='d' * 64,
                 track=dict(status='abstained_no_pixel_component', center_px=[25, 35]),
                 foreground=dict(status='proposed', center_px=[27, 37])),
            dict(frame_idx=96, image='source/96.png', t=3.17, source_pts_s=8.17,
                 frame_rgb_sha256='e' * 64, track=dict(status='observed', center_px=[30, 40]),
                 foreground=dict(status='stopped', stop_reason='abstained_no_pixel_component')),
        ])


def run_page(data, assertions):
    node = shutil.which('node')
    if not node:
        pytest.skip('motion seed page checks require node')
    script = PAGE.read_text().split('<script>')[1].split('</script>')[0]
    dom = r'''
const elements = {};
function element(tag='div') {
  const n={tag,children:[],style:{setProperty(k,v){this[k]=v;}},checked:false,disabled:false,
    textContent:'',className:'',attributes:{},naturalWidth:0,naturalHeight:0,
    classList:{toggle(k,v){this[k]=v;}}};
  n.append=(...items)=>items.forEach(item=>{item.parent=n;n.children.push(item);});
  n.replaceChildren=(...items)=>{n.children.forEach(c=>c.parent=null);n.children=[];n.append(...items);};
  n.remove=()=>{if(n.parent)n.parent.children=n.parent.children.filter(c=>c!==n);};
  n.setAttribute=(k,v)=>{n.attributes[k]=v;};
  n.removeAttribute=k=>{delete n.attributes[k];delete n[k];};
  n.querySelectorAll=selector=>n.children.filter(c=>(c.className||'').split(' ').includes(selector.slice(1)));
  n.click=()=>{if(!n.disabled && n.onclick)n.onclick();};
  return n;
}
global.document={getElementById(id){return elements[id]??=element();},createElement:element};
elements.report=element();elements.report.textContent=JSON.stringify(DATA);
function assert(value,message){if(!value)throw Error(message);}
function loadImage(){image.naturalWidth=DATA.width;image.naturalHeight=DATA.height;image.onload();}
'''
    subprocess.run([node, '-e', 'const DATA=' + json.dumps(data) + ';\n' + dom + script +
                    '\n' + assertions], check=True, capture_output=True, text=True, timeout=15)


def test_navigation_keeps_originals_unmarked_until_explicit_overlay_request():
    run_page(report(), r'''
assert(selected===1,'start at the selected source frame');
assert(!elements.overlays.checked && !ready,'source-only startup waits for image');
assert(stage.querySelectorAll('.overlay').length===0,'no automatic overlays');
assert(image.src==='source/91.png','original image path');
loadImage();assert(stage.querySelectorAll('.overlay').length===0,'loading does not enable overlays');
elements.overlays.checked=true;elements.overlays.onchange();
assert(stage.querySelectorAll('.piece').length===2,'only actual current components');
assert(stage.querySelectorAll('.union').length===1,'selected region');
assert(stage.querySelectorAll('.track').length===0,'seed is not an automatic observation');
elements.previous.click();loadImage();
assert(selected===0 && elements.previous.disabled,'previous source navigation');
assert(stage.querySelectorAll('.piece').length===1,'previous components only on predecessor');
assert(stage.querySelectorAll('.union').length===0,'no union invented on predecessor');
elements.frame.value='2';elements.frame.onchange();loadImage();
assert(stage.querySelectorAll('.piece').length===0,'no pieces copied to later frame');
assert(stage.querySelectorAll('.track').length===0,'abstention has no tracker center');
assert(stage.querySelectorAll('.foreground').length===1,'explicit proposal center');
assert(elements.estimates.textContent.includes('Unconfirmed foreground: proposed'),'proposal label');
assert(elements.timing.textContent.includes('retrospective'),'before availability explained');
assert(elements.estimates.textContent.includes('3.170000 s'),'availability is bounded by seed lookahead');
elements.next.click();loadImage();
assert(elements.next.disabled,'last exported frame');
assert(stage.querySelectorAll('.track').length===1,'only observed tracker centers');
assert(stage.querySelectorAll('.foreground').length===0,'stop has no foreground center');
assert(elements.timing.textContent.includes('at or after seed availability'),'availability phase');
assert(elements.timing.textContent.includes('8.170000 s'),'native PTS distinct from source time');
''')


def test_missing_or_wrong_sized_source_image_removes_overlays():
    run_page(report(), r'''
loadImage();elements.overlays.checked=true;elements.overlays.onchange();
assert(stage.querySelectorAll('.overlay').length===3,'overlays after load');
image.onerror();assert(!ready && stage.querySelectorAll('.overlay').length===0,'load failure clears');
assert(elements.status.textContent.includes('failed to load'),'failure is visible');
showFrame(0);image.naturalWidth=50;image.naturalHeight=80;image.onload();
assert(!ready && stage.querySelectorAll('.overlay').length===0,'wrong dimensions cannot place overlays');
assert(elements.status.textContent.includes('dimensions'),'wrong dimensions explained');
''')


def test_rejects_nonlocal_source_image_paths():
    data = report()
    data['frames'][1]['image'] = '../outside.png'
    run_page(data, r'''
assert(image===null && !ready,'unsafe image not loaded');
assert(elements.status.textContent.includes('Invalid source image path'),'path error visible');
assert(!elements.original.href,'unsafe path not linked');
''')


def test_template_has_one_json_binding_and_no_counter_or_seed_export_action():
    page = PAGE.read_text()
    assert page.count('<!--MOTION-SEED-REPORT-->') == 1
    assert '<script id="report" type="application/json">' in page
    assert 'not confirmed ball identity' in page
    assert 'does not authorize a seed or add anything to the counter' in page
    assert 'download=' not in page


def test_contrast_panel_names_reference_frames_and_links_each_working_crop():
    data = report()
    data['selection'].update(kind='occupancy', polarity='brightening',
                             occupancy=dict(delta=.2, previous_contrast=.1, current_contrast=.3,
                                            next_contrast=.2, background_contrast=.1))
    data['contrast_crops'] = dict(images={k: f'contrast/{k}.png'
                                         for k in ('previous', 'current', 'next', 'background')},
                                  background_frames=[86, 88, 94, 96])
    run_page(data, r"""
assert(elements.contrast.hidden===false,'contrast visible');
assert(elements.crops.children.length===4,'four working crops');
assert(elements.crops.children[3].children[0].src==='contrast/background.png','background image');
assert(elements['contrast-score'].textContent.includes('0.200'),'numeric signed delta');
assert(elements['background-frames'].textContent.includes('86, 88, 94, 96'),'contributing frames');
assert(!elements.overlays.checked,'source remains unmarked');
""")
