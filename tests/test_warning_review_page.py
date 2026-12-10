"""Run offline review interactions with the actual JavaScript and a minimal DOM."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest


PAGE = Path(__file__).parents[1] / 'src/juggletrack/data/warning_review.html'


def run_page(assertions, trials=None):
    node = shutil.which('node')
    if not node:
        pytest.skip('frontend interaction checks require node')
    payload = dict(manifest=dict(width=100, height=80, source_sha256='a'*64,
                                source_frame_count=40,
                                frames=[dict(frame_idx=i+10, t=i*.04,
                                             source_pts_s=5+i*.04,
                                             image=f'frames/{i}.png') for i in range(5)]),
                   review=dict(schema_version=1, source_sha256='a'*64,
                               review_method='human', trials=trials or []))
    seam = r'''
const DATA=PAYLOAD;
const elements={}, downloads=[], storage={}, events={};
function element(tag='div') {return {tagName:tag.toUpperCase(),value:'',hidden:false,
 disabled:false,textContent:'',style:{},children:[],dataset:{},
 append(...items){this.children.push(...items);},replaceChildren(){this.children=[];},
 click(){if(!this.disabled&&this.onclick)this.onclick();},
 getBoundingClientRect(){return {left:10,top:20,width:50,height:40};}};}
global.document={getElementById(id){return elements[id]??=element();},
 createElement:element,querySelectorAll(selector){return [];},
 addEventListener(name,fn){events[name]=fn;}};
document.getElementById('warning-review-data').textContent=JSON.stringify(DATA);
global.window={addEventListener(name,fn){events[name]=fn;}};
global.confirm=()=>true;
global.localStorage={setItem(k,v){storage[k]=v;},getItem(k){return storage[k]||null;}};
global.Blob=class {constructor(parts){this.parts=parts;}};
global.URL={createObjectURL(blob){downloads.push(JSON.parse(blob.parts.join('')));return 'blob:x';},revokeObjectURL(){}};
function assert(value,message){if(!value)throw Error(message);}
function set(id,value){document.getElementById(id).value=String(value);}
function load(){const image=document.getElementById('frame-image');image.naturalWidth=100;image.naturalHeight=80;image.onload();}
'''.replace('PAYLOAD', json.dumps(payload))
    script = PAGE.read_text().split('<script>')[1].split('</script>')[0]
    subprocess.run([node, '-e', seam+script+'\n'+assertions], check=True,
                   capture_output=True, text=True, timeout=15)


def test_loss_marks_native_coordinates_and_download():
    run_page(r'''
assert(frames[0].frame_idx===10 && $('position').textContent.includes('5.000000'),'native index and PTS');
load();$('frame-image').onclick({clientX:35,clientY:40});
assert(marks[0].x_px===50&&marks[0].y_px===40,'scaled click maps to source pixels');
$('native-size').checked=true;
$('frame-image').onclick({clientX:34.92,clientY:40.12});
assert(marks[0].x_px===50&&marks[0].y_px===40,'native pixel survives fractional page layout');
assert($('mark-ring').style.width==='24%','uncertainty radius in native pixels');
set('window-first',10);set('window-last',14);set('onset-first',11);set('onset-last',12);set('trial-condition','cascade drill');
saveTrial();assert(review.trials.length===1,'loss saved');download();
assert(downloads.length===1&&downloads[0].trials[0].source_marks[0].frame_idx===10,'direct JSON download');
assert(downloads[0].source_sha256===DATA.manifest.source_sha256,'source bound');
assert(downloads[0].trials[0].condition==='cascade drill','optional condition retained');
''')


def test_invalid_overlap_correction_no_loss_and_unsaved_draft():
    run_page(r'''
set('window-first',10);set('window-last',12);set('onset-first',13);set('onset-last',12);
saveTrial();assert(!review.trials.length,'invalid onset rejected');
set('onset-first',11);saveTrial();assert(review.trials.length===1,'valid correction');
set('trial-kind','no_loss');kind();set('window-first',12);set('window-last',14);
saveTrial();assert(review.trials.length===1&&$('status').textContent.includes('overlap'),'inclusive endpoint overlap rejected');
set('window-first',13);saveTrial();assert(review.trials.length===2,'disjoint no loss saved');
const quiet=review.trials.find(t=>t.kind==='no_loss');
assert(!('onset_first_frame'in quiet)&&!('source_marks'in quiet),'no fabricated onset/mark');
editTrial(quiet.id);set('trial-notes','draft');touch();download();
assert(downloads.length===0,'unsaved draft download blocked');
saveTrial();download();assert(downloads.length===1,'correction downloadable');
''')


def test_no_loss_source_marks_and_kind_switch_preserve_observations():
    run_page(r'''
set('trial-kind','no_loss');kind();
load();$('frame-image').onclick({clientX:20,clientY:30});
assert(marks.length===1&&marks[0].frame_idx===10,'mark can be collected during no-loss review');
set('trial-kind','loss');kind();
assert(marks.length===1,'switching kind preserves observed mark');
set('trial-kind','no_loss');kind();
set('window-first',10);set('window-last',14);saveTrial();download();
const quiet=downloads[0].trials[0];
assert(quiet.kind==='no_loss'&&quiet.source_marks.length===1,'no-loss JSON can carry source marks');
assert(!('onset_first_frame'in quiet)&&!('onset_last_frame'in quiet),'no-loss JSON has no onset');
editTrial(quiet.id);set('trial-kind','loss');kind();
assert(marks.length===1,'editing and switching kind retains mark');
''')


def test_outside_clip_trials_preserved_and_image_failure_blocks_marking():
    outside = dict(id='earlier', kind='no_loss', first_frame=1, last_frame=5,
                   notes='previous review')
    run_page(r'''
const before=JSON.stringify(review.trials);editTrial('earlier');
assert(editing===null&&JSON.stringify(review.trials)===before,'outside clip read only');
download();assert(downloads[0].trials[0].notes==='previous review','outside annotations retained');
load();$('frame-image').onerror();$('frame-image').onclick({clientX:20,clientY:30});
assert(marks.length===0,'cannot mark failed image');
$('frame-image').naturalWidth=99;$('frame-image').onload();
assert(!ready,'dimension mismatch blocks marking');
''', [outside])


def test_template_is_standalone_and_has_one_payload():
    page = PAGE.read_text()
    assert page.count('__WARNING_REVIEW_DATA__') == 1
    assert '<script src=' not in page
    assert '<canvas' not in page


def test_recovery_preserves_resumed_outside_trial_and_assisted_provenance():
    outside = dict(id='protected', kind='no_loss', first_frame=1, last_frame=5,
                   condition='newer embedded metadata')
    run_page(r'''
assisted=true;review.review_method='model_assisted';
recovery={review:{...clone(review),review_method:'human',trials:[]},editing:null,
 fields:Object.fromEntries(fields.map(id=>[id,$(id).value])),marks:[],extra:{}};
embeddedReview.use='not_for_training';recovery.review.use='training_allowed';
$('recovery').hidden=false;const saved=storage[storageKey];persist();
assert(storage[storageKey]===saved,'pending recovery not silently overwritten');
$('restore-draft').click();
assert(review.trials[0].condition==='newer embedded metadata','outside resumed trial preserved');
assert(review.review_method==='model_assisted'&&$('review-method').disabled,'recovery cannot downgrade provenance');
assert(review.use==='not_for_training','recovery cannot change embedded consent metadata');
set('review-method','human');$('review-method').onchange();download();
assert(downloads[0].review_method==='model_assisted','export cannot downgrade assisted provenance');
''', [outside])


def test_legacy_marks_before_trial_are_retained_and_storage_is_revision_bound():
    trial = dict(id='legacy', kind='loss', first_frame=10, last_frame=14,
                 onset_first_frame=12, onset_last_frame=13,
                 source_marks=[dict(frame_idx=8, x_px=25, y_px=30, radius_px=4)])
    run_page(r'''
assert(!$('download-review').disabled,'valid pretrial source mark opens');
assert(storageKey.endsWith(JSON.stringify(DATA.review)),'local recovery bound to exact embedded revision');
download();assert(downloads[0].trials[0].source_marks[0].frame_idx===8,'pretrial mark retained');
editTrial('legacy');set('trial-notes','corrected');touch();saveTrial();download();
assert(downloads[1].trials[0].source_marks[0].frame_idx===8,'editing retains pretrial evidence');
''', [trial])
