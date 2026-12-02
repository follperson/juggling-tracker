"""Explicit confirmation copies one visible observed tracker center only."""

import shutil
import subprocess
from pathlib import Path

import pytest


PAGE = Path(__file__).parents[1] / "src/juggletrack/data/source_review.html"


def test_confirm_tracker_center_is_explicit_bounded_and_provenance_preserving():
    node = shutil.which("node")
    if not node:
        pytest.skip("frontend regression requires node")
    page = PAGE.read_text()
    assert '<button id="confirmTrackCenter" type="button" disabled>' in page
    assert "button.hidden = !seedOverlay" in page
    assert "marks[current].center_origin = 'confirmed_tracker'" in page
    assert "delete marks[current].center_origin" in page
    assert "row.center_origin !== 'confirmed_tracker'" in page
    assert (
        "Confirmed tracker center lacks matching observed model evidence and assisted provenance."
        in page
    )
    eligibility = page[
        page.index("function canConfirmTrackCenter()") : page.index(
            "// One explicit, frame-local action"
        )
    ]
    action = page[
        page.index("$('confirmTrackCenter').onclick = () => {") : page.index(
            "function select(index)"
        )
    ]
    script = (
        r"""
const assert=require('node:assert/strict');
const nodes={};
function element(){return {disabled:false,complete:true,naturalWidth:100,naturalHeight:100,currentSrc:'http://example.test/frame-10.jpg',getAttribute(k){return k==='src'?this.src:null;},addEventListener(){},style:{},value:'',textContent:''};}
const $=id=>nodes[id] ||= element();
const document={baseURI:'http://example.test/'};
const manifest={frames:[{frame_idx:10,image:'frame-10.jpg',source_pts_s:1.25}],width:100,height:100};
let marks=[{state:'airborne',center:null}], current=0, seedShown=true, seedSeen=false, seedEvidence=null;
let regionMode=false, dirty=false;
const visible=['airborne','held','falling'];
let seedOverlay={frames:[{frame_idx:10,source_pts_s:1.25,status:'observed',center:{x:.25,y:.75}}]};
const assistedMethod=method=>(seedSeen&&method==='human'?'model_assisted':method);
function announce(message){$('message').textContent=message;}
function render(){}
$('source').src='frame-10.jpg';$('method').value='human';$('target').value='ball';
"""
        + eligibility
        + action
        + r"""
assert.equal(canConfirmTrackCenter(),true);
$('confirmTrackCenter').onclick();
assert.deepEqual(marks[0].center,{x:.25,y:.75});
assert.equal(marks[0].state,'airborne');assert.equal(dirty,true);
assert.equal(seedSeen,true);assert.equal($('method').value,'model_assisted');
// Export/import provenance uses the existing sticky evidence mechanism.
assert.equal(seedEvidence,seedOverlay);
assert.equal(assistedMethod('human'),'model_assisted');
// Repeated confirmation cannot overwrite a center; manual edits/deletes remain outside this action.
marks[0].center={x:.1,y:.2};assert.equal(canConfirmTrackCenter(),false);
// Visible states qualify; uncertain, occluded, pending, palm and region drawing do not.
marks[0].center=null;
for(const state of ['uncertain','occluded',null]){marks[0].state=state;assert.equal(canConfirmTrackCenter(),false);}
marks[0].state='held';$('target').value='palm';assert.equal(canConfirmTrackCenter(),false);
$('target').value='ball';regionMode=true;assert.equal(canConfirmTrackCenter(),false);regionMode=false;
// Only an ordinary observed tracker center for the selected frame qualifies.
for(const row of [
 {...seedOverlay.frames[0],status:'seed'},
 {...seedOverlay.frames[0],status:'abstained_no_pixel_component'},
 {...seedOverlay.frames[0],center:null},
 {...seedOverlay.frames[0],frame_idx:11},
 {...seedOverlay.frames[0],source_pts_s:2},
 {...seedOverlay.frames[0],center:{x:1,y:.5}},
]){seedOverlay.frames=[row];assert.equal(canConfirmTrackCenter(),false);}
seedOverlay.frames=[{frame_idx:10,status:'observed',center:{x:.5,y:.5}}];
for(const change of [()=>{seedShown=false},()=>{seedShown=true;$('source').complete=false},()=>{$('source').complete=true;$('source').src='wrong.jpg'},()=>{$('source').src='frame-10.jpg';$('source').currentSrc='http://example.test/old.jpg'},()=>{$('source').naturalWidth=99},()=>{$('source').src='frame-10.jpg';seedOverlay=null}]){
 seedShown=true;$('source').complete=true;$('source').naturalWidth=100;$('source').naturalHeight=100;$('source').currentSrc='http://example.test/frame-10.jpg';$('source').src='frame-10.jpg';seedOverlay={frames:[{frame_idx:10,status:'observed',center:{x:.5,y:.5}}]};
 change();assert.equal(canConfirmTrackCenter(),false);
}
"""
    )
    result = subprocess.run([node, "-e", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
