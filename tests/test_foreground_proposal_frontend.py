"""Proposal judgements must stay bound to one original frame and proposal."""
import shutil
import subprocess
from pathlib import Path

import pytest


PAGE = Path(__file__).parents[1] / 'src/juggletrack/data/source_review.html'


def test_proposal_judgement_association_geometry_and_unavailable_states():
    node = shutil.which('node')
    if not node:
        pytest.skip('frontend regression requires node')
    page = PAGE.read_text()
    geometry = page[page.index('function placeSourceBox('):page.index('function renderRegionBox(')]
    controls = page[page.index('let rejection = null,'):page.index('function resetRegion(')]
    script = r'''
const assert=require('node:assert/strict');
const nodes={};
function element(){return {hidden:true,disabled:false,style:{},value:'',textContent:'',selectedIndex:-1,
 children:[],replaceChildren(){this.children=[];this.selectedIndex=-1;},
 append(child){this.children.push(child);if(this.selectedIndex<0)this.selectedIndex=0;},
 get length(){return this.children.length;}};}
const $=id=>nodes[id] ||= element();
const document={createElement:()=>element()};
const manifest={source_sha256:'a'.repeat(64),width:1080,height:1920,source_pts_offset_s:2,
 clock:'session_seconds_zero_at_first_source_pts',timestamp_mode:'ffprobe_frame_pts_no_fallback',
 frames:[{frame_idx:714,source_pts_s:25.759578},{frame_idx:715,source_pts_s:25.792856}]};
let rect={left:120,top:-530,width:270,height:480};
function regionImageRect(){return rect;}
$('stage').getBoundingClientRect=()=>({left:100,top:-550});
let seedShown=true,current=0;
const rejected={search_box_px:[348,550,738,940],total:2,examples:[
 {box_px:[432,720,591,940],area_px:15117,explanation:'Touches bottom'},
 {box_px:[540,796,544,800],area_px:16,explanation:'Too small'}]};
const preview={status:'proposals',total:2,proposals:[
 {box_px:[525,724,588,792],center_px:[554.3,757.3],area_px:3180,prediction_distance_px:16.7,segmentation:'foreground'},
 {box_px:[610,810,630,850],center_px:[620,830],area_px:700,prediction_distance_px:60,segmentation:'foreground'}]};
const seedOverlay={...manifest,tracker_report_sha256:'b'.repeat(64),frames:[
 {frame_idx:714,status:'abstained_no_pixel_component',center:null,foreground_preview:preview},
 {frame_idx:715,status:'abstained_no_pixel_component',center:null,foreground_preview:preview}]};
'''+geometry+controls+r'''
showRejections(null,null,715,{rejected_box_px:[432,720,540,912]});
assert.equal($('rejectedBox').hidden,false);
assert.deepEqual($('rejectedBox').style,{left:'128px',top:'200px',width:'27px',height:'48px'});
positionRejections();
assert.equal($('rejectedBox').hidden,false);
showRejections(null,null,null);
assert.equal($('rejectedBox').hidden,true);
showRejections(rejected,preview,714);
assert.equal($('rejectionChoice').selectedIndex,0);
assert.equal($('searchBox').hidden,true);assert.equal($('rejectedBox').hidden,true);
assert.equal($('foregroundBox').hidden,false);
assert.deepEqual($('foregroundBox').style,{left:'151.25px',top:'201px',width:'15.75px',height:'17px'});
assert.equal($('exportForegroundReview').disabled,true);
$('foregroundVerdict').value='ball_isolated';$('foregroundVerdict').onchange();
assert.deepEqual(foregroundJudgement,{frame_idx:714,proposal_index:0,verdict:'ball_isolated'});
assert.equal($('exportForegroundReview').disabled,false);
// Resizing is presentation only, preserving an intentional judgement.
rect={left:100,top:-550,width:1080,height:1920};positionRejections();
assert.deepEqual($('foregroundBox').style,{left:'525px',top:'724px',width:'63px',height:'68px'});
assert.equal(foregroundJudgement.verdict,'ball_isolated');
$('rejectionChoice').selectedIndex=1;$('rejectionChoice').onchange();
assert.equal(foregroundJudgement,null);assert.equal($('foregroundVerdict').value,'');
assert.equal($('exportForegroundReview').disabled,true);
$('foregroundVerdict').value='uncertain';$('foregroundVerdict').onchange();
assert.equal(foregroundJudgement.proposal_index,1);
showRejections(rejected,preview,715);assert.equal(foregroundJudgement,null);
assert.equal($('exportForegroundReview').disabled,true);
// Switching to rejected evidence hides the cyan box and removes its verdict.
$('rejectionChoice').selectedIndex=2;$('rejectionChoice').onchange();
assert.equal($('foregroundBox').hidden,true);assert.equal($('rejectedBox').hidden,false);
assert.equal($('searchBox').hidden,false);assert.equal($('foregroundReviewPanel').hidden,true);
assert.equal($('rejectionReason').textContent,'Touches bottom');
for(const status of ['no_viable_proposal','insufficient_background','empty_search','proposals']){
 showRejections(null,{status,total:0,proposals:[]},715);
 assert.equal($('foregroundReviewPanel').hidden,true);assert.equal($('foregroundBox').hidden,true);
 assert.equal($('exportForegroundReview').disabled,true);assert.ok($('foregroundStatus').textContent);
}
showRejections(null,null,null);assert.equal($('foregroundStatus').hidden,true);
assert.equal($('foregroundBox').hidden,true);
const result=buildForegroundReview(seedOverlay,manifest.frames[0],1,'ball_mixed_with_background','synthetic');
assert.equal(result.kind,'foreground_proposal_review');assert.equal(result.proposal_index,1);
assert.deepEqual(result.proposal.box_px,[610,810,630,850]);
assert.equal(result.frame_idx,714);assert.equal(result.source_pts_s,25.759578);
assert.equal(result.source_pts_offset_s,2);assert.equal(result.review_method,'synthetic');
assert.equal(result.tracker_report_sha256,'b'.repeat(64));
assert.ok(!('state' in result));assert.ok(!('center' in result));assert.ok(!('seed' in result));
assert.throws(()=>buildForegroundReview(seedOverlay,manifest.frames[0],0,'','synthetic'));
assert.throws(()=>buildForegroundReview(seedOverlay,manifest.frames[0],0,'uncertain','human'));
assert.throws(()=>buildForegroundReview(seedOverlay,manifest.frames[0],5,'uncertain','synthetic'));
assert.throws(()=>buildForegroundReview({...seedOverlay,tracker_report_sha256:'bad'},manifest.frames[0],0,'uncertain','synthetic'));
assert.throws(()=>buildForegroundReview({...seedOverlay,source_sha256:'c'.repeat(64)},manifest.frames[0],0,'uncertain','synthetic'));
'''
    result = subprocess.run([node, '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_color_conflict_import_and_explanation_keep_existing_model_format():
    node = shutil.which('node')
    if not node:
        pytest.skip('frontend regression requires node')
    page = PAGE.read_text()
    validate = page[page.index('function validateModelEvidence('):page.index('function incomplete(')]
    render = page[page.index('  if (seedShown && seed) {'):page.index("  $('center').textContent")]
    script = r'''
const assert=require('node:assert/strict');
const manifest={source_sha256:'a'.repeat(64),width:300,height:200,
 clock:'session_seconds_zero_at_first_source_pts',timestamp_mode:'ffprobe_frame_pts_no_fallback',
 source_pts_offset_s:0,frames:[{frame_idx:1,t:.04,source_pts_s:.04}]};
const seedOverlay=null;
const conflict={prediction_pixel_px:[100,100],rejected_box_px:[71,71,130,130],reasons:['area_above_maximum']};
const original={...manifest,kind:'experimental_pixel_track_overlay',tracker_report_sha256:'b'.repeat(64),
 frames:[{frame_idx:1,status:'abstained_ambiguous_components',center:null,color_conflict:conflict}]};
'''+validate+r'''
assert.deepEqual(validateModelEvidence(original).frames[0].color_conflict,conflict);
const legacy=structuredClone(original);delete legacy.frames[0].color_conflict;
assert.equal(validateModelEvidence(legacy).frames[0].center,null);
for (const change of [{prediction_pixel_px:[-1,100]}, {reasons:['prediction_distance_above_maximum']}]) {
 const bad=structuredClone(original);Object.assign(bad.frames[0].color_conflict,change);
 assert.throws(()=>validateModelEvidence(bad),/Invalid stopped color conflict/);
}
const nodes={};const $=id=>nodes[id]||=( {style:{},textContent:''});
const seedShown=true,seed=original.frames[0],f={frame_idx:1},rejection=null;
'''+render+r'''
assert.match($('seedStatus').textContent,/predicted pixel \(100, 100\)/);
assert.match($('seedStatus').textContent,/area above maximum/);
assert.match($('seedStatus').textContent,/orange outline/);
'''
    subprocess.run([node, '-e', script], check=True, capture_output=True, text=True)
