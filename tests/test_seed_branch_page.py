"""Exercise the seed-branch review handlers with a small DOM seam."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest


PAGE = Path(__file__).parents[1] / "src/juggletrack/data/seed_branch_review.html"


def review():
    return dict(
        width=100,
        height=80,
        tracker_status="observed",
        lookahead_s=0.08,
        frames=[
            dict(frame_idx=index + 10, t=index * 0.04, source_pts_s=5 + index * 0.04,
                 image=f"source/frame_{index}.png",
                 **({"box_px": [10, 20, 30, 40]} if index == 0 else {}))
            for index in range(3)
        ],
        branches=[
            dict(ordinary_rank=1, ordinary_selected=True,
                 first=dict(box_px=[30, 20, 50, 40], center_px=[40, 30], area_px=300,
                            prediction_distance_px=0),
                 next_status="observed",
                 next_candidates=[
                     dict(box_px=[35, 20, 55, 40], center_px=[45, 30], area_px=300,
                          prediction_distance_px=3),
                     dict(box_px=[60, 20, 80, 40], center_px=[70, 30], area_px=300,
                          prediction_distance_px=25),
                 ]),
            dict(ordinary_rank=2, ordinary_selected=False,
                 first=dict(box_px=[50, 20, 70, 40], center_px=[60, 30], area_px=300,
                            prediction_distance_px=4),
                 next_status="abstained_ambiguous_components",
                 next_candidates=[
                     dict(box_px=[35, 20, 55, 40], center_px=[45, 30], area_px=300,
                          prediction_distance_px=8),
                     dict(box_px=[60, 20, 80, 40], center_px=[70, 30], area_px=300,
                          prediction_distance_px=8),
                 ]),
        ],
    )


def run_page(data, assertions):
    node = shutil.which("node")
    if not node:
        pytest.skip("seed branch page checks require node")
    source = PAGE.read_text()
    script = source.split("<script>")[1].split("</script>")[0]
    dom = r'''
const elements = {};
function element(tag='div') {
  const node={tag,children:[],style:{setProperty(key,value){this[key]=value;}},disabled:false,
    checked:false,hidden:false,textContent:'',className:'',attributes:{},naturalWidth:0,naturalHeight:0};
  Object.defineProperty(node,'id',{set(value){this._id=value;elements[value]=this;},get(){return this._id;}});
  node.append=(...items)=>{for(const item of items){item.parent=node;node.children.push(item);}};
  node.replaceChildren=(...items)=>{node.children.forEach(child=>child.parent=null);node.children=[];node.append(...items);};
  node.remove=()=>{if(node.parent)node.parent.children=node.parent.children.filter(child=>child!==node);};
  node.setAttribute=(key,value)=>{node.attributes[key]=value;};
  node.getAttribute=(key)=>node.attributes[key];
  node.querySelectorAll=(selector)=>{
    const wanted=selector.slice(1);const found=[];
    const visit=current=>{for(const child of current.children){if((child.className||'').split(' ').includes(wanted))found.push(child);visit(child);}};
    visit(node);return found;
  };
  node.click=()=>{if(!node.disabled&&node.onclick)node.onclick();};
  return node;
}
global.document={getElementById(id){return elements[id]??=element();},
  createElement:element,querySelector(){return {content:'b'.repeat(64)};}};
elements.review=element();elements.review.textContent=JSON.stringify(DATA);
elements.overlays=element();elements.native=element();elements.frames=element();
elements.status=element();elements.timing=element();elements.branches=element();
elements.comparison=element();elements['next-list']=element();
function assert(value,message){if(!value)throw Error(message);}
function loadAll(){images.forEach(image=>{image.naturalWidth=DATA.width;image.naturalHeight=DATA.height;image.onload();});}
'''
    dom = "const DATA=" + json.dumps(data) + ";\n" + dom
    subprocess.run([node, "-e", dom + script + "\n" + assertions], check=True,
                   capture_output=True, text=True, timeout=15)


def test_explicit_branch_comparison_starts_unselected_and_marks_candidates_as_suggestions():
    run_page(review(), r'''
assert(!elements.overlays.checked && selectedBranch===null,'source-only start');
assert(!ready && branchButtons.every(button=>button.disabled),'wait for all native images');
assert(stages.every(stage=>stage.querySelectorAll('.overlay').length===0),'no initial overlays');
loadAll();assert(ready && comparisonAvailable && selectedBranch===null,'image load does not select');
branchButtons[0].click();assert(selectedBranch===0,'explicit first branch selection');
assert(stages.every(stage=>stage.querySelectorAll('.overlay').length===0),'comparison overlays stay off');
elements.overlays.checked=true;elements.overlays.onchange();
assert(stages[0].querySelectorAll('.seed-box').length===1,'seed box shown on request');
assert(stages[1].querySelectorAll('.first-box').length===1,'selected first hypothesis shown');
assert(stages[2].querySelectorAll('.closest-observed').length===1,'nearest observed suggestion distinguished');
assert(stages[2].querySelectorAll('.next-box').length===2,'all eligible second boxes shown');
assert(selectedBranch===0 && elements['next-list'].children.length===2,'no successor choice made automatically');
branchButtons[1].click();assert(selectedBranch===1,'explicit alternate branch selection');
assert(stages[2].querySelectorAll('.closest-ambiguous').length===2,'ambiguous nearest tie remains plural');
assert(elements.comparison.textContent.includes('ambiguous'),'ambiguity is labeled');
''')


def test_missing_native_image_disables_comparison_but_leaves_source_review():
    run_page(review(), r'''
loadAll();assert(comparisonAvailable,'three originals loaded');
branchButtons[0].click();
images[1].onerror();assert(!comparisonAvailable && selectedBranch===null,'missing image clears comparison');
assert(branchButtons.every(button=>button.disabled),'comparison choices disabled');
assert(elements.status.textContent.includes('failed to load'),'failure explained');
assert(images[0].src==='source/frame_0.png' && images[2].src==='source/frame_2.png','other source images remain in gallery');
''')


def test_clock_gap_keeps_first_hypothesis_inspectable_and_explains_stop():
    data = review()
    data["branches"][0]["next_status"] = "abstained_clock_gap"
    data["branches"][0]["next_candidates"] = []
    run_page(data, r'''
loadAll();assert(ready && comparisonAvailable,'source images allow inspection');
branchButtons[0].click();assert(selectedBranch===0,'clock gap does not block first hypothesis inspection');
elements.overlays.checked=true;elements.overlays.onchange();
assert(stages[1].querySelectorAll('.first-box').length===1,'first box remains inspectable');
assert(elements['next-list'].children.map(node=>node.textContent).join(' ').includes('source PTS gap'),'lookahead stop is explained');
''')


def test_exporter_placeholders_and_branch_schema_are_bound_in_page():
    page = PAGE.read_text()
    assert page.count("<!--MOTION-REVIEW-->") == 1
    assert page.count("<!--REVIEW-SHA-->") == 1
    assert '<script id="review" type="application/json">' in page
    assert "review.lookahead_s" in page
    assert "prediction_distance_px" in page
    assert "The page leaves identity decisions to you." in page
