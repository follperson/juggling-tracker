"""Exercise the offline motion gallery without network or a browser dependency."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).parents[1] / "src/juggletrack/data/motion_paths.html"


def review():
    return dict(
        width=100, height=80, first_frame=10, last_frame=14,
        available_frame=19, available_t=0.36, delay_from_start_s=0.36,
        delay_from_end_s=0.2, camera_mode="estimated_translation",
        through_source_component=None,
        frames=[dict(frame=10+i, observed_t=i*.04, source_pts_s=2+i*.04,
                     available_t=(i+5)*.04, image=f"source/frame_{10+i}.png",
                     candidates=[dict(bbox_px=[20+i, 20, 4, 6], evidence_rank=2),
                                 dict(bbox_px=[60, 40, 5, 5], evidence_rank=1)])
                for i in range(5)],
        search=dict(status="REVIEW_ONLY", mode="translation_compensated",
                    paths=[dict(rank=1, component_indices=[0]*5, score=.1)],
                    pruning=dict(complete_eligible_count=2, output_cap_pruned=1)),
    )


def run_page(data, assertions):
    node = shutil.which("node")
    if not node:
        pytest.skip("motion gallery checks require node")
    script = PAGE.read_text().split("<script>")[1].split("</script>")[0]
    dom = r'''
const elements={};
function element(tag='div') {
  const item={tag,children:[],style:{setProperty(k,v){this[k]=v;}},attributes:{},checked:false,
    disabled:false,textContent:'',value:'',naturalWidth:0,naturalHeight:0};
  item.append=(...items)=>items.forEach(child=>{child.parent=item;item.children.push(child);});
  item.replaceChildren=(...items)=>{item.children=[];item.append(...items);};
  item.setAttribute=(k,v)=>{item.attributes[k]=v;};
  item.removeAttribute=k=>{delete item.attributes[k];delete item[k];};
  item.remove=()=>{item.parent.children=item.parent.children.filter(child=>child!==item);};
  item.querySelectorAll=selector=>{const found=[];function visit(p){p.children.forEach(c=>{if((c.className||'').split(' ').includes(selector.slice(1)))found.push(c);visit(c);});}visit(item);return found;};
  item.click=()=>{if(!item.disabled&&item.onclick)item.onclick();};
  item.focus=()=>{item.focused=true;};
  item.getBoundingClientRect=()=>({left:0,top:0,width:100,height:80});
  return item;
}
global.document={getElementById(id){return elements[id]??=element();},createElement:element};
elements.review=element();elements.review.textContent=JSON.stringify(DATA);
function assert(value,message){if(!value)throw Error(message);}
function loadOriginal(){elements.original.naturalWidth=DATA.width;elements.original.naturalHeight=DATA.height;elements.original.onload();}
'''
    subprocess.run([node, "-e", "const DATA="+json.dumps(data)+";\n"+dom+script+assertions],
                   check=True, capture_output=True, text=True, timeout=15)


def test_path_selection_uses_observed_crops_and_explicit_index_lookup():
    run_page(review(), r'''
assert(selectedPath===0 && !elements.overlays.checked,'first rank shown, clean original');
assert(elements.paths.children.length===1,'compact rank select');
loadOriginal();
assert(elements.crops.children.length===5,'five source crops');
assert(cropButtons[0].children[0].children[0].src==='source/frame_10.png','native PNG source');
assert(elements['path-detail'].textContent.includes('[0, 0, 0, 0, 0]'),'original indices');
cropButtons[2].click();
assert(!imageReady && elements.lookup.disabled,'new frame lookup waits for native dimensions');
loadOriginal();
assert(frameIndex===2 && selectedComponent===0,'crop opens its full original and component');
assert(elements.raw.href==='source/frame_12.png','raw original link');
assert(elements['frame-detail'].textContent.includes('2.080000'),'source PTS visible');
assert(elements.stage.querySelectorAll('.overlay').length===0,'overlays initially off');
elements.overlays.checked=true;elements.overlays.onchange();
assert(elements.stage.querySelectorAll('.overlay').length===2,'all components, including excluded');
elements.component.value='1';elements.lookup.click();
assert(elements.selection.textContent.includes('--through 12 1'),'explicit original index rerun');
assert(elements.selection.textContent.includes('Excluded from all'),'excluded component inspectable');
assert(elements.mode.textContent.includes('Unseeded'),'lookup does not silently pin');
elements.original.naturalWidth=100;elements.original.naturalHeight=80;
elements.original.onclick({clientX:62,clientY:42});
assert(selectedComponent===1,'image pixel selects original index');
''')


@pytest.mark.parametrize("status", ["ABSTAIN_UNRELIABLE_CAMERA", "NO_COMPLETE_PATHS"])
def test_abstention_keeps_originals_and_all_component_lookup(status):
    data = review()
    data["search"].update(status=status, paths=[])
    run_page(data, r'''
assert(elements.status.textContent.includes('inspectable'),'abstention explained');
assert(elements.paths.children.length===0 && elements.original.src==='source/frame_10.png','raw review survives');
loadOriginal();elements.components.children[1].click();
assert(elements.selection.textContent.includes('--through 10 1'),'excluded index still available');
assert(elements.timing.textContent.includes('first + 9'),'availability latency explicit');
''')


def test_camera_comparison_requires_explicit_switch_and_preserves_pin():
    data = review()
    data["fixed_camera_search"] = dict(data["search"], mode="fixed_camera")
    data["search"] = dict(status="ABSTAIN_UNRELIABLE_CAMERA", paths=[])
    data["through_source_component"] = [12, 1]
    run_page(data, r'''
assert(cameraMode==='original' && paths.length===0,'no silent fixed-camera fallback');
assert(elements.status.textContent.includes('camera translation is unreliable'),'original abstention');
assert(elements.camera.children.length===2,'both assumptions accessible');
elements.camera.value='fixed';elements.camera.onchange();
assert(paths.length===1 && selectedPath===0,'explicit mode switch shows first rank');
assert(elements.status.textContent.includes('Explicit fixed-camera comparison'),'assumption labeled');
assert(elements.mode.textContent.includes('--through 12 1'),'reviewer pin retained');
elements.camera.value='original';elements.camera.onchange();
assert(paths.length===0 && elements.crops.children.length===0,'return to original abstention');
''')


def test_invalid_lookup_and_paths_do_not_select_negative_or_out_of_range_indices():
    data = review()
    data["search"]["paths"] += [dict(rank=2, component_indices=[-1]*5),
                                 dict(rank=3, component_indices=[100]*5)]
    run_page(data, r'''
assert(paths.length===1,'invalid path indices omitted');
loadOriginal();
for(const value of ['-1','1.2','1e0','Infinity','999','']) {
 elements.component.value=value;elements.lookup.click();
 assert(selectedComponent===null,'invalid lookup rejected: '+value);
}
selectPath(-1);openFrame(-1);assert(selectedPath===0 && frameIndex===0,'negative handler values rejected');
''')


@pytest.mark.parametrize("url", ["../private.png", "source/../private.png", "//host/x.png",
                                  "https://host/x.png", "javascript:alert(1)",
                                  "source/%2e%2e/x.png", "source\\x.png"])
def test_unsafe_image_urls_are_rejected_before_image_assignment(url):
    data = review()
    data["frames"][0]["image"] = url
    run_page(data, r'''
assert(elements.status.textContent.startsWith('Cannot open'),'bad URL explained');
assert(!elements.original || !elements.original.src,'no unsafe image assignment');
assert(elements.lookup.disabled,'invalid metadata disables lookup');
''')


def test_missing_image_and_dimension_mismatch_are_explained():
    run_page(review(), r'''
elements.original.onerror();assert(elements['image-status'].textContent.includes('failed to load'),'missing PNG');
elements.original.naturalWidth=20;elements.original.naturalHeight=20;elements.original.onload();
assert(elements['image-status'].textContent.includes('Unexpected image dimensions'),'dimension mismatch');
elements.original.onclick({clientX:62,clientY:42});assert(selectedComponent===null,'no incorrect pixel lookup');
''')


def test_page_embeds_export_schema_and_needs_no_external_assets():
    source = PAGE.read_text()
    assert source.count("<!--PATH-REPORT-->") == 1
    assert '<script id="review" type="application/json">' in source
    assert "fetch(" not in source
    assert 'src="http' not in source
    assert "innerHTML" not in source


def test_pixel_boundaries_and_mode_changes_clear_stale_lookup_and_overlays():
    data = review()
    data["fixed_camera_search"] = dict(data["search"], mode="fixed_camera")
    data["frames"][0]["candidates"].append(dict(bbox_px=[60, 40, 3, 3]))
    run_page(data, r'''
loadOriginal();inspectComponent(0);elements.overlays.checked=true;renderBoxes();
assert(selectedComponent===0,'initial lookup');
elements.original.onclick({clientX:24,clientY:22});
assert(selectedComponent===null && elements.component.value==='','half-open right boundary clears lookup');
inspectComponent(0);elements.original.onclick({clientX:61,clientY:41});
assert(selectedComponent===null && elements.selection.textContent.includes('Overlapping'),'overlap clears stale selection');
inspectComponent(0);elements.camera.value='fixed';elements.camera.onchange();
assert(selectedComponent===null && !elements.selection.textContent.includes('Retained path ranks'),'mode clears lookup');
assert(elements.stage.querySelectorAll('.overlay').length===0,'mode clears old overlay');
assert(!elements.overlays.checked,'mode resets overlay checkbox to match cleared boxes');
inspectComponent(0);openFrame(1);
assert(!imageReady && elements.lookup.disabled && elements.overlays.disabled,'loading gates controls');
assert(elements.stage.querySelectorAll('.overlay').length===0,'loading clears boxes');
inspectComponent(1);assert(selectedComponent===null,'loading blocks direct lookup');
loadOriginal();elements.original.onerror();
assert(!imageReady && elements.lookup.disabled,'failed original gates controls');
''')


def test_rank_navigation_defaults_to_first_and_updates_five_crops():
    data = review()
    data["search"]["paths"].append(dict(rank=2, component_indices=[1]*5))
    run_page(data, r'''
assert(selectedPath===0 && elements.previous.disabled && !elements.next.disabled,'rank one default');
elements.next.click();assert(selectedPath===1 && elements.next.disabled,'next rank');
assert(elements['path-detail'].textContent.includes('[1, 1, 1, 1, 1]'),'next observations');
elements.previous.click();assert(selectedPath===0,'previous rank');
elements.paths.value='1';elements.paths.onchange();assert(selectedPath===1,'accessible rank select');
''')
