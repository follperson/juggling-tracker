"""Confirmed tracker centers require source-matched evidence across UI and eval."""

import shutil
import subprocess
from pathlib import Path

import pytest

from juggletrack.eval.focal_track import _Review


PAGE = Path(__file__).parents[1] / "src/juggletrack/data/source_review.html"


def _review(
    *,
    origin=True,
    method="model_assisted",
    state="airborne",
    center=(0.25, 0.5),
    evidence=True,
    mutate=None,
):
    document = {
        "schema_version": 1,
        "source_sha256": "a" * 64,
        "width": 100,
        "height": 80,
        "clock": "session_seconds_zero_at_first_source_pts",
        "timestamp_mode": "ffprobe_frame_pts_no_fallback",
        "source_pts_offset_s": 5.0,
        "target_t": 0.2,
        "kind": "focal_flight_review",
        "focal_id": "ball-1",
        "review_method": method,
        "frames": [
            {
                "frame_idx": 6,
                "t": 0.2,
                "source_pts_s": 5.2,
                "offset_s": 0.0,
                "image": "6.jpg",
                "state": state,
                "center": None if center is None else {"x": center[0], "y": center[1]},
            }
        ],
    }
    if origin:
        document["frames"][0]["center_origin"] = "confirmed_tracker"
    if evidence:
        document["model_evidence"] = {
            "kind": "experimental_pixel_track_overlay",
            "source_sha256": "a" * 64,
            "width": 100,
            "height": 80,
            "clock": "session_seconds_zero_at_first_source_pts",
            "timestamp_mode": "ffprobe_frame_pts_no_fallback",
            "source_pts_offset_s": 5.0,
            "tracker_report_sha256": "b" * 64,
            "frames": [
                {
                    "frame_idx": 6,
                    "source_pts_s": 5.2,
                    "t": 0.2,
                    "status": "observed",
                    "center": None if center is None else {"x": center[0], "y": center[1]},
                }
            ],
        }
    if mutate:
        mutate(document)
    return document


def test_python_focal_review_accepts_legacy_and_matching_confirmed_center():
    assert _Review.model_validate(_review()).frames[0].center_origin == "confirmed_tracker"
    legacy = _Review.model_validate(_review(origin=False, method="human", evidence=False))
    assert legacy.frames[0].center_origin is None


@pytest.mark.parametrize(
    "mutate,method,state,center,evidence",
    [
        (None, "human", "airborne", (0.25, 0.5), True),
        (None, "model_assisted", "uncertain", (0.25, 0.5), True),
        (
            lambda d: d["model_evidence"]["frames"][0].update(center={"x": 0.24, "y": 0.5}),
            "model_assisted",
            "airborne",
            (0.25, 0.5),
            True,
        ),
        (None, "model_assisted", "airborne", (0.25, 0.5), False),
        (
            lambda d: d["model_evidence"].update(source_sha256="c" * 64),
            "model_assisted",
            "airborne",
            (0.25, 0.5),
            True,
        ),
        (
            lambda d: d["model_evidence"].update(width=101),
            "model_assisted",
            "airborne",
            (0.25, 0.5),
            True,
        ),
        (
            lambda d: d["model_evidence"].update(clock="wrong"),
            "model_assisted",
            "airborne",
            (0.25, 0.5),
            True,
        ),
        (
            lambda d: d["model_evidence"].update(source_pts_offset_s=4.0),
            "model_assisted",
            "airborne",
            (0.25, 0.5),
            True,
        ),
        (
            lambda d: d["model_evidence"].update(tracker_report_sha256="bad"),
            "model_assisted",
            "airborne",
            (0.25, 0.5),
            True,
        ),
        (
            lambda d: d["model_evidence"]["frames"][0].update(status="seed"),
            "model_assisted",
            "airborne",
            (0.25, 0.5),
            True,
        ),
        (
            lambda d: d["model_evidence"]["frames"][0].update(frame_idx=7),
            "model_assisted",
            "airborne",
            (0.25, 0.5),
            True,
        ),
    ],
)
def test_python_focal_review_rejects_bad_confirmed_center_provenance(
    mutate, method, state, center, evidence
):
    with pytest.raises(ValueError):
        _Review.model_validate(
            _review(method=method, state=state, center=center, evidence=evidence, mutate=mutate)
        )


def test_import_export_roundtrip_preserves_origin_and_uncertain_transition_clears_it():
    node = shutil.which("node")
    if not node:
        pytest.skip("frontend regression requires node")
    page = PAGE.read_text()
    declarations = page[page.index("const states =") : page.index("let marks =")]
    validator = page[page.index("function validateReview(") : page.index("$('import').onchange")]
    start = page.index("    marks = next.map(")
    import_assignment = page[start : page.index("\n    $('hand').value", start)]
    export_assignment = page[
        page.index("  review.frames = manifest.frames.map(") : page.index(
            "\n", page.index("  review.frames = manifest.frames.map(")
        )
    ]
    change_state = page[page.index("function changeState(state)") : page.index("$('prev').onclick")]
    assert "if (state === 'uncertain' && marks[current].center_origin" in page
    script = (
        r"""
const assert=require('node:assert/strict');
const manifest={source_sha256:'a'.repeat(64),width:100,height:80,
 clock:'session_seconds_zero_at_first_source_pts',timestamp_mode:'ffprobe_frame_pts_no_fallback',
 source_pts_offset_s:5,target_t:.2,frames:[{frame_idx:6,t:.2,source_pts_s:5.2,offset_s:0,image:'6.jpg'}]};
let marks=[{state:'airborne',center:null}]; const palms=[{state:null,center:null}];
const nodes={};const $=id=>nodes[id] ||= {value:'',open:false};
const mark={frame_idx:6,t:.2,source_pts_s:5.2,offset_s:0,image:'6.jpg',state:'airborne',
 center:{x:.25,y:.5},center_origin:'confirmed_tracker'};
const evidence={kind:'experimental_pixel_track_overlay',source_sha256:'a'.repeat(64),width:100,height:80,
 clock:manifest.clock,timestamp_mode:manifest.timestamp_mode,source_pts_offset_s:5,
 tracker_report_sha256:'b'.repeat(64),frames:[{frame_idx:6,status:'observed',center:{x:.25,y:.5}}]};
let review={schema_version:1,kind:'focal_flight_review',focal_id:'ball-1',review_method:'model_assisted',
 source_sha256:manifest.source_sha256,width:100,height:80,clock:manifest.clock,timestamp_mode:manifest.timestamp_mode,
 source_pts_offset_s:5,target_t:.2,frames:[mark],model_evidence:evidence};
"""
        + declarations
        + validator
        + r"""
const untagged=structuredClone(review);untagged.frames[0].center_origin=null;
assert.equal(validateReview(untagged)[0].center_origin,undefined);
const next=validateReview(review);
"""
        + import_assignment
        + r"""
assert.equal(marks[0].center_origin,'confirmed_tracker');
"""
        + export_assignment
        + r"""
assert.equal(review.frames[0].center_origin,'confirmed_tracker');
// Unmodified legacy rows remain untagged on round trip.
const legacy=structuredClone(review);delete legacy.frames[0].center_origin;
const legacyNext=validateReview(legacy);
assert.equal(legacyNext[0].center_origin,undefined);
let current=0,guide=null,anchorIndices=[],dirty=false;
function render(){} function announce(){} function incomplete(){return false;}
$('sameFlight').checked=false;
"""
        + change_state
        + r"""
changeState('held');
assert.equal(marks[0].center.x,.25);assert.equal(marks[0].center_origin,'confirmed_tracker');
changeState('uncertain');
assert.equal(marks[0].center,null);assert.equal(marks[0].center_origin,undefined);
"""
    )
    result = subprocess.run([node, "-e", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
