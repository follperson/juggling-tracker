"""Exercise the state changes in the actual offline review page."""
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("live", [False, True, "parent"])
def test_partial_marks_import_and_uncertain_counts(tmp_path, live):
    node = shutil.which("node")
    if not node:
        pytest.skip("decision roundtrip requires Node")
    page = Path(__file__).parents[1]/"src/juggletrack/practice/catch_review.html"
    script = page.read_text().split("<script>")[1].split("</script>")[0]
    # Isolate browser state only. Run the shipped handlers and serialization.
    harness = """
const assert = require('node:assert/strict');
const manifest = {
  primary_count: 7, source_sha256: 'source', report_sha256: 'report', analysis_sha256: 'analysis',
  frames: {3: {t: 0.1, pts: 1.1}, 4: {t: 0.2, pts: 1.2}},
  candidates: [{arc: {id: 2, t_start: 0, t_end: 0.3, cx: 0, bx: 1, cy: 0, by: 0, ay: 1},
    event: {t: 0.2}, search_stream: null, frames: [3, 4], nearest: 3, neighbors: []}]
};
const elements = {};
const document = {
  getElementById(id) {
    return elements[id] ??= {textContent: id === 'data' ? JSON.stringify(manifest) : '',
      value: '', style: {}, parentElement: {style: {}}, complete: true, naturalWidth: 100,
      getAttribute(k) { return this[k]; }, replaceChildren() {}, setAttribute() {}};
  },
  addEventListener() {}
};
const window = {addEventListener() {}};
function Option() {}
"""
    if live:
        harness += """
manifest.live_session = {path: '<ledger>', sha256: 'ledgerhash', confirmation_count: 2,
  processed_horizon: 'partial_source', close_out_t: .2, source_duration_s: 1.,
  omitted_confirmations: [], unbound_confirmations: [], limitation: 'Replay inference'};
Object.assign(manifest.candidates[0], {live_confirmation_ambiguity: true,
  live_confirmations: [1, 2].map(i => ({confirmation_index: i, phase: 'feed', frame_idx: 4,
    state_t: .2, source_pts_s: 1.2, fit_id: 99, evidence_source: 'primary'}))});
"""
    if live == "parent":
        harness += """
const original = manifest.candidates[0];
const second = JSON.parse(JSON.stringify(original));
second.arc.id = 3;
second.event.t = .25;
manifest.candidates = [second, original];
manifest.unaugmented_report = {sha256: 'original-report-hash', candidates: [
  {arc_id: 2, search_stream: null, proposed_t: .2},
  {arc_id: 3, search_stream: null, proposed_t: .25}]};
"""
    checks = """
el('method').value = 'synthetic';
el('air').onclick();
const partial = receipt();
assert.equal(partial.pending, manifest.candidates.length);
assert.equal(partial.decisions[0].last_free.frame_idx, 3);
el('reset').onclick();
restore(partial);
assert.equal(row().last_free, 3);
step(1);
el('held').onclick();
el('accept').onclick();
assert.equal(receipt().count_after_review, 8);
const saved = receipt();
restore(saved);
restore(saved);
assert.equal(receipt().count_after_review, 8); // reload replaces decisions, never adds again
for (const key of ['source_sha256', 'report_sha256', 'count_after_review', 'pending']) {
  assert.throws(() => restore({...saved, [key]: 'wrong'}));
  assert.deepEqual(receipt(), saved);
}
const wrongFrame = JSON.parse(JSON.stringify(saved));
wrongFrame.decisions[0].first_retained.source_pts_s += 0.04;
assert.throws(() => restore(wrongFrame));
assert.deepEqual(receipt(), saved);
el('uncertain').onclick();
assert.equal(receipt().count_after_review, 7);
assert.equal(receipt().uncertain, 1);
assert.match(el('progress').textContent, /1 uncertain/);
el('image').naturalWidth = 0;
el('image').onerror();
assert.ok(el('held').disabled && el('air').disabled);
"""
    if live:
        checks += """
assert.match(el('live-evidence').textContent, /Confirmation #1.*Confirmation #2/);
assert.match(el('live-evidence').textContent, /Ambiguous repeated exact fit/);
assert.ok(el('live-provenance').textContent.includes('partial_source: 0.200000 / 1.000000 s'));
"""
    if live == "parent":
        checks += """
const currentReceipt = receipt();
const oldReceipt = JSON.parse(JSON.stringify(currentReceipt));
oldReceipt.report_sha256 = 'original-report-hash';
oldReceipt.decisions.reverse();
restore(oldReceipt);
restore(oldReceipt);
assert.deepEqual(receipt(), currentReceipt);
assert.equal(receipt().report_sha256, manifest.report_sha256);
for (const change of [
  d => d.report_sha256 = 'other-annotated-report',
  d => d.source_sha256 = 'other-source',
  d => d.decisions[1].arc_id = d.decisions[0].arc_id,
  d => d.decisions.pop(),
  d => delete d.decisions[0].arc_id,
  d => d.decisions[0].last_free = {frame_idx: 3, t: .11, source_pts_s: 1.1},
]) {
  const wrong = JSON.parse(JSON.stringify(oldReceipt));
  change(wrong);
  assert.throws(() => restore(wrong));
  assert.deepEqual(receipt(), currentReceipt);
}
"""
    program = tmp_path/"review.cjs"
    program.write_text(harness + script + checks)
    result = subprocess.run([node, str(program)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
