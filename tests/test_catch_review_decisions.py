"""Exercise the state changes in the actual offline review page."""
import shutil
import subprocess
from pathlib import Path

import pytest


def test_partial_marks_import_and_uncertain_counts(tmp_path):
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
    checks = """
el('method').value = 'synthetic';
el('air').onclick();
const partial = receipt();
assert.equal(partial.pending, 1);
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
    program = tmp_path/"review.cjs"
    program.write_text(harness + script + checks)
    result = subprocess.run([node, str(program)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
