"""Uncounted observed fits use the existing source review without minting events."""
import json

import pytest

from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.eval.fitted_receptions import review_fitted_receptions
from juggletrack.practice.catch_review import export_catch_review
from juggletrack.types import SessionResult
from tests.test_catch_differences import flight, session, write_run
from tests import test_catch_differences as helpers

inputs = helpers.inputs


def test_uncounted_fit_queues_observations_without_handline_or_run(inputs, tmp_path):
    video, times, points, directory, _ = inputs
    uncounted = SessionResult(arcs=[flight()], hand_line_y=.1)
    write_run(directory, video, times, uncounted, points)
    before = {p: p.read_bytes() for p in directory.iterdir()}
    report_path = tmp_path / "candidates.json"
    result = CliRunner().invoke(app, ["balls", "review-fitted-receptions", str(video),
                                      "--analysis", str(directory), "--out", str(report_path)])
    assert result.exit_code == 0, result.output
    report = json.loads(report_path.read_text())
    candidate, = report["candidates"]
    assert candidate["arc"] == flight().model_dump()
    assert candidate["event"]["t"] == flight().t_end
    assert candidate["event_reference"] == "observed_flight_end"
    assert candidate["physical_contact_verified"] is False
    assert report["primary"]["reported_catches"] == 0
    for phase in candidate["witnesses"]["detector"].values():
        assert phase["supported"] and len(phase["points"]) >= 3
        assert all(p["source_pts_s"] == times[p["frame_idx"]] for p in phase["points"])
    manifest = export_catch_review(video, report_path, directory / "analysis.json", tmp_path / "page")
    assert manifest["primary_count"] == 0
    assert manifest["candidates"][0]["event_reference"] == "observed_flight_end"
    assert all(path.read_bytes() == payload for path, payload in before.items())


def test_counted_fit_and_missing_descent_are_not_queued(inputs):
    video, times, points, directory, _ = inputs
    write_run(directory, video, times, session(flight()), points)
    assert review_fitted_receptions(video, directory)["candidates"] == []
    write_run(directory, video, times, SessionResult(arcs=[flight()]), points[:7])
    report = review_fitted_receptions(video, directory)
    assert report["candidates"] == []
    assert report["rejected"] == {"insufficient_observed_rise_or_fall": 1}


def test_source_binding_is_required(inputs):
    import pytest

    video, times, points, directory, _ = inputs
    write_run(directory, video, times, SessionResult(arcs=[flight()]), points)
    path = directory / "analysis.json"
    data = json.loads(path.read_text())
    data["meta"]["detector_source_sha256"] = "0" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="bound to this video"):
        review_fitted_receptions(video, directory)


def test_duplicate_uncounted_fit_ids_cannot_offer_two_accepted_additions(inputs):
    video, times, points, directory, _ = inputs
    write_run(directory, video, times, SessionResult(arcs=[flight(), flight(99)]), points)
    report = review_fitted_receptions(video, directory)
    assert report["candidate_count"] == 0
    assert report["rejected"] == {"ambiguous_uncounted_pair": 2}


def test_time_interleaved_same_direction_fits_abstain_even_with_different_coefficients(inputs):
    video, times, points, directory, _ = inputs
    # A partially shifted fit can represent the same physical incoming ball.
    other = flight(99, .1)
    observations = points + [p.model_copy(update={"frame_idx": p.frame_idx + 1, "t": p.t + .1})
                             for p in points]
    write_run(directory, video, times, SessionResult(arcs=[flight(), other]), observations)
    report = review_fitted_receptions(video, directory)
    assert report["candidate_count"] == 0
    assert report["rejected"] == {"ambiguous_uncounted_pair": 2}


def live_ledger(path, video, times, fits=None, *, legacy=False):
    from juggletrack.pipeline.source_binding import sha256_file

    fits = [flight()] if fits is None else fits
    rows = [dict(frame_idx=20, clock_mode='file_pts', phase='feed', state_t=2.,
                 source_pts_s=times[20], source_session_t=2.,
                 source_pts_mode='ffprobe_native_frame_pts', estimated_event_t=1.,
                 x=.5, hand_line_y=.5, fit=a.model_dump() if a is not None else None)
            for a in fits]
    if legacy:
        for row in rows:
            row.pop('source_pts_mode')
            row.pop('source_session_t')
    data = dict(t=3., catches_total=len(rows), catch_events=dict(schema_version=1,
        source=str(video), source_sha256=sha256_file(video), config={}, confirmations=rows))
    path.write_text(json.dumps(data))
    return data


def test_live_exact_geometry_ignores_local_id_preserves_multiplicity_and_page(inputs, tmp_path):
    video, times, points, directory, _ = inputs
    write_run(directory, video, times, SessionResult(arcs=[flight()]), points)
    ledger = tmp_path / 'live.json'
    live_ledger(ledger, video, times, [flight(999), flight(17)])
    report = review_fitted_receptions(video, directory, ledger)
    import hashlib
    standard = (json.dumps(review_fitted_receptions(video, directory), indent=2, allow_nan=False) + '\n').encode()
    assert report['unaugmented_report']['sha256'] == hashlib.sha256(standard).hexdigest()
    candidate, = report['candidates']
    assert [r['confirmation_index'] for r in candidate['live_confirmations']] == [1, 2]
    assert [r['fit_id'] for r in candidate['live_confirmations']] == [999, 17]
    assert candidate['live_confirmation_ambiguity']
    assert candidate['event']['t'] == flight().t_end
    assert report['primary']['reported_catches'] == 0
    assert report['live_session']['confirmation_count'] == 2
    report_path = tmp_path / 'report.json'
    report_path.write_text(json.dumps(report))
    manifest = export_catch_review(video, report_path, directory / 'analysis.json', tmp_path / 'page')
    assert manifest['live_session'] == report['live_session']
    assert manifest['candidates'][0]['live_confirmations'] == candidate['live_confirmations']
    assert manifest['candidates'][0]['live_confirmation_ambiguity'] is True
    page = (tmp_path / 'page/index.html').read_text()
    assert 'Ambiguous repeated exact fit.' in page and 'never live HUD' in page


def test_moved_live_report_reopens_downloaded_decisions(inputs, tmp_path):
    import shutil
    import subprocess

    node = shutil.which('node')
    if not node:
        pytest.skip('decision roundtrip requires Node')
    video, times, points, directory, _ = inputs
    write_run(directory, video, times, SessionResult(arcs=[flight()]), points)
    ledger = tmp_path / 'live.json'
    live_ledger(ledger, video, times)

    def page(root, source, analysis, live):
        report = root / 'report.json'
        gallery = root / 'page'
        for args in [
            ['balls', 'review-fitted-receptions', str(source), '--analysis', str(analysis),
             '--live-session', str(live), '--out', str(report)],
            ['catch-review-page', str(source), str(report), '--primary-analysis',
             str(analysis / 'analysis.json'), '--out', str(gallery)],
        ]:
            result = CliRunner().invoke(app, args)
            assert result.exit_code == 0, result.output
        html = (gallery / 'index.html').read_text()
        manifest = json.loads(html.split('<script id="data" type="application/json">')[1]
                              .split('</script>')[0])
        return manifest, html.split('<script>')[1].split('</script>')[0]

    original, script = page(tmp_path, video, directory, ledger)
    moved = tmp_path / 'relocated'
    moved.mkdir()
    for path in [video, directory, ledger]:
        shutil.move(path, moved / path.name)
    relocated, _ = page(moved, moved / video.name, moved / directory.name, moved / ledger.name)
    assert original['report_sha256'] != relocated['report_sha256']
    assert original['review_content_sha256'] == relocated['review_content_sha256']
    # A ledger with the same name and geometry but different configuration is
    # valid input, yet must not inherit the earlier review's content identity.
    changed = json.loads((moved / ledger.name).read_text())
    changed['catch_events']['config']['min_arc_points'] = 99
    (moved / ledger.name).write_text(json.dumps(changed))
    other = tmp_path / 'different-ledger'
    other.mkdir()
    different, _ = page(other, moved / video.name, moved / directory.name, moved / ledger.name)
    assert original['review_content_sha256'] != different['review_content_sha256']

    program = tmp_path / 'relocation.cjs'
    program.write_text("""
const assert = require('node:assert/strict'), vm = require('node:vm');
const script = SCRIPT;
function open(manifest) {
  const elements = {};
  const context = vm.createContext({Option: function() {},
    document: {getElementById(id) {
      return elements[id] ??= {textContent: id === 'data' ? JSON.stringify(manifest) : '',
        value: '', checked: true, style: {}, parentElement: {style: {}},
        complete: true, naturalWidth: 100, getAttribute(k) {return this[k];},
        replaceChildren() {}, setAttribute() {}};
    }, addEventListener() {}}, window: {addEventListener() {}}});
  vm.runInContext(script, context);
  return code => vm.runInContext(code, context);
}
const old = open(ORIGINAL), moved = open(RELOCATED), changed = open(DIFFERENT);
old("el('method').value = 'synthetic'; el('air').onclick(); step(1); el('held').onclick(); el('accept').onclick()");
const saved = JSON.parse(JSON.stringify(old('receipt()')));
assert.equal(saved.accepted_additions, 1);
// Existing downloads migrate by reopening on the unchanged original report.
const legacy = {...saved}; delete legacy.review_content_sha256;
old('restore(' + JSON.stringify(legacy) + ')');
assert.equal(old('receipt().review_content_sha256'), saved.review_content_sha256);
assert.throws(() => moved('restore(' + JSON.stringify(legacy) + ')'));
moved('restore(' + JSON.stringify(saved) + ')');
moved('restore(' + JSON.stringify(saved) + ')');
assert.equal(moved('receipt().accepted_additions'), 1);
assert.equal(moved('receipt().count_after_review'), saved.count_after_review);
assert.deepEqual(JSON.parse(JSON.stringify(moved('receipt().decisions'))), saved.decisions);
const before = JSON.stringify(changed('receipt()'));
assert.throws(() => changed('restore(' + JSON.stringify(saved) + ')'));
assert.equal(JSON.stringify(changed('receipt()')), before);
for (const field of ['source_sha256', 'analysis_sha256', 'review_content_sha256']) {
  const wrong = {...saved, [field]: 'wrong'};
  assert.throws(() => moved('restore(' + JSON.stringify(wrong) + ')'));
}
""".replace('SCRIPT', json.dumps(script)).replace('ORIGINAL', json.dumps(original))
       .replace('RELOCATED', json.dumps(relocated)).replace('DIFFERENT', json.dumps(different)))
    result = subprocess.run([node, str(program)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_same_id_different_geometry_and_missing_fit_are_not_witnesses(inputs, tmp_path):
    video, times, points, directory, _ = inputs
    write_run(directory, video, times, SessionResult(arcs=[flight()]), points)
    ledger = tmp_path / 'live.json'
    live_ledger(ledger, video, times, [flight(bx=.20000000000001), None])
    report = review_fitted_receptions(video, directory, ledger)
    assert report['candidates'][0]['live_confirmations'] == []
    assert report['live_session']['omitted_confirmations'] == [
        dict(confirmation_index=1, reason='no_eligible_candidate_geometry')]
    assert report['live_session']['unbound_confirmations'] == [
        dict(confirmation_index=2, reason='missing_fit')]


def test_legacy_clock_verified_and_count_still_required(inputs, tmp_path):
    import pytest

    video, times, points, directory, _ = inputs
    write_run(directory, video, times, SessionResult(arcs=[flight()]), points)
    ledger = tmp_path / 'live.json'
    data = live_ledger(ledger, video, times, legacy=True)
    assert review_fitted_receptions(video, directory, ledger)['live_session']['matched_confirmation_indices'] == [1]
    data['catches_total'] = 2
    ledger.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='complete confirmation ledger'):
        review_fitted_receptions(video, directory, ledger)


def test_feed_ranks_first_finalize_is_not_a_live_issue(inputs, tmp_path):
    from juggletrack.eval.live_fit_witness import annotate_live_fits
    from juggletrack.pipeline.source_binding import sha256_file

    video, times, _, _, _ = inputs
    ledger = tmp_path / 'live.json'
    data = live_ledger(ledger, video, times, [flight(99), flight(100, bx=-.2)])
    final = data['catch_events']['confirmations'][1]
    final.update(frame_idx=30, state_t=3., source_session_t=3., source_pts_s=times[30], phase='finalize')
    ledger.write_text(json.dumps(data))
    candidates = [dict(arc=flight(8, bx=-.2).model_dump()), dict(arc=flight(7).model_dump())]
    receipt = annotate_live_fits(candidates, ledger, sha256_file(video), times)
    assert [c['arc']['id'] for c in candidates] == [7, 8]
    assert candidates[1]['live_confirmations'][0]['phase'] == 'finalize'
    assert receipt['matched_confirmation_indices'] == [1, 2]


@pytest.mark.parametrize('change', [
    lambda d: d['catch_events'].update(source_sha256='0' * 64),
    lambda d: d.update(catches_total=2),
    lambda d: d.update(catches_total=True),
    lambda d: d.update(t=3.1),
    lambda d: d['catch_events']['confirmations'][0].update(source_pts_s=2.01),
    lambda d: d['catch_events']['confirmations'][0].update(state_t=2.01),
    lambda d: d['catch_events']['confirmations'][0].update(source_session_t=None),
    lambda d: d['catch_events']['confirmations'][0].update(source_pts_mode='fps'),
    lambda d: d['catch_events']['confirmations'][0].update(clock_mode='wall'),
    lambda d: d['catch_events']['confirmations'][0].update(phase='finalize'),
    lambda d: d['catch_events']['confirmations'][0].update(frame_idx=True),
    lambda d: d['catch_events']['confirmations'][0]['fit'].update(ay=float('nan')),
    lambda d: d['catch_events']['confirmations'][0]['fit'].update(n_points=0),
    lambda d: d['catch_events']['confirmations'][0]['fit'].pop('bx'),
])
def test_rejects_incompatible_or_malformed_entire_live_ledger(inputs, tmp_path, change):
    video, times, points, directory, _ = inputs
    write_run(directory, video, times, SessionResult(arcs=[flight()]), points)
    ledger = tmp_path / 'live.json'
    data = live_ledger(ledger, video, times)
    change(data)
    ledger.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        review_fitted_receptions(video, directory, ledger)


def test_live_cli_and_no_option_compatibility(inputs, tmp_path):
    video, times, points, directory, _ = inputs
    write_run(directory, video, times, SessionResult(arcs=[flight()]), points)
    ledger = tmp_path / 'live.json'
    live_ledger(ledger, video, times)
    out = tmp_path / 'report.json'
    args = ['balls', 'review-fitted-receptions', str(video), '--analysis', str(directory),
            '--live-session', str(ledger), '--out', str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())['candidates'][0]['live_confirmations'][0]['confirmation_index'] == 1
    report = review_fitted_receptions(video, directory)
    assert 'live_session' not in report
    assert 'live_confirmations' not in report['candidates'][0]
    result = CliRunner().invoke(app, args[:-1] + [str(ledger)])
    assert result.exit_code != 0  # Input ledger cannot be overwritten by report output.


def test_live_reordering_preserves_exact_parent_and_rejects_forged_lineage(inputs, tmp_path):
    import hashlib
    from juggletrack.types import Detection

    video, times, points, directory, _ = inputs
    second = flight(8, 1.7)
    points += [Detection(frame_idx=i, t=t-times[0], x=second.x_at(t-times[0]),
                         y=second.y_at(t-times[0])) for i, t in enumerate(times)
               if 1.7 <= t-times[0] <= 2.7]
    write_run(directory, video, times, SessionResult(arcs=[flight(), second]), points)
    original = review_fitted_receptions(video, directory)
    assert [c['arc']['id'] for c in original['candidates']] == [4, 8]
    ledger = tmp_path / 'live.json'
    data = live_ledger(ledger, video, times, [second.model_copy(update={'id': 99})])
    data['catch_events']['confirmations'][0].update(
        frame_idx=30, state_t=3., source_session_t=3., source_pts_s=times[30])
    ledger.write_text(json.dumps(data))
    augmented = review_fitted_receptions(video, directory, ledger)
    assert [c['arc']['id'] for c in augmented['candidates']] == [8, 4]
    assert augmented['unaugmented_report']['sha256'] == hashlib.sha256(
        (json.dumps(original, indent=2) + '\n').encode()).hexdigest()
    path = tmp_path / 'augmented.json'
    path.write_text(json.dumps(augmented))
    manifest = export_catch_review(video, path, directory / 'analysis.json', tmp_path / 'valid')
    assert manifest['unaugmented_report'] == augmented['unaugmented_report']
    for index, change in enumerate([
        lambda p: p.update(sha256='0'*64),
        lambda p: p['candidates'].append(p['candidates'][0]),
        lambda p: p['candidates'].pop(),
        lambda p: p['candidates'][0].update(arc_id=999),
    ]):
        bad = json.loads(json.dumps(augmented))
        change(bad['unaugmented_report'])
        path.write_text(json.dumps(bad))
        out = tmp_path / f'invalid-{index}'
        with pytest.raises(ValueError):
            export_catch_review(video, path, directory / 'analysis.json', out)
        assert not out.exists()
