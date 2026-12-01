import json

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.eval.benchmark import _sha256
from juggletrack.eval.focal_track import compare_focal_proposals, score_focal_proposals
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.types import Detection
from tests.helpers import write_test_video
from tests.test_focal_track_eval import files


def inputs(tmp_path, paired=False):
    manifest, review, _ = files(tmp_path)
    video = tmp_path / 'phone.mp4'
    write_test_video(video, n_frames=20, fps=20., size=(200, 100))
    for path in (manifest, review):
        data = json.loads(path.read_text())
        data['source_sha256'] = _sha256(video)
        for frame in data['frames']:
            for field in ('t', 'source_pts_s', 'offset_s'):
                frame[field] += .5
        if paired and path == review:
            data.update(schema_version=2, receiving_hand='screen_right')
            for frame in data['frames']:
                frame['palm'] = dict(state='visible', center=dict(x=.3, y=.4))
        path.write_text(json.dumps(data))
    detections = tmp_path / 'detections.jsonl'
    rows = [Detection(frame_idx=11, t=.55, x=.52, y=.53, confidence=.8),
            Detection(frame_idx=11, t=.55, x=.9, y=.9),
            Detection(frame_idx=12, t=.6, x=.5, y=.5, confidence=.2),
            Detection(frame_idx=14, t=.7, x=.6, y=.5)]
    save_detections_jsonl(rows, detections)
    return video, manifest, review, detections


@pytest.mark.parametrize('paired', [False, True])
def test_raw_coverage_pixel_offsets_no_identity_or_false_positives(tmp_path, paired):
    paths = inputs(tmp_path, paired)
    out = tmp_path / 'coverage.json'
    result = CliRunner().invoke(app, ['focal-proposal-eval', *map(str, paths),
                                      '--radius-px', '5.01', '--conf', '.5', '--out', str(out)])
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    assert report['counts'] == dict(reviewed=6, scored=4, matched=1, unmatched=3, unscored=2)
    assert report['coverage'] == .25
    assert [(v['matched'], v['first_frame'], v['last_frame'], v['frames'])
            for v in report['coverage_intervals']] == [
        (True, 11, 11, 1), (False, 12, 12, 1), (False, 14, 15, 2)]
    assert report['coverage_intervals'][-1]['first_t'] == pytest.approx(.70)
    assert report['coverage_intervals'][-1]['last_t'] == pytest.approx(.75)
    assert report['by_state']['airborne']['coverage'] == .5
    assert report['unmatched_frames'] == [12, 14, 15]
    assert report['unscored_frames'] == [10, 13]
    first = report['frames'][1]['nearest_proposals']
    assert len(first) == 2
    assert first[0]['offset_px'] == pytest.approx(dict(x=4., y=3.))
    assert first[0]['distance_px'] == pytest.approx(5.)
    assert [r['status'] for r in report['frames']] == [
        'unscored', 'matched', 'below_confidence', 'unscored', 'outside_radius', 'no_saved_proposals']
    assert report['detector_source_binding'] == 'unbound'
    assert 'fp' not in report
    assert 'track_id' not in json.dumps(report)


@pytest.mark.parametrize('change', ['clock', 'unreviewed_clock', 'source', 'bounds'])
def test_rejects_mismatch_before_output(tmp_path, change):
    paths = inputs(tmp_path)
    video, manifest, review, detections = paths
    if change in ('clock', 'unreviewed_clock', 'bounds'):
        rows = [json.loads(line) for line in detections.read_text().splitlines()]
        if change == 'clock':
            rows[0]['t'] += .01
        elif change == 'bounds':
            rows[0]['x'] = 2
        else:
            rows.append(dict(frame_idx=1, t=.3, x=.5, y=.5))
        detections.write_text('\n'.join(map(json.dumps, rows)))
    else:
        for path in (manifest, review):
            data = json.loads(path.read_text())
            data['source_sha256'] = 'f' * 64
            path.write_text(json.dumps(data))
    out = tmp_path / 'out.json'
    result = CliRunner().invoke(app, ['focal-proposal-eval', *map(str, paths),
                                      '--radius-px', '5', '--out', str(out)])
    assert result.exit_code == 2, result.output
    assert not out.exists()


def test_bound_detector_wrong_source_refused_and_no_scored_frames(tmp_path):
    paths = inputs(tmp_path)
    video, manifest, review, detections = paths
    analysis = detections.with_name('analysis.json')
    meta = dict(detector_binding_version=1, detector_detections_filename=detections.name,
                detector_detections_sha256=_sha256(detections),
                detector_source_sha256='f' * 64)
    analysis.write_text(json.dumps(dict(meta=meta)))
    with pytest.raises(ValueError, match='source SHA-256 disagrees'):
        score_focal_proposals(*paths, radius_px=5)
    meta['detector_source_sha256'] = _sha256(video)
    analysis.write_text(json.dumps(dict(meta=meta)))
    data = json.loads(review.read_text())
    for frame in data['frames']:
        frame['state'] = 'uncertain'
    review.write_text(json.dumps(data))
    report = score_focal_proposals(*paths, radius_px=5)
    assert report['coverage'] is None
    assert report['counts']['unscored'] == 6
    assert report['coverage_intervals'] == []
    assert report['detector_source_binding'] == 'verified_detector_source'


def test_stale_report_remains_legacy_unbound_and_nearest_is_limited(tmp_path):
    paths = inputs(tmp_path)
    video, _, _, detections = paths
    detections.with_name('analysis.json').write_text(json.dumps(dict(meta=dict(
        detector_binding_version=1, detector_detections_filename=detections.name,
        detector_detections_sha256='a' * 64, detector_source_sha256='f' * 64))))
    report = score_focal_proposals(*paths, radius_px=5.01, nearest=1)
    assert report['detector_source_binding'] == 'unbound'
    assert report['frames'][1]['eligible_proposals'] == 2
    assert len(report['frames'][1]['nearest_proposals']) == 1
    assert report['counts']['matched'] == 2
    assert report['by_state']['airborne']['coverage'] == 1.


def test_compare_reports_framewise_union_without_scoring_uncertain_marks(tmp_path):
    paths = inputs(tmp_path)
    video, manifest, review, primary = paths
    alternate = tmp_path / 'alternate.jsonl'
    save_detections_jsonl([
        Detection(frame_idx=11, t=.55, x=.5, y=.5, confidence=.8),  # both
        Detection(frame_idx=12, t=.6, x=.5, y=.5, confidence=.8),   # alternate only
        Detection(frame_idx=14, t=.7, x=.5, y=.5, confidence=.8),   # alternate only
        Detection(frame_idx=15, t=.75, x=.5, y=.5, confidence=.8),  # alternate only
    ], alternate)
    out = tmp_path / 'compared.json'
    result = CliRunner().invoke(app, ['focal-proposal-eval', str(video), str(manifest),
        str(review), str(primary), '--radius-px', '5.01', '--conf', '.5',
        '--compare', str(alternate), '--out', str(out)])
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    comparison = report['comparison']
    assert comparison['frames'] == {
        'both': [11], 'primary_only': [], 'alternate_only': [12, 14, 15],
        'neither': [], 'unscored': [10, 13],
    }
    assert comparison['either_matched'] == 4
    assert comparison['scored'] == 4
    assert comparison['alternate_counts']['matched'] == 4
    assert comparison['alternate_detections_sha256'] == _sha256(alternate)
    assert 'Either stream covered 4/4' in result.output


def test_comparator_rejects_different_settings_or_frames(tmp_path):
    paths = inputs(tmp_path)
    primary = score_focal_proposals(*paths, radius_px=5)
    alternate = score_focal_proposals(*paths, radius_px=6)
    with pytest.raises(ValueError, match='same source, review and scoring settings'):
        compare_focal_proposals(primary, alternate)
    alternate = score_focal_proposals(*paths, radius_px=5)
    alternate['frames'][0]['frame_idx'] += 1
    with pytest.raises(ValueError, match='frame identity or eligibility differs'):
        compare_focal_proposals(primary, alternate)


@pytest.mark.parametrize('alias', ['direct', 'hardlink', 'symlink'])
def test_cli_protects_existing_detector_provenance_sidecar(tmp_path, alias):
    import os

    paths = inputs(tmp_path)
    sidecar = paths[-1].with_name('analysis.json')
    original = json.dumps(dict(meta=dict(detector_binding_version=1,
                                        detector_detections_filename=paths[-1].name,
                                        detector_detections_sha256=_sha256(paths[-1]),
                                        detector_source_sha256=_sha256(paths[0]))))
    sidecar.write_text(original)
    out = sidecar
    if alias != 'direct':
        out = tmp_path / 'alias.json'
        if alias == 'hardlink':
            os.link(sidecar, out)
        else:
            out.symlink_to(sidecar)
    result = CliRunner().invoke(app, ['focal-proposal-eval', *map(str, paths),
                                      '--radius-px', '5', '--out', str(out)])
    assert result.exit_code == 2
    assert 'must not overwrite an input' in result.output
    assert sidecar.read_text() == original
    assert out.read_text() == original


def test_cli_can_write_report_at_absent_legacy_sidecar_path(tmp_path):
    paths = inputs(tmp_path)
    out = paths[-1].with_name('analysis.json')
    result = CliRunner().invoke(app, ['focal-proposal-eval', *map(str, paths),
                                      '--radius-px', '5', '--out', str(out)])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())['detector_source_binding'] == 'unbound'


def test_tracks_cli_preserves_existing_detector_sidecar_and_alias(tmp_path):
    import os

    paths = inputs(tmp_path)
    sidecar = paths[-1].with_name('analysis.json')
    sidecar.write_text('{"meta": {}}')
    out = tmp_path / 'alias.json'
    os.link(sidecar, out)
    for target in (sidecar, out):
        result = CliRunner().invoke(app, ['tracks', str(paths[-1]), '--video', str(paths[0]),
                                          '--out', str(target)])
        assert result.exit_code == 2
        assert 'output must be a new file' in result.output
        assert sidecar.read_text() == '{"meta": {}}'
        assert out.read_text() == '{"meta": {}}'
