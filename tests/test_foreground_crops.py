"""Reviewed crop exports retain native pixels and reject incomplete source bindings."""
import hashlib
import json
import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data import foreground_crops as crops
from juggletrack.data.review import _source_frame_pts
from juggletrack.video.reader import VideoReader
from tests.helpers import write_test_video


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True)+'\n')
    return path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture()
def panel(tmp_path):
    video = tmp_path/'original.mp4'
    write_test_video(video, n_frames=4, fps=10, size=(80, 60))
    pts = _source_frame_pts(video)
    with VideoReader(video) as reader:
        pixels = {idx: image for idx, _, image in reader.frames()}
    proposals = [dict(box_px=[12, 13, 32, 33], center_px=[22, 23], area_px=110,
                      prediction_distance_px=3.5, segmentation='fixed_seed_foreground_annulus'),
                 dict(box_px=[40, 20, 55, 35], center_px=[46, 26], area_px=100,
                      prediction_distance_px=22, segmentation='fixed_seed_foreground_annulus')]
    report = dict(schema_version=1, purpose='experimental_pixel_track_not_catch_events',
                  method='fixture_foreground_preview', source_sha256=sha(video), width=80, height=60,
                  clock='session_seconds_zero_at_first_source_pts', timestamp_mode='ffprobe_frame_pts_no_fallback',
                  source_pts_offset_s=pts[0], seed_origin='source_region', seed_box_px=[10, 10, 30, 30],
                  seed=dict(frame_idx=0, t=0, x=.25, y=1/3, w=.25, h=1/3), frames=[])
    for idx in range(3):
        row = dict(frame_idx=idx, t=pts[idx]-pts[0], status='seed' if idx == 0 else 'observed',
                   center_px=[20, 20], frame_rgb_sha256=hashlib.sha256(pixels[idx][:, :, ::-1].tobytes()).hexdigest())
        report['frames'].append(row)
    report['frames'][-1].pop('center_px')
    report['frames'][-1].update(status='abstained_no_pixel_component',
                               foreground_preview=dict(status='proposals', total=2, proposals=proposals))
    report_path = tmp_path/'inspection.json'
    manifest = tmp_path/'cohort.json'

    def save(verdicts=('ball_isolated', 'uncertain'), *, method='synthetic', conflicting=False, duplicate=False):
        write(report_path, report)
        reviews = []
        for index, verdict in enumerate(verdicts):
            if verdict is None:
                continue
            review = dict(schema_version=1, kind='foreground_proposal_review', tracker_report_sha256=sha(report_path),
                          source_sha256=report['source_sha256'], width=report['width'], height=report['height'],
                          clock=report['clock'], timestamp_mode=report['timestamp_mode'],
                          source_pts_offset_s=report['source_pts_offset_s'], source_pts_s=report['frames'][-1]['t']+pts[0],
                          frame_idx=2, proposal_index=index, proposal=proposals[index],
                          review_method=method, verdict=verdict)
            name = f'review-{index}.json'
            write(tmp_path/name, review)
            reviews.append(name)
            if conflicting and index == 0:
                other = dict(review, verdict='different_object_or_no_target')
                write(tmp_path/'conflict.json', other)
                reviews.append('conflict.json')
        entry = dict(report=report_path.name, reviews=reviews)
        write(manifest, dict(schema_version=1, inspections=[entry, entry] if duplicate else [entry]))
        return manifest

    save()
    return dict(video=video, manifest=manifest, report=report, save=save, pixels=pixels, pts=pts)


def test_native_roundtrip_one_decode_and_repeat_video_dedup(panel, tmp_path, monkeypatch):
    panel['save'](duplicate=True)
    calls = []
    original = VideoReader.frames

    def counted(reader):
        calls.append([])
        for row in original(reader):
            calls[-1].append(row[0])
            yield row

    monkeypatch.setattr(VideoReader, 'frames', counted)
    out = tmp_path/'export'
    result = crops.export_foreground_crops(panel['manifest'], [panel['video'], panel['video']],
                                           review_method='synthetic', out=out)
    assert result['exported_regions'] == 2 and result['source_count'] == 1
    assert calls == [[0, 1, 2]]
    assert {r['verdict'] for r in result['regions']} == {'ball_isolated', 'uncertain'}
    assert len(list((out/'images').glob('*.png'))) == 4
    for row in result['regions']:
        assert row['review_method'] == 'synthetic'
        assert row['chosen_reference'] in row['references']
        for key in ('seed', 'judged_region'):
            region = row[key]
            left, top, right, bottom = region['box_px']
            expected = panel['pixels'][region['frame_idx']][top:bottom, left:right]
            image = cv2.imread(str(out/region['image']))
            assert np.array_equal(image, expected)
            assert region['crop_rgb_sha256'] == hashlib.sha256(image[:, :, ::-1].tobytes()).hexdigest()
            assert region['png_sha256'] == sha(out/region['image'])
    text = (out/'manifest.json').read_text()
    assert str(tmp_path) not in text and 'original.mp4' not in text and 'inspection.json' not in text


def test_conflicting_and_unreviewed_are_counted_but_never_exported(panel, tmp_path):
    panel['save'](verdicts=('ball_isolated', None), conflicting=True)
    result = crops.export_foreground_crops(panel['manifest'], [], review_method='synthetic', out=tmp_path/'none')
    assert result['exported_regions'] == 0
    assert result['skipped_conflicting'] == 1 and result['skipped_unreviewed'] == 1
    assert result['regions'] == []
    assert not list((tmp_path/'none'/'images').glob('*.png'))


def test_methods_are_separate_and_cli_accepts_repeat_videos(panel, tmp_path):
    panel['save'](method='model_assisted')
    out = tmp_path/'cli'
    args = ['export-foreground-crops', str(panel['manifest']), '--video', str(panel['video']),
            '--video', str(panel['video']), '--review-method', 'model_assisted', '--out', str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert '2 reviewed regions' in result.output
    saved = (out/'manifest.json').read_bytes()
    assert CliRunner().invoke(app, args).exit_code != 0
    assert (out/'manifest.json').read_bytes() == saved
    none = crops.export_foreground_crops(panel['manifest'], [], review_method='synthetic', out=tmp_path/'other-method')
    assert none['exported_regions'] == 0 and none['skipped_unreviewed'] == 2


@pytest.mark.parametrize('issue', ['missing_video', 'rgb', 'pts', 'seed', 'dimensions'])
def test_bound_native_evidence_failure_leaves_no_partial_dataset(panel, tmp_path, issue):
    report = panel['report']
    if issue == 'rgb':
        report['frames'][1]['frame_rgb_sha256'] = '0'*64
    elif issue == 'pts':
        report['frames'][1]['t'] += .0001
    elif issue == 'seed':
        report.pop('seed_box_px')
    elif issue == 'dimensions':
        report['width'] = 81
        report['seed'].update(x=20/81, w=20/81)
    panel['save']()
    out = tmp_path/'bad'
    with pytest.raises(ValueError):
        crops.export_foreground_crops(panel['manifest'], [] if issue == 'missing_video' else [panel['video']],
                                      review_method='synthetic', out=out)
    assert not out.exists() and not list(tmp_path.glob('.bad-*'))


def test_existing_empty_directory_and_symlink_are_never_overwritten(panel, tmp_path):
    existing = tmp_path/'existing'
    existing.mkdir()
    linked = tmp_path/'linked'
    linked.symlink_to(existing, target_is_directory=True)
    for out in (existing, linked):
        with pytest.raises(FileExistsError):
            crops.export_foreground_crops(panel['manifest'], [panel['video']], review_method='synthetic', out=out)
    assert existing.is_dir() and linked.is_symlink()


def test_changed_feedback_during_export_is_rejected(panel, tmp_path, monkeypatch):
    original = crops._write_crop

    def change_feedback(*args):
        original(*args)
        path = tmp_path/'review-0.json'
        path.write_text(path.read_text()+' ')

    monkeypatch.setattr(crops, '_write_crop', change_feedback)
    out = tmp_path/'changed'
    with pytest.raises(ValueError, match='inputs changed'):
        crops.export_foreground_crops(panel['manifest'], [panel['video']], review_method='synthetic', out=out)
    assert not out.exists() and not list(tmp_path.glob('.changed-*'))


def test_png_write_failure_cleans_reservation_and_partial_assets(panel, tmp_path, monkeypatch):
    monkeypatch.setattr(cv2, 'imwrite', lambda *a, **kw: False)
    out = tmp_path/'failed'
    with pytest.raises(OSError, match='write native'):
        crops.export_foreground_crops(panel['manifest'], [panel['video']], review_method='synthetic', out=out)
    assert not out.exists() and not list(tmp_path.glob('.failed-*'))


def test_same_seed_proposal_across_different_seed_origins_keeps_exact_chosen_reference(panel, tmp_path):
    alternate = json.loads(json.dumps(panel['report']))
    alternate.pop('seed_origin')
    alternate.pop('seed_box_px')
    alternate.update(seed_row=3, detections_sha256='b'*64)
    alternate_path = write(tmp_path/'detector-inspection.json', alternate)
    review = json.loads((tmp_path/'review-0.json').read_text())
    review['tracker_report_sha256'] = sha(alternate_path)
    write(tmp_path/'detector-review.json', review)
    config = json.loads(panel['manifest'].read_text())
    config['inspections'].append(dict(report=alternate_path.name, reviews=['detector-review.json']))
    write(panel['manifest'], config)
    result = crops.export_foreground_crops(panel['manifest'], [panel['video']], review_method='synthetic', out=tmp_path/'origins')
    assert result['exported_regions'] == 2
    row = next(r for r in result['regions'] if r['verdict'] == 'ball_isolated')
    assert len(row['references']) == 2
    assert {r['seed_origin'] for r in row['references']} == {'source_region', 'detector_box_enclosing_clipped'}
    assert row['seed']['box_px'] == row['chosen_reference']['seed_box_px']
    assert row['seed']['origin'] == row['chosen_reference']['seed_origin']


def test_two_originals_decode_once_each_and_missing_eligible_original_refused(panel, tmp_path, monkeypatch):
    other = tmp_path/'second.mp4'
    write_test_video(other, n_frames=5, fps=10, size=(80, 60))
    second = json.loads(json.dumps(panel['report']))
    second['source_sha256'] = sha(other)
    pts = _source_frame_pts(other)
    with VideoReader(other) as reader:
        pixels = {idx: image for idx, _, image in reader.frames()}
    second['source_pts_offset_s'] = pts[0]
    for row in second['frames']:
        row['t'] = pts[row['frame_idx']]-pts[0]
        row['frame_rgb_sha256'] = hashlib.sha256(pixels[row['frame_idx']][:, :, ::-1].tobytes()).hexdigest()
    second_path = write(tmp_path/'second-report.json', second)
    review = json.loads((tmp_path/'review-0.json').read_text())
    review.update(source_sha256=second['source_sha256'], tracker_report_sha256=sha(second_path),
                  source_pts_s=pts[2], source_pts_offset_s=pts[0])
    write(tmp_path/'second-review.json', review)
    config = json.loads(panel['manifest'].read_text())
    config['inspections'].append(dict(report=second_path.name, reviews=['second-review.json']))
    write(panel['manifest'], config)
    with pytest.raises(ValueError, match='original video required'):
        crops.export_foreground_crops(panel['manifest'], [panel['video']], review_method='synthetic', out=tmp_path/'missing-second')
    calls = []
    original = VideoReader.frames

    def counted(reader):
        calls.append([])
        for row in original(reader):
            calls[-1].append(row[0])
            yield row

    monkeypatch.setattr(VideoReader, 'frames', counted)
    result = crops.export_foreground_crops(panel['manifest'], [panel['video'], other, other],
                                           review_method='synthetic', out=tmp_path/'two')
    assert result['source_count'] == 2 and result['exported_regions'] == 3
    assert calls == [[0, 1, 2], [0, 1, 2]]


def test_unvalidated_proposal_extras_never_enter_dataset_or_region_identity(panel, tmp_path):
    baseline = crops.export_foreground_crops(panel['manifest'], [panel['video']],
                                             review_method='synthetic', out=tmp_path/'clean')
    for item in panel['report']['frames'][-1]['foreground_preview']['proposals']:
        item.update(local_metadata='/private/do-not-publish', another_field=dict(secret='not geometry'))
    panel['save']()
    enriched = crops.export_foreground_crops(panel['manifest'], [panel['video']],
                                             review_method='synthetic', out=tmp_path/'enriched')
    assert [r['region_id'] for r in baseline['regions']] == [r['region_id'] for r in enriched['regions']]
    assert 'local_metadata' not in json.dumps(enriched) and 'do-not-publish' not in json.dumps(enriched)
    assert 'no component mask' in enriched['crop_content']


def test_same_bound_inputs_reproduce_manifest_and_png_hashes(panel, tmp_path):
    first = crops.export_foreground_crops(panel['manifest'], [panel['video']], review_method='synthetic', out=tmp_path/'a')
    second = crops.export_foreground_crops(panel['manifest'], [panel['video'], panel['video']],
                                          review_method='synthetic', out=tmp_path/'b')
    assert first == second
    assert (tmp_path/'a/manifest.json').read_bytes() == (tmp_path/'b/manifest.json').read_bytes()


def test_previously_unselected_method_feedback_change_cannot_publish_stale_agreement(panel, tmp_path, monkeypatch):
    panel['save'](method='model_assisted')
    other = json.loads((tmp_path/'review-0.json').read_text())
    other.update(review_method='synthetic', verdict='different_object_or_no_target')
    other_path = write(tmp_path/'other-method.json', other)
    config = json.loads(panel['manifest'].read_text())
    config['inspections'][0]['reviews'].append(other_path.name)
    write(panel['manifest'], config)
    original = crops._write_crop

    def change_other_method(*args):
        original(*args)
        changed = dict(other, review_method='model_assisted')
        write(other_path, changed)

    monkeypatch.setattr(crops, '_write_crop', change_other_method)
    out = tmp_path/'stale-agreement'
    with pytest.raises(ValueError, match='inputs changed'):
        crops.export_foreground_crops(panel['manifest'], [panel['video']], review_method='model_assisted', out=out)
    assert not out.exists() and not list(tmp_path.glob('.stale-agreement-*'))


def test_all_declared_inputs_parse_once_even_with_duplicate_reports(panel, tmp_path, monkeypatch):
    panel['save'](duplicate=True)
    calls = []
    original = crops._read

    def counted(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(crops, '_read', counted)
    crops.export_foreground_crops(panel['manifest'], [panel['video']], review_method='synthetic', out=tmp_path/'once')
    assert len(calls) == len(set(calls)) == 4  # manifest, report and both feedback files
