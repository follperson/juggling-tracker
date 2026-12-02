"""Source-bound individual proposal feedback and provenance-separated denominators."""
import copy
import hashlib
import json

import pytest

from juggletrack.eval.foreground_reviews import summarize_foreground_reviews


@pytest.fixture
def feedback(tmp_path):
    proposal = dict(box_px=[10, 20, 30, 40], area_px=250,
                    center_px=[19.5, 28.5], prediction_distance_px=3.25,
                    segmentation='fixed_seed_foreground_annulus')
    report = dict(schema_version=1, purpose='experimental_pixel_track_not_catch_events',
                  source_sha256='a'*64, width=200, height=100,
                  clock='session_seconds_zero_at_first_source_pts',
                  timestamp_mode='ffprobe_frame_pts_no_fallback', source_pts_offset_s=12.0,
                  frames=[dict(frame_idx=4, t=0.125, status='abstained_no_pixel_component',
                               foreground_preview=dict(status='proposals', total=2,
                                                       proposals=[proposal, proposal]))])
    path = tmp_path/'inspection.json'
    path.write_text(json.dumps(report))
    review = dict(schema_version=1, kind='foreground_proposal_review',
                  source_sha256='a'*64, width=200, height=100, frame_idx=4,
                  source_pts_s=12.125, source_pts_offset_s=12.0,
                  clock=report['clock'], timestamp_mode=report['timestamp_mode'],
                  tracker_report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  proposal_index=0, proposal=copy.deepcopy(proposal),
                  verdict='ball_isolated', review_method='model_assisted')
    def write(value=None, name='review.json'):
        output = tmp_path/name
        output.write_text(json.dumps(review if value is None else value))
        return output
    return path, report, review, write


def test_repeated_reviews_deduplicate_and_methods_remain_separate(feedback):
    path, _, review, write = feedback
    first = write()
    second = write(name='duplicate.json')
    synthetic = copy.deepcopy(review)
    synthetic.update(review_method='synthetic', verdict='uncertain')
    result = summarize_foreground_reviews(path, [first, second, write(synthetic, 'synthetic.json')])
    assert result['total_proposals_in_report'] == 2
    assert result['total_viable_proposals'] == 2
    assert result['review_file_count'] == 3
    assisted = result['methods']['model_assisted']
    assert assisted == dict(unique_reviewed=1, unreviewed=1, conflicts=0,
                            eligible_single_verdict=1, duplicate_files=1,
                            verdict_counts=dict(ball_isolated=1, ball_mixed_with_background=0,
                                                different_object_or_no_target=0, uncertain=0))
    assert result['methods']['synthetic']['verdict_counts']['uncertain'] == 1
    assert len(result['reviews']) == 2


def test_conflict_excluded_from_single_verdict_counts(feedback):
    path, _, review, write = feedback
    other = copy.deepcopy(review)
    other['verdict'] = 'different_object_or_no_target'
    result = summarize_foreground_reviews(path, [write(), write(other, 'other.json'), write()])
    method = result['methods']['model_assisted']
    assert method['unique_reviewed'] == method['conflicts'] == 1
    assert method['eligible_single_verdict'] == 0
    assert method['duplicate_files'] == 1
    assert sum(method['verdict_counts'].values()) == 0
    assert result['reviews'][0]['verdicts'] == ['ball_isolated', 'different_object_or_no_target']
    assert result['reviews'][0]['conflict'] is True


def test_empty_review_denominators_and_capped_viable_total(feedback):
    path, report, _, _ = feedback
    preview = report['frames'][0]['foreground_preview']
    preview['proposals'].append(copy.deepcopy(preview['proposals'][0]))
    preview['total'] = 8
    path.write_text(json.dumps(report))
    result = summarize_foreground_reviews(path, [])
    assert result['total_viable_proposals'] == 8
    assert result['total_proposals_in_report'] == 3
    for method in result['methods'].values():
        assert method['unreviewed'] == 3
        assert method['unique_reviewed'] == method['conflicts'] == 0


@pytest.mark.parametrize(('key', 'value'), [
    ('tracker_report_sha256', 'b'*64), ('source_sha256', 'b'*64),
    ('width', 201), ('height', True), ('frame_idx', 5), ('frame_idx', 4.0),
    ('proposal_index', True), ('proposal_index', 0.0), ('proposal_index', -1),
    ('proposal_index', 2), ('source_pts_s', 0.125), ('source_pts_s', 12.126),
    ('source_pts_offset_s', 11.0), ('source_pts_offset_s', False),
    ('clock', 'frame_idx_over_fps'), ('timestamp_mode', 'fallback'),
    ('review_method', 'human'), ('verdict', 'good'), ('schema_version', True),
    ('schema_version', 1.0), ('source_pts_s', float('nan')),
    ('source_pts_s', float('inf')),
])
def test_feedback_binding_and_strict_types(feedback, key, value):
    path, _, review, write = feedback
    review[key] = value
    with pytest.raises(ValueError):
        summarize_foreground_reviews(path, [write()])


@pytest.mark.parametrize(('key', 'value'), [
    ('box_px', [11, 20, 30, 40]), ('box_px', [10.0, 20, 30, 40]),
    ('area_px', 249), ('area_px', True), ('area_px', 250.0),
    ('center_px', [19.6, 28.5]), ('center_px', [True, 28.5]),
    ('prediction_distance_px', 3.26), ('prediction_distance_px', float('inf')),
    ('prediction_distance_px', False), ('segmentation', 'other'),
])
def test_altered_geometry_is_rejected(feedback, key, value):
    path, _, review, write = feedback
    review['proposal'][key] = value
    with pytest.raises(ValueError):
        summarize_foreground_reviews(path, [write()])


def test_exact_report_bytes_are_bound(feedback):
    path, _, _, write = feedback
    review = write()
    path.write_bytes(path.read_bytes()+b'\n')
    with pytest.raises(ValueError, match='tracker_report_sha256'):
        summarize_foreground_reviews(path, [review])


@pytest.mark.parametrize('change', ['observed', 'nonfinite', 'float_index', 'duplicate', 'bad_count'])
def test_malformed_report_rejected_even_with_no_reviews(feedback, change):
    path, report, _, _ = feedback
    row = report['frames'][0]
    if change == 'observed':
        row['status'] = 'observed'
    elif change == 'nonfinite':
        row['foreground_preview']['proposals'][0]['center_px'][0] = float('nan')
    elif change == 'float_index':
        row['frame_idx'] = 4.0
    elif change == 'duplicate':
        report['frames'].append(copy.deepcopy(row))
    else:
        row['foreground_preview']['total'] = True
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        summarize_foreground_reviews(path, [])


def test_duplicate_json_keys_rejected(feedback):
    path, _, _, write = feedback
    review = write()
    review.write_text(review.read_text().replace('"proposal_index": 0',
                                               '"proposal_index": 1, "proposal_index": 0'))
    with pytest.raises(ValueError, match='duplicate JSON key'):
        summarize_foreground_reviews(path, [review])
