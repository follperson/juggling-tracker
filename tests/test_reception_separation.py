import copy
import json

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.eval.reception_separation import separation_trace


def coordinates(ball_y, palm_y, error=1):
    def point(y):
        return dict(x_px=100, y_px=y, error_px=error) if y is not None else None
    return dict(schema_version=1, source_sha256='a'*64, width=1000, height=1000,
                clock='session_seconds_zero_at_first_source_pts', source_pts_offset_s=3,
                frames=[dict(frame_idx=i, t=i*.04, source_pts_s=3+i*.04,
                             ball=point(b), palm=point(p))
                        for i, (b, p) in enumerate(zip(ball_y, palm_y))])


def test_carry_rejects_downward_baseline_and_release_is_nondirectional():
    data = coordinates([80, 120, 160, 200, 80], [100, 140, 180, 220, 240])
    rows = separation_trace(data)['frames']
    assert rows[3]['baseline_ball_down']
    assert not rows[3]['downward_separating']
    assert rows[3]['compatible_motion']
    assert rows[4]['separating']
    assert not rows[4]['downward_separating']


def test_slip_and_floor_bounce_cannot_be_retention_claims():
    rows = separation_trace(coordinates([80, 120, 200, 300, 250], [100]*5))['frames']
    assert rows[3]['downward_separating']
    # A bounce's upward segment is not converted to support or retention.
    assert all('held' not in row and 'retained' not in row for row in rows)


def test_uncertainty_and_missing_palm_are_preserved_and_break_history():
    data = coordinates([80, 100, 140, 200, 250], [100, 100, None, 100, 100], error=40)
    rows = separation_trace(data)['frames']
    assert not rows[1]['separating']
    assert rows[2]['status'] == 'missing_palm'
    assert rows[3]['status'] == 'insufficient_history'
    data['frames'][4]['ball']['error_px'] = None
    assert separation_trace(data)['frames'][4]['status'] == 'missing_uncertainty'


def test_future_changes_do_not_change_previous_measurements():
    data = coordinates([80, 100, 140, 200, 250], [100]*5)
    prefix = separation_trace({**data, 'frames': data['frames'][:3]})['frames']
    assert separation_trace(data)['frames'][:3] == prefix
    changed = copy.deepcopy(data)
    changed['frames'][4]['ball']['y_px'] = -1000
    assert separation_trace(changed)['frames'][:3] == prefix


def test_clock_bounds_and_review_fields_rejected():
    data = coordinates([80, 100], [100, 100])
    data['frames'][1]['source_pts_s'] += .01
    with pytest.raises(ValueError, match='PTS'):
        separation_trace(data)
    data = coordinates([80, 100], [100, 100])
    data['frames'][1]['state'] = 'held'
    with pytest.raises(ValueError, match='coordinates'):
        separation_trace(data)
    data = coordinates([80, 100], [100, 100], error=-1)
    with pytest.raises(ValueError, match='nonnegative'):
        separation_trace(data)


def test_cli_exports_input_hash_and_protects_input(tmp_path):
    path = tmp_path/'coordinates.json'
    path.write_text(json.dumps(coordinates([80, 140], [100, 100])))
    out = tmp_path/'trace.json'
    result = CliRunner().invoke(app, ['reception-separation', str(path), '--out', str(out)])
    assert result.exit_code == 0, result.output
    assert len(json.loads(out.read_text())['coordinates_sha256']) == 64
    result = CliRunner().invoke(app, ['reception-separation', str(path), '--out', str(path)])
    assert result.exit_code != 0


def test_skipped_native_frame_breaks_history():
    data = coordinates([80, 140], [100, 100])
    data['frames'][1]['frame_idx'] += 1
    assert separation_trace(data)['frames'][1]['status'] == 'insufficient_history'


def test_closest_approach_uses_earliest_eligible_minimum_and_only_past_frames():
    data = coordinates([110, 100, 100, 150, 170], [100] * 5)
    alternate = separation_trace(data, from_closest_approach=True)
    rows = alternate['frames']
    assert rows[-1]['anchor_frame'] == data['frames'][1]['frame_idx']
    assert rows[-1]['downward_separating']
    assert rows[:-1] == separation_trace({**data, 'frames': data['frames'][:-1]},
                                        from_closest_approach=True)['frames']
    assert alternate['rule']['lookback_s'] == .25


def test_paired_review_scores_placed_uncertain_centers_and_keeps_missing_bounds(tmp_path):
    from tests.test_reception_intervals import paired

    manifest, labels = paired(tmp_path, ['held'] * 6)
    original = json.loads(labels.read_text())
    original['frames'][2]['state'] = 'uncertain'
    labels.write_text(json.dumps(original))
    out = tmp_path/'measured.json'
    args = ['reception-separation', str(labels), '--manifest', str(manifest), '--out', str(out)]
    runner = CliRunner()
    assert runner.invoke(app, args).exit_code == 0
    assert json.loads(out.read_text())['frames'][2]['status'] == 'missing_uncertainty'
    measured = runner.invoke(app, args + ['--ball-error-px', '2', '--palm-error-px', '3'])
    assert measured.exit_code == 0, measured.output
    report = json.loads(out.read_text())
    assert report['frames'][2]['status'] == 'measured'
    assert report['review_method'] == original['review_method']
    assert report['palm_error_px'] == 3
    assert runner.invoke(app, args[:-1] + [str(manifest)]).exit_code != 0
