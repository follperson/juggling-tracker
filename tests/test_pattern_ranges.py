import json

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.practice.patterns import (_complement_gaps, recognize_pattern_range,
                                           recognize_patterns)
from juggletrack.types import Run
from tests.test_patterns import alternating


def test_selected_passage_is_not_split_by_fixed_windows_or_mixed_with_neighbors():
    session = alternating(count=40)
    for arc in session.arcs[12:24]:
        arc.bx = .02 / .9
    original = session.model_dump_json()
    start, end = session.arcs[12].t_start, session.arcs[23].t_end
    review = recognize_pattern_range(session, from_s=start, to_s=end,
                                     timeline=True, ball_count=True)
    local, = review.runs
    assert local.evidence.family == 'asynchronous fountain-like'
    assert local.evidence.usable_flights == 12
    assert local.boundary_excluded_arc_ids == [10, 11, 24, 25]
    assert local.evidence.run_arcs == 16
    assert all(start <= f.launch_t < f.landing_t <= end for f in local.evidence.flights)
    assert all(f.geometry == 'same-side' for f in local.evidence.flights)
    assert len(local.evidence.pairs) == 11
    assert local.evidence.ball_count.candidates is None
    assert session.model_dump_json() == original


def test_selected_range_distinguishes_runs_and_explicit_unknown_gaps():
    session = alternating(count=20)
    session.runs = [Run(start_t=1, end_t=4.7, catches=8, throws=8, arc_ids=list(range(8))),
                    Run(start_t=5.8, end_t=9.5, catches=8, throws=8, arc_ids=list(range(12, 20)))]
    for arc in session.arcs[12:]:
        arc.bx = .02 / .9
    review = recognize_pattern_range(session, from_s=0, to_s=10)
    assert [r.evidence.family for r in review.runs] == [
        'cascade-like', 'asynchronous fountain-like']
    assert [(g.start_t, g.end_t) for g in review.gaps] == [(0, 1), (4.7, 5.8), (9.5, 10)]
    assert [r.run_number for r in review.runs] == [1, 2]
    assert [r.evidence.run_number for r in review.runs] == [1, 2]
    empty = recognize_pattern_range(session, from_s=4.7, to_s=5.8)
    assert empty.status == 'no-runs' and empty.runs == []
    assert [(g.start_t, g.end_t) for g in empty.gaps] == [(4.7, 5.8)]


def test_flight_coverage_complement_merges_nested_overlapping_and_touching_intervals():
    gaps = _complement_gaps(0, 10, [(2, 5), (3, 4), (5, 7), (8, 12), (-2, 0)])
    assert [(gap.start_t, gap.end_t) for gap in gaps] == [(0, 2), (7, 8)]
    assert [(gap.start_t, gap.end_t) for gap in _complement_gaps(0, 10, [])] == [(0, 10)]
    assert _complement_gaps(0, 10, [(0, 10), (2, 4)]) == []


def test_flight_gaps_are_per_run_and_exclude_clipped_boundary_flights():
    session = alternating(count=12)
    session.runs = [Run(start_t=1, end_t=5, catches=6, throws=6, arc_ids=list(range(6))),
                    Run(start_t=5.5, end_t=9, catches=6, throws=6, arc_ids=list(range(6, 12)))]
    # The selected extent cuts through the first fitted flight of run 1.
    review = recognize_pattern_range(session, from_s=1.2, to_s=8.5)
    first, second = review.runs
    assert first.boundary_excluded_arc_ids
    assert [(g.start_t, g.end_t) for g in first.flight_gaps] == [(1.2, 1.4), (3.9, 5.0)]
    assert [(g.start_t, g.end_t) for g in second.flight_gaps] == [(5.5, 8.5)]


def test_selected_range_preserves_bad_boundary_and_unlocated_coverage():
    session = alternating()
    session.arcs[3].ay = -1
    session.runs[0].arc_ids += [0, 99, 99]
    review = recognize_pattern_range(session, from_s=1.2, to_s=session.arcs[8].t_end,
                                     timeline=True, ball_count=True)
    local, = review.runs
    assert local.boundary_excluded_arc_ids == [0, 9]
    assert local.unusable_arc_ids == [3]
    assert local.unlocated_arc_ids == [99]
    assert local.evidence.run_arcs == 11
    assert local.evidence.usable_flights == 7
    assert local.evidence.family == 'undetermined'
    assert local.evidence.excluded_arc_ids == [0, 3, 9, 99]
    assert local.evidence.ball_count.candidates is None


def test_full_run_selection_matches_existing_abstention_and_missing_id_denominator():
    session = alternating()
    session.runs[0].arc_ids += list(range(90, 100))
    full, = recognize_patterns(session, timeline=True, ball_count=True)
    local, = recognize_pattern_range(session, from_s=1, to_s=session.runs[0].end_t,
                                     timeline=True, ball_count=True).runs
    fields = {'ball_count': {'reason'}}
    assert local.evidence.model_dump(exclude=fields) == full.model_dump(exclude=fields)
    assert local.evidence.ball_count.reason == 'No positive selected-range beat is available.'
    assert full.ball_count.reason == 'No positive whole-run beat is available.'
    assert local.evidence.family == 'undetermined'


def test_shared_endpoints_do_not_assign_neighboring_arcs_or_zero_duration_runs():
    session = alternating(count=3, period=1, duration=1)
    session.runs += [Run(start_t=2, end_t=2, catches=0, throws=0, arc_ids=[])]
    review = recognize_pattern_range(session, from_s=2, to_s=3, timeline=True)
    local, = review.runs
    assert local.assigned_arc_ids == [1]
    assert [f.arc_id for f in local.evidence.flights] == [1]
    assert local.evidence.family == 'undetermined'
    assert review.status == 'insufficient-evidence'
    assert local.evidence.pairs == []


def test_boundary_spanning_flight_and_fragment_are_retained_without_credit():
    session = alternating(count=3, duration=3)
    session.arcs[2].ay = -1
    review = recognize_pattern_range(session, from_s=2, to_s=2.1)
    local, = review.runs
    assert local.assigned_arc_ids == [0, 1, 2]
    assert local.boundary_excluded_arc_ids == [0, 1, 2]
    assert local.observed_boundary_arc_ids == [0, 1, 2]
    assert local.unusable_arc_ids == []
    assert local.evidence.usable_flights == 0 and local.evidence.run_arcs == 3


def test_contained_fitted_flight_with_recorded_support_past_selection_is_excluded(tmp_path):
    session = alternating(count=6)
    session.runs[0].end_t = 4.5
    session.arcs[0].t_end = 10
    # Whole-run mode deliberately retains its historical fitted-flight behavior.
    old, = recognize_patterns(session)
    assert old.family == 'cascade-like' and old.usable_flights == 6
    before = session.model_dump_json()
    review = recognize_pattern_range(session, from_s=1, to_s=4.5,
                                     timeline=True, ball_count=True)
    local, = review.runs
    assert local.assigned_arc_ids == list(range(6))
    assert local.boundary_excluded_arc_ids == local.observed_boundary_arc_ids == [0]
    assert local.evidence.usable_flights == 5 and local.evidence.run_arcs == 6
    assert local.evidence.family == 'undetermined'
    assert local.evidence.excluded_arc_ids == [0]
    assert local.evidence.ball_count.candidates is None
    assert local.evidence.ball_count.reason == "No positive selected-range beat is available."
    assert session.model_dump_json() == before
    source, output = tmp_path / 'analysis.json', tmp_path / 'range.json'
    source.write_text(before)
    result = CliRunner().invoke(app, ['patterns', str(source), '--from-s', '1', '--to-s', '4.5',
                                      '--out', str(output)])
    assert result.exit_code == 0, result.output
    assert 'undetermined' in result.output and '5/6 usable flights' in result.output
    detailed = CliRunner().invoke(app, ['patterns', str(source), '--from-s', '1', '--to-s', '4.5',
                                        '--details'])
    assert detailed.exit_code == 0, detailed.output
    assert 'observed spans crossing a boundary: [0]' in detailed.output
    saved = json.loads(output.read_text())
    assert 'previously fitted arcs' in saved['gap_semantics']
    assert 'does not rerun detection' in saved['gap_semantics']
    assert saved['runs'][0]['observed_boundary_arc_ids'] == [0]


def test_observed_support_before_selection_is_excluded_even_if_flight_is_inside():
    session = alternating(count=6)
    arc = session.arcs[0]
    # Translate the polynomial's origin to an earlier observation without moving its flight.
    delta = -.1
    arc.cy = arc.y_at(arc.t_start + delta)
    arc.cx = arc.x_at(arc.t_start + delta)
    arc.by += 2 * arc.ay * delta
    arc.t_start += delta
    old, = recognize_patterns(session)
    assert old.usable_flights == 6
    local, = recognize_pattern_range(session, from_s=1, to_s=session.runs[0].end_t).runs
    assert local.observed_boundary_arc_ids == [0]
    assert local.boundary_excluded_arc_ids == [0]
    assert local.evidence.usable_flights == 5


@pytest.mark.parametrize('start,end', [(0, 0), (2, 1), (-1, 2),
                                     (float('nan'), 2), (0, float('inf'))])
def test_range_requires_finite_ordered_nonnegative_extent(start, end):
    with pytest.raises(ValueError):
        recognize_pattern_range(alternating(), from_s=start, to_s=end)


def test_range_cli_details_timeline_ball_count_and_json_contract(tmp_path):
    source, output = tmp_path / 'analysis.json', tmp_path / 'range.json'
    original = alternating(count=20).model_dump_json()
    source.write_text(original)
    result = CliRunner().invoke(app, ['patterns', str(source), '--from-s', '1', '--to-s', '5.4',
                                      '--details', '--timeline', '--ball-count', '--out', str(output)])
    assert result.exit_code == 0, result.output
    assert 'Selected source time 1.00–5.40s' in result.output
    assert 'selected-run beat' in result.output
    assert 'Arc 0:' in result.output
    assert 'not verified ball counts' in result.output
    document = json.loads(output.read_text())
    assert document['start_t'] == 1 and document['end_t'] == 5.4
    local, = document['runs']
    assert local['source_end_t'] > local['end_t']
    assert local['evidence']['pairs'] and local['evidence']['ball_count']
    assert local['flight_gaps']
    assert 'does not establish idle time' in document['gap_semantics']
    assert 'without a usable fitted flight' in result.output
    assert 'Check the source video for activity' in result.output
    assert source.read_text() == original


def test_default_selected_cli_locates_interrupted_coverage_gap_without_details(tmp_path):
    session = alternating(count=12)
    source = tmp_path / 'analysis.json'

    def review():
        end = session.runs[0].end_t
        source.write_text(session.model_dump_json())
        result = CliRunner().invoke(app, ['patterns', str(source), '--from-s', '1', '--to-s', str(end)])
        assert result.exit_code == 0
        assert 'cascade-like  |  12/12 usable flights' in result.output
        return result.output

    assert 'without a usable fitted flight' not in review()
    for arc in session.arcs[6:]:
        arc.t_start += 10
        arc.t_end += 10
    session.runs[0].end_t = session.arcs[-1].t_end
    interrupted = review()
    assert '1 interval without a usable fitted flight. Longest 3.90–13.40s.' in interrupted
    assert 'Check the source video for activity' in interrupted


def test_selected_cli_displays_sub_hundredth_flight_gaps_with_precision(tmp_path):
    source = tmp_path / 'analysis.json'
    session = alternating(count=12, period=.145, duration=.9)
    session.runs[0].end_t = 13.4
    source.write_text(session.model_dump_json())
    result = CliRunner().invoke(app, ['patterns', str(source), '--from-s', '1', '--to-s', '1.001'])
    assert result.exit_code == 0
    assert '1.000–1.001s (<0.01s)' in result.output


@pytest.mark.parametrize('options', [['--from-s', '1'], ['--to-s', '2'],
    ['--from-s', '1', '--to-s', '2', '--window-seconds', '8'],
    ['--from-s', '-1', '--to-s', '2'], ['--from-s', 'nan', '--to-s', '2']])
def test_range_cli_rejects_bad_options_before_writing(tmp_path, options):
    source, output = tmp_path / 'analysis.json', tmp_path / 'absent.json'
    source.write_text(alternating().model_dump_json())
    result = CliRunner().invoke(app, ['patterns', str(source), *options, '--out', str(output)])
    assert result.exit_code != 0
    assert not output.exists()


@pytest.mark.parametrize('alias', ['source', 'symlink', 'hardlink'])
def test_range_cli_cannot_clobber_analysis(tmp_path, alias):
    source = tmp_path / 'analysis.json'
    original = alternating().model_dump_json()
    source.write_text(original)
    output = source
    if alias == 'symlink':
        output = tmp_path / 'symlink.json'
        output.symlink_to(source)
    elif alias == 'hardlink':
        output = tmp_path / 'hardlink.json'
        output.hardlink_to(source)
    result = CliRunner().invoke(app, ['patterns', str(source), '--from-s', '1', '--to-s', '3',
                                      '--out', str(output)])
    assert result.exit_code != 0
    assert source.read_text() == original


def test_range_cli_no_runs_writes_explicit_unknown_extent(tmp_path):
    source, output = tmp_path / 'analysis.json', tmp_path / 'range.json'
    source.write_text(alternating().model_dump_json())
    result = CliRunner().invoke(app, ['patterns', str(source), '--from-s', '30', '--to-s', '40',
                                      '--out', str(output)])
    assert result.exit_code == 0, result.output
    document = json.loads(output.read_text())
    assert document['status'] == 'no-runs'
    assert document['gaps'] == [{'start_t': 30, 'end_t': 40}]
    assert 'no detected run; pattern unknown' in result.output
