"""A second fitted stream can supply a missing observed flight without moving accepted events."""
import pytest

from juggletrack.analyze import AnalyzeConfig, _events_from_arcs
from juggletrack.events.catches import landing_catches, reported_catches
from juggletrack.pipeline.profile_flights import complete_profile_runs
from juggletrack.types import Arc, ColorRecoveredRun, Detection, SessionResult


def fitted(indices, *, id_base=0):
    arcs = []
    for i in indices:
        start = .5 + i * .3
        arcs.append(Arc(id=id_base + i, t_start=start, t_end=start + .5,
                        ay=2., by=-1., cy=.55, bx=.5 if i % 2 == 0 else -.5,
                        cx=.35 if i % 2 == 0 else .65, n_points=16, rmse=.001))
    session = _events_from_arcs(arcs, 5., AnalyzeConfig(), hand_line_override=.55)
    assert len(session.runs) == 1
    run = ColorRecoveredRun(**session.runs[0].model_dump(), hand_line_y=.55)
    return session.model_copy(update={'runs': [run]})


@pytest.mark.parametrize('estimate', [False, True])
def test_unique_witness_restores_start_and_interior_and_never_appends_a_terminal(estimate):
    combined = fitted([1, 2, 3, 5, 6, 7])
    before = reported_catches(combined)
    if estimate:
        before = [e.model_copy(update={'t': e.t-.012}) for e in before]
        combined = combined.model_copy(update={'catches': before})
    donor = fitted(range(9), id_base=100)
    cfg = AnalyzeConfig(estimate_contact_times=estimate)
    motion = [Detection(frame_idx=120, t=4., x=.5, y=.55)]
    result = complete_profile_runs(combined, SessionResult(), donor, lambda: donor, motion, cfg)
    assert [a for a in result.arcs if a.id in combined.runs[0].arc_ids] == combined.arcs
    after = reported_catches(result)
    assert all(e in after for e in before)
    assert len(after) == result.runs[0].catches == len(landing_catches(result)) == 8
    assert [e.t for e in after if e not in before] == pytest.approx([1., 2.2])
    assert (result.catches is None) == (not estimate)
    assert result.meta['color_recovered_catches'] == 8
    assert result.drops == combined.drops


def test_one_stream_cannot_extend_a_run_at_its_leading_edge():
    combined = fitted([1, 2, 3, 4, 5, 6])
    donor = fitted(range(8), id_base=100)
    result = complete_profile_runs(combined, SessionResult(), donor, SessionResult,
                                   [Detection(frame_idx=120, t=4., x=.5, y=.55)], AnalyzeConfig())
    assert result is combined


def test_enrolled_or_unrelated_run_receives_no_new_report():
    base = fitted([1, 2, 3, 5, 6])
    donor = fitted(range(8), id_base=100)
    def unused():
        pytest.fail('should not need a third fit')
    for accepted, alternate in [(base, donor), (SessionResult(), fitted(range(15, 21)))]:
        assert complete_profile_runs(base, accepted, alternate, unused, [], AnalyzeConfig()) is base


def test_unconfirmed_neighbors_cannot_reinstate_a_false_catch_inside_a_partial_run():
    combined = fitted([0, 1, 2, 3, 5])
    donor = fitted(range(6), id_base=100)
    # A donor arc can look ballistic even if the reception failed. A different
    # confirmed sequence elsewhere cannot vouch for both surrounding catches.
    other = fitted(range(10, 16))
    result = complete_profile_runs(combined, SessionResult(), donor, lambda: other,
                                   [Detection(frame_idx=120, t=4., x=.5, y=.55)], AnalyzeConfig())
    assert result is combined


def test_existing_reported_clock_survives_geometric_only_additions():
    combined = fitted([0, 1, 2, 3, 5])
    before = [e.model_copy(update={'t': e.t-.01}) for e in reported_catches(combined)]
    combined = combined.model_copy(update={'catches': before})
    donor = fitted(range(6), id_base=100)
    result = complete_profile_runs(combined, SessionResult(), donor, lambda: donor,
                                   [Detection(frame_idx=120, t=4., x=.5, y=.55)],
                                   AnalyzeConfig(estimate_contact_times=False))
    assert len(reported_catches(result)) == 6
    assert all(e in reported_catches(result) for e in before)
