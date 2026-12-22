"""Tampering checks for the redundant geometry used to choose gallery frames."""
import copy
import json

import pytest

from juggletrack.data.prefix_contact import validate_prefix_contact
from juggletrack.events.catches import hand_line_crossings
from juggletrack.types import Arc


def candidate(**fit_changes):
    arc = Arc(id=-1, t_start=10., t_end=11., ay=1., by=-1., cy=.5,
              bx=.2, cx=.2, n_points=9, rmse=0.)
    arc = arc.model_copy(update=fit_changes)
    time = hand_line_crossings(arc, .5)[1]
    return dict(fit=arc.model_dump(), hand_line_y=.5, estimated_event_t=time,
                x=arc.x_at(time), candidate_id="a" * 64)


def test_valid_contact_is_accepted_without_mutation():
    row = candidate()
    original = copy.deepcopy(row)
    assert validate_prefix_contact(row) is None
    assert row == original


def test_fit_that_keeps_carry_heights_is_accepted_after_a_json_roundtrip():
    row = json.loads(json.dumps(candidate(carry_fit_start_y=.5, carry_fit_end_y=.6)))
    assert row["fit"]["carry_fit_end_y"] == .6
    assert validate_prefix_contact(row) is None


@pytest.mark.parametrize("field, replacement", [
    ("estimated_event_t", 11.1), ("x", .45), ("hand_line_y", .6),
])
def test_contact_edit_with_unchanged_candidate_id_is_rejected(field, replacement):
    row = candidate()
    row[field] = replacement
    with pytest.raises(ValueError, match="falling hand-line crossing"):
        validate_prefix_contact(row)
    assert row['candidate_id'] == "a" * 64


def test_ascending_crossing_with_its_consistent_x_is_not_a_contact():
    row = candidate()
    arc = Arc.model_validate(row['fit'])
    row.update(estimated_event_t=10., x=arc.x_at(10.))
    with pytest.raises(ValueError, match="falling hand-line crossing"):
        validate_prefix_contact(row)


def test_no_real_crossing_retains_canonical_end_time_fallback():
    # Vertex is below the supplied hand line. This is geometric consistency,
    # not proof that derive_events would count a catch for this fragment.
    row = candidate(by=0., cy=.7)
    assert row['estimated_event_t'] == row['fit']['t_end']
    assert validate_prefix_contact(row) is None
    row['estimated_event_t'] = row['fit']['t_start']
    row['x'] = row['fit']['cx']
    with pytest.raises(ValueError, match="falling hand-line crossing"):
        validate_prefix_contact(row)


@pytest.mark.parametrize("field", Arc.model_fields)
@pytest.mark.parametrize("invalid", [None, float('nan'), float('inf'), True])
def test_every_arc_field_is_required_and_finite(field, invalid):
    row = candidate()
    row['fit'][field] = invalid
    with pytest.raises(ValueError):
        validate_prefix_contact(row)


@pytest.mark.parametrize("changes", [
    {'t_start': -1.}, {'t_end': 10.}, {'t_end': 9.}, {'ay': 0.}, {'ay': -1.},
    {'n_points': 0}, {'n_points': 2}, {'n_points': 3.5}, {'rmse': -.1}, {'id': 1.5},
])
def test_invalid_arc_geometry_or_fit_metadata_rejected(changes):
    row = candidate()
    row['fit'].update(changes)
    with pytest.raises(ValueError):
        validate_prefix_contact(row)


@pytest.mark.parametrize("field", ['estimated_event_t', 'x', 'hand_line_y'])
@pytest.mark.parametrize("invalid", [None, True, "0.5", float('nan'), float('inf')])
def test_invalid_contact_fields_rejected(field, invalid):
    row = candidate()
    row[field] = invalid
    with pytest.raises(ValueError):
        validate_prefix_contact(row)


def test_consistent_offscreen_contact_and_hand_height_are_preserved():
    row = candidate(cx=1.2)
    row['hand_line_y'] = 1.1
    arc = Arc.model_validate(row['fit'])
    time = hand_line_crossings(arc, row['hand_line_y'])[1]
    row.update(estimated_event_t=time, x=arc.x_at(time))
    assert row['x'] > 1
    assert validate_prefix_contact(row) is None


def test_negative_contact_time_is_rejected():
    row = candidate()
    row['estimated_event_t'] = -1.
    with pytest.raises(ValueError):
        validate_prefix_contact(row)


@pytest.mark.parametrize("fit", [{}, None, {'t_start': 10.}])
def test_partial_fit_is_rejected(fit):
    row = candidate()
    row['fit'] = fit
    with pytest.raises(ValueError, match="complete finite fitted arc"):
        validate_prefix_contact(row)


@pytest.mark.parametrize("changes", [
    {'by': 1e308}, {'ay': 1e308, 'cy': 1e308}, {'bx': 1e308, 'cx': 1e308},
    {'t_end': 1e308},
])
def test_finite_coefficients_that_overflow_crossing_math_are_rejected(changes):
    row = candidate()
    row['fit'].update(changes)
    with pytest.raises(ValueError):
        validate_prefix_contact(row)


def test_tolerance_does_not_scale_with_large_source_clock():
    row = candidate(t_start=1e6, t_end=1e6+1)
    assert validate_prefix_contact(row) is None
    row['estimated_event_t'] += 1e-5
    with pytest.raises(ValueError):
        validate_prefix_contact(row)


def test_preserves_geometry_emitted_by_real_prefix_replay():
    from juggletrack.pipeline.anchored_prefix import _propose_anchored_prefix
    from juggletrack.sim import simulate_cascade

    data = simulate_cascade(n_throws=12, fps=30, noise=.003, dropout=.1, seed=1)
    primary = [d for d in data.detections if d.t >= 2.]
    supplemental = [d for d in data.detections if d.t < 2.]
    frames = [(i, i/30) for i in range(max(d.frame_idx for d in data.detections)+1)]
    report = _propose_anchored_prefix(primary, supplemental, frames)
    assert report['confirmations']
    for row in report['confirmations']:
        assert validate_prefix_contact(row) is None
