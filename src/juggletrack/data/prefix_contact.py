"""Check gallery contact coordinates against the candidate's supplied fitted arc."""
from __future__ import annotations

import math

from juggletrack.events.catches import hand_line_crossings
from juggletrack.types import Arc


def _finite_number(value: object) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def validate_prefix_contact(candidate: dict) -> None:
    """Reject contact time/position inconsistent with the canonical falling crossing.

    This checks the complete supplied Arc and the redundant gallery coordinates.
    It deliberately retains hand_line_crossings' negative-discriminant fallback
    to t_end. It does not authenticate the supplied fit/hand height, establish
    source identity or prove that a prop was released or retained. Callers must
    still validate source bindings, candidate IDs and review evidence separately.
    No catch eligibility gates or event-core thresholds are changed here.
    """
    if not isinstance(candidate, dict):
        raise ValueError("prefix candidate must be a mapping")
    fit = candidate.get("fit")
    if (not isinstance(fit, dict)
            or any(not _finite_number(fit.get(key)) for key, field in Arc.model_fields.items()
                   if field.is_required() or key in fit)):
        raise ValueError("prefix contact requires a complete finite fitted arc")
    # Strict validation rejects boolean/inexact integer fields and numeric strings.
    arc = Arc.model_validate(fit, strict=True)
    if (not 0 <= arc.t_start < arc.t_end or arc.ay <= 0
            or arc.n_points < 3 or arc.rmse < 0):
        raise ValueError("prefix contact requires a meaningful fitted arc")
    if any(not _finite_number(candidate.get(key))
           for key in ("estimated_event_t", "x", "hand_line_y")):
        raise ValueError("prefix contact coordinates must be finite numbers")
    time, x, hand = (candidate[key] for key in ("estimated_event_t", "x", "hand_line_y"))
    if time < 0:
        raise ValueError("prefix contact time must be nonnegative")
    try:
        discriminant = arc.by**2 - 4.0 * arc.ay * (arc.cy - hand)
        if not math.isfinite(discriminant):
            raise ValueError("prefix contact crossing is not finite")
        crossings = hand_line_crossings(arc, hand)
        expected_time = crossings[1]
        expected_x = arc.x_at(expected_time)
        curve_values = (arc.x_at(arc.t_end), arc.y_at(arc.t_end),
                        arc.apex_t(), arc.apex_y())
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("prefix contact crossing is not finite") from exc
    if not all(math.isfinite(value) for value in (*crossings, expected_x, *curve_values)):
        raise ValueError("prefix contact crossing is not finite")
    # Absolute tolerance only: a large source clock must not permit a larger edit.
    if (abs(time - expected_time) > 1e-9 or abs(x - expected_x) > 1e-9):
        raise ValueError("prefix contact disagrees with the fitted falling hand-line crossing")
