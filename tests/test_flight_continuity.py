"""Label-derived continuity diagnostics must detect gaps without reusing extraction."""
import math

import pytest

from juggletrack.eval.flight_continuity import score_flight_continuity
from juggletrack.eval.flight_reference import Flight, FlightReference
from juggletrack.types import Detection


def point(i, x=0.5, y=0.2):
    return Detection(frame_idx=i, t=i / 10, x=x, y=y, w=0, h=0, confidence=1)


def reference():
    return FlightReference(flights=[Flight(
        ball=0, launch_t=0, apex_t=0.5, apex_x=0.5, apex_y=0.2,
        landing_t=1, landing_x=0.5, hand_y=0.7, whole=True, caught=True,
    )], pattern_height=0.5, pattern_width=0.4, sweep=[], trusted=True, span=(0, 1))


def score(tracks, predictions, ref=None):
    return score_flight_continuity(ref or reference(), tracks, predictions,
                                   width=100, height=200, fps=10,
                                   frame_count=11, tolerance_px=5)


def test_contiguous_hole_and_phase_denominators():
    labels = [point(i) for i in range(11)]
    predictions = [p for p in labels if not 3 <= p.frame_idx <= 6]
    report = score([labels], predictions)
    row = report["per_flight"][0]
    assert (report["matched_frames"], report["visible_frames"]) == (7, 11)
    assert (row["longest_miss_frames"], row["longest_miss_start_frame"]) == (4, 3)
    assert row["longest_miss_s"] == 0.4
    assert (row["ascending_visible"], row["ascending_matched"]) == (6, 3)
    assert (row["descending_visible"], row["descending_matched"]) == (5, 4)


def test_label_gap_is_unjudged_and_breaks_miss_streak():
    labels = [point(i) for i in range(11) if i != 5]
    row = score([labels], [point(0), point(10)])["per_flight"][0]
    assert row["unlabelled_frames"] == 1
    assert row["visible_frames"] == 10
    assert row["longest_miss_frames"] == 4


def test_controls_empty_oracle_and_duplicate_predictions():
    labels = [point(i) for i in range(11)]
    assert score([labels], [])["longest_miss_s"] == 1.1
    oracle = score([labels], labels)
    assert oracle["fully_matched_flights"] == 1
    assert oracle["visible_recall"] == 1
    assert score([labels], labels * 2) == oracle


def test_global_assignment_does_not_credit_held_ball_to_flight():
    flying = [point(i) for i in range(11)]
    held = [point(i, x=0.52) for i in range(11)]
    # Inside flying ball's radius, but exactly on a held labelled ball.
    assert score([flying, held], held)["matched_frames"] == 0
    # Two predictions at that position can cover both labels, one per target.
    assert score([flying, held], held * 2)["matched_frames"] == 11


def test_matching_uses_pixel_aspect_ratio():
    labels = [point(i) for i in range(11)]
    assert score([labels], [point(i, y=0.23) for i in range(11)])["matched_frames"] == 0
    assert score([labels], [point(i, x=0.53) for i in range(11)])["matched_frames"] == 11


@pytest.mark.parametrize("bad", [point(11), point(0, x=math.nan),
                                  point(0).model_copy(update={"t": 0.1})])
def test_rejects_bad_coordinates_frames_and_clocks(bad):
    with pytest.raises(ValueError):
        score([[point(0)]], [bad])


def test_rejects_duplicate_ball_labels():
    with pytest.raises(ValueError, match="duplicate label"):
        score([[point(0), point(0)]], [])


def test_ignores_incomplete_and_drop_flights():
    ref = reference()
    ref.flights += [ref.flights[0].model_copy(update={"whole": False}),
                    ref.flights[0].model_copy(update={"caught": False})]
    assert score([[point(i) for i in range(11)]], [], ref)["flights"] == 1
