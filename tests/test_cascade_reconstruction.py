"""Exercise whole-recording recovery with known catches and known interruptions."""
import pytest

from juggletrack.analyze import AnalyzeConfig, analyze_detections
from juggletrack.arcs.cascade import _flight
from juggletrack.types import Arc, Detection


def recording(*, missing=None):
    hand, apex, fps = .75, .45, 50
    rows, baseline = [], []
    for i in range(24):
        start = .72 * i + .2
        direction = 1 if i % 2 == 0 else -1
        arc = Arc(id=i, t_start=start, t_end=start + 1, ay=1.2, by=-1.2, cy=hand,
                  cx=.5 - .12 * direction, bx=.24 * direction, n_points=51, rmse=0)
        assert arc.apex_y() == pytest.approx(apex)
        if i < 7 or i > 15:
            baseline.append(arc)
        if i == missing:
            continue
        for offset in range(69):
            frame = round(start * fps) + offset
            t = frame / fps
            pos = min(t, arc.t_end)
            rows.append(Detection(frame_idx=frame, t=t, x=arc.x_at(pos), y=arc.y_at(pos)))
    return sorted(rows, key=lambda d: d.frame_idx), baseline


def test_complete_observed_sequence_rejoins_fragmented_extraction(monkeypatch):
    rows, baseline = recording()
    monkeypatch.setattr("juggletrack.analyze.extract_arcs", lambda *a, **kw: baseline)
    before = analyze_detections(rows, AnalyzeConfig(recover_regular_cascades=False,
                                                    recover_stable_apexes=False,
                                                    estimate_contact_times=False))
    result = analyze_detections(rows)
    assert len(before.runs) == 2
    assert [r.catches for r in result.runs] == [24]
    assert not result.drops
    assert result.meta["regular_cascade_recovered"] == 1
    assert analyze_detections(rows, whole_recording=False) == before


def test_missing_ball_is_never_filled_in_from_the_beat(monkeypatch):
    rows, baseline = recording(missing=10)
    monkeypatch.setattr("juggletrack.analyze.extract_arcs", lambda *a, **kw: baseline)
    result = analyze_detections(rows)
    assert "regular_cascade_recovered" not in result.meta
    assert len(result.runs) == 2


def test_unbroken_descent_through_hand_height_is_not_a_reception():
    track = [Detection(frame_idx=i, t=i / 50, x=.4 + .1 * i / 50,
                       y=.45 + (i / 50 - .5)**2) for i in range(76)]
    # Both sides of the apex are visible. The same track then falls below the hands.
    assert _flight(track, 2, 48, midline=.65, hand=.75, height=.3, tol=.014) is None


def test_single_box_reversal_does_not_witness_a_catch():
    points = [(i / 10, .3 + .5 * (i / 10 - .8)**2) for i in range(17)]
    points.extend([(1.7, .705), (1.8, .8), (1.9, .77)])
    track = [Detection(frame_idx=i, t=t, x=.3 + .2 * t, y=y) for i, (t, y) in enumerate(points)]
    result = _flight(track, 0, 16, midline=.625, hand=.8, height=.5, tol=.014)
    assert result is not None
    assert not result[2]


def test_ambiguous_preexisting_boundary_catch_vetoes_replacement(monkeypatch):
    rows, baseline = recording()
    old = baseline[0]
    shift = .4 * .72
    ambiguous = old.model_copy(update={"id": 99, "t_start": old.t_start - shift,
                                      "t_end": old.t_end - shift, "cx": old.cx + .1})
    monkeypatch.setattr("juggletrack.analyze.extract_arcs", lambda *a, **kw: [ambiguous, *baseline])
    result = analyze_detections(rows)
    assert "regular_cascade_recovered" not in result.meta
    assert len(result.runs) == 2
