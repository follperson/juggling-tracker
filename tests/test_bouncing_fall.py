"""A corroborated rebound adds a drop for an already-uncounted flight."""
import pytest

from juggletrack import analyze
from juggletrack.events.catches import hand_line_crossings, reported_catches
from juggletrack.sim import simulate_cascade


@pytest.fixture
def case():
    clip = simulate_cascade(60, drop_at_throw=48, continue_after_drop=True, include_held=True)
    detections = [d for d in clip.detections if d.frame_idx % 3 == 2]
    cfg = analyze.AnalyzeConfig(recover_noisy_flights=True)
    baseline = analyze.analyze_detections(detections)
    assert not baseline.drops
    assert len(reported_catches(baseline)) == 56
    return clip, detections, cfg, baseline


def test_rebound_confirms_one_drop_without_changing_later_catches(case):
    clip, detections, cfg, baseline = case
    result = analyze.analyze_detections(detections, cfg)
    drop, = [d for d in result.drops if d not in baseline.drops]
    assert [d for d in result.drops if d != drop] == baseline.drops
    assert drop.t == pytest.approx(clip.missed_catch_t, abs=0.02)
    original = next(a for a in baseline.arcs if a.id == drop.arc_id)
    assert (drop.t, drop.x) == (hand_line_crossings(original, baseline.hand_line_y)[1], original.x_at(drop.t))
    assert reported_catches(result) == reported_catches(baseline)
    assert result.hand_line_y == baseline.hand_line_y
    assert result.uncounted == baseline.uncounted
    assert result.meta == baseline.meta
    before, after = next((a, b) for a, b in zip(baseline.arcs, result.arcs, strict=True) if a.id == drop.arc_id)
    assert after.missed_fall_t > drop.t
    assert before.model_copy(update={
        "missed_fall_t": after.missed_fall_t, "missed_fall_x": after.missed_fall_x,
        "missed_fall_y": after.missed_fall_y,
    }) == after
    assert [a for a in result.arcs if a.id != drop.arc_id] == [a for a in baseline.arcs if a.id != drop.arc_id]


@pytest.mark.parametrize("distraction", ["different_size", "lifted_rest", "shorter_observation"])
def test_the_rebound_and_rest_must_corroborate_the_same_path(case, distraction):
    from juggletrack.arcs.bouncing_fall import mark_bouncing_falls

    clip, detections, cfg, baseline = case
    changes = []
    for d in detections:
        if distraction == "shorter_observation" and d.t > clip.missed_catch_t + 1:
            continue
        if d.t > clip.missed_catch_t and d.y > 0.8:
            if distraction == "different_size":
                # A different shape with the same area occupies the deeper path.
                w, h = (0.04, 0.02) if d.t > clip.missed_catch_t + 0.25 else (0.02, 0.04)
                d = d.model_copy(update={"w": w, "h": h})
            elif distraction == "lifted_rest" and d.t > clip.missed_catch_t + 0.75:
                d = d.model_copy(update={"y": d.y - 0.04})
        changes.append(d)
    assert mark_bouncing_falls(baseline, changes, cfg) is baseline.arcs


def test_ordinary_analysis_does_not_apply_the_experiment(case, monkeypatch):
    _, detections, _, _ = case

    def unexpected(*args):
        pytest.fail("ordinary analysis attempted experimental rebound recovery")

    monkeypatch.setattr(analyze, "_confirm_bouncing_fall", unexpected)
    analyze.analyze_detections(detections)


def _low_flight(detections, start, x0, x1):
    from juggletrack.types import Detection

    first = next(d.frame_idx for d in detections if d.t >= start)
    return [
        Detection(frame_idx=first + 3 * i, t=(first + 3 * i) / 30,
                  x=x0 + (x1 - x0) * i / 6, y=.65 - .01 * i * (6 - i))
        for i in range(7)
    ]


@pytest.mark.parametrize(("offset", "x0"), [(-.45, .39), (.15, .41)])
def test_separately_launched_ball_can_return_to_the_same_hand(case, offset, x0):
    clip, detections, cfg, _ = case
    points = _low_flight(detections, clip.missed_catch_t + offset, x0, .59)
    dets = detections + [
        d.model_copy(update={"w": .024 + i * .0005, "h": .026 - i * .0005})
        for i, d in enumerate(points)
    ]
    baseline = analyze.analyze_detections(dets)
    result = analyze.analyze_detections(dets, cfg)
    drop, = [d for d in result.drops if d not in baseline.drops]
    assert drop.t == pytest.approx(clip.missed_catch_t, abs=.02)
    assert [d for d in result.drops if d != drop] == baseline.drops
    assert reported_catches(result) == reported_catches(baseline)
    assert [a for a in result.arcs if a.id != drop.arc_id] == [a for a in baseline.arcs if a.id != drop.arc_id]


@pytest.mark.parametrize(("offset", "x0", "x1", "missing_launch"), [
    (-.55, .41, .59, False),  # Close enough to the target for a swap near the hand.
    (.15, .59, .59, False),   # The apparent return could be a save and rethrow.
    (.15, .41, .59, True),    # The arc has no observed launch in the other hand.
    (.25, .41, .59, False),   # The short flight was not independently tracked.
])
def test_ambiguous_competing_return_still_vetoes_a_drop(case, offset, x0, x1, missing_launch):
    clip, detections, cfg, _ = case
    points = _low_flight(detections, clip.missed_catch_t + offset, x0, x1)
    dets = detections + (points[1:] if missing_launch else points)
    baseline = analyze.analyze_detections(dets)
    result = analyze.analyze_detections(dets, cfg)
    assert result.drops == baseline.drops == []
    assert reported_catches(result) == reported_catches(baseline)


def test_size_change_on_competing_flight_still_vetoes_a_drop(case):
    clip, detections, cfg, _ = case
    spare = _low_flight(detections, clip.missed_catch_t + .15, .41, .59)
    dets = detections + [
        d.model_copy(update={"w": .02 if i < 3 else .05, "h": .03}) for i, d in enumerate(spare)
    ]
    assert not analyze.analyze_detections(dets, cfg).drops


def test_later_competing_return_preserves_an_earlier_drop(case):
    clip, detections, cfg, _ = case
    spare = _low_flight(detections, clip.missed_catch_t + .15, .41, .59)
    second = [
        d.model_copy(update={"t": d.t + 32, "frame_idx": d.frame_idx + 960})
        for d in detections + spare
    ]
    result = analyze.analyze_detections(detections + second, cfg)
    drop, = result.drops
    assert drop.t == pytest.approx(clip.missed_catch_t, abs=.02)
    assert reported_catches(result) == reported_catches(analyze.analyze_detections(detections + second))
