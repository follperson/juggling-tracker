import numpy as np
import pytest

from juggletrack.events.contact_motion import estimate_contact_from_track
from juggletrack.types import Arc, CatchEvent, Detection


def scene(*, delay=0., scale=1., contact=True, noise=.0001, seed=1):
    rng = np.random.default_rng(seed)
    arc = Arc(id=7, t_start=delay, t_end=delay + 1.05 * scale, ay=.4 / scale**2,
              by=-.4 / scale, cy=.4, bx=.1 / scale, cx=.3, n_points=30, rmse=.0001)
    crossing = CatchEvent(arc_id=7, t=delay + 1.1 * scale, x=.41)
    track = []
    for i, t in enumerate(np.arange(0, 1.4, 1 / 60)):
        y = .3 + .4 * (t - .5)**2
        x = .3 + .1 * t
        if contact and t > 1:
            y = .4 + .04 * (t - 1)
            x = .4 - .03 * (t - 1)
        track.append(Detection(frame_idx=i, t=delay + t * scale,
                               x=x + rng.normal(0, noise), y=y + rng.normal(0, noise)))
    return arc, crossing, track


def test_estimates_observed_change_without_a_fixed_offset():
    for scale in (.5, 1., 4.):
        for delay in (0., 120.):
            arc, crossing, track = scene(scale=scale, delay=delay)
            estimate = estimate_contact_from_track(arc, crossing, track)
            assert estimate.confidence == "supported", estimate
            assert abs(estimate.t - (delay + scale)) < .02 * scale
            assert estimate.frame_idx is not None and estimate.x is not None
            observed = next(d for d in track if d.frame_idx == estimate.frame_idx)
            assert estimate.x == observed.x and estimate.observed_t == observed.t
            assert estimate.interval_start_t <= estimate.t <= estimate.interval_end_t
            assert estimate.crossing_t == crossing.t


def test_unchanged_ballistic_descent_abstains_including_a_drop():
    arc, crossing, track = scene(contact=False)
    estimate = estimate_contact_from_track(arc, crossing, track)
    assert estimate.confidence == "abstained" and estimate.t is None


def test_contact_estimate_is_not_forced_to_precede_original_crossing():
    arc, crossing, track = scene()
    crossing = crossing.model_copy(update={"t": .98})
    estimate = estimate_contact_from_track(arc, crossing, track)
    assert estimate.confidence == "supported"
    assert estimate.t > crossing.t


def test_missing_contact_samples_or_truncated_tail_abstain():
    arc, crossing, track = scene()
    hole = [d for d in track if not .9 <= d.t <= 1.1]
    estimate = estimate_contact_from_track(arc, crossing, hole)
    assert estimate.confidence == "abstained"
    assert estimate.t is None
    short = [d for d in track if d.t < 1.02]
    assert estimate_contact_from_track(arc, crossing, short).t is None


def test_stationary_or_held_ball_motion_is_not_free_flight():
    arc, crossing, track = scene()
    held = [d.model_copy(update={"y": .4 + .01 * d.t}) for d in track]
    assert estimate_contact_from_track(arc, crossing, held).t is None


@pytest.mark.parametrize("field", ["x", "y", "confidence"])
def test_nonfinite_observations_abstain(field):
    arc, crossing, track = scene()
    track[50] = track[50].model_copy(update={field: float("nan")})
    assert estimate_contact_from_track(arc, crossing, track).reason == "invalid_observed_path"


def test_offline_ledger_retimes_only_the_counted_arc_and_roundtrips():
    from juggletrack.events.catches import landing_catches, reported_catches
    from juggletrack.events.contact_motion import timed_catches
    from juggletrack.types import Run, SessionResult

    arc, _, centers = scene()
    session = SessionResult(
        arcs=[arc, arc.model_copy(update={"id": 8})], hand_line_y=arc.y_at(1.075),
        runs=[Run(start_t=0, end_t=1.1, catches=1, throws=1, arc_ids=[arc.id])],
    )
    # A pre-timing analysis.json has no catch table.
    legacy = SessionResult.model_validate_json(session.model_dump_json(exclude={"catches"}))
    original, = landing_catches(legacy)
    fallback, = reported_catches(legacy)
    assert fallback.t == original.t and fallback.timing_source == "hand_line"

    session.catches = timed_catches(centers, session)
    event, = reported_catches(SessionResult.model_validate_json(session.model_dump_json()))
    assert event.arc_id == original.arc_id == arc.id
    assert event.t == pytest.approx(1.0, abs=.01)
    assert event.crossing_t == original.t and event.crossing_x == original.x
    assert event.timing_source == "ball_motion"
    assert event.motion_interval_s[0] <= event.t <= event.motion_interval_s[1]
    assert event.frame_idx in {d.frame_idx for d in centers}
    assert timed_catches(list(reversed(centers)), session) == [event]
    assert timed_catches([], session) == [fallback]

    session.catches = [event.model_copy(update={"arc_id": 8})]
    with pytest.raises(ValueError, match="disagree"):
        reported_catches(session)
