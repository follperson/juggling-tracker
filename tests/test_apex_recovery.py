import math

import numpy as np

from juggletrack.arcs.fit import fit_arc
from juggletrack.arcs.recover import _apexes, _grow, accept_stable_flights, stable_cohort
from juggletrack.types import Arc


def arc(start, *, gravity=.4, height=.4, identity=0):
    half = math.sqrt(height / gravity)
    return Arc(id=identity, t_start=start, t_end=start + 2 * half, ay=gravity,
               by=-2 * gravity * half, cy=.7, bx=.1, cx=.3, n_points=61, rmse=.001)


def cohort():
    return [arc(i * 3, identity=i) for i in range(14)]


def accept(existing, proposed):
    return accept_stable_flights(existing, proposed, .7, resid_tol=.02,
                                 min_points=6, min_duration=.15, cohort=stable_cohort(existing, .7, .02),
                                 shape=16 / 9)


def test_supplement_preserves_every_baseline_fit_and_adds_independent_flight():
    existing = cohort()
    before = [a.model_dump() for a in existing]
    proposed = arc(45, identity=-1)
    result = accept(existing, [proposed])
    assert [a.model_dump() for a in result[:len(existing)]] == before
    assert len(result) == len(existing) + 1
    assert result[-1].id == 14
    assert proposed.id == -1  # No input mutation.


def test_duplicate_proposals_and_existing_apex_evidence_are_not_counted_twice():
    existing = cohort()
    assert accept(existing, [existing[3]]) == existing
    result = accept(existing, [arc(45), arc(45)])
    assert len(result) == len(existing) + 1


def test_weak_or_heterogeneous_cohort_and_held_motion_do_not_qualify():
    assert accept(cohort()[:4], [arc(45)]) == cohort()[:4]
    mixed = [arc(i * 3, gravity=.2 if i % 2 else .7, identity=i) for i in range(14)]
    assert accept(mixed, [arc(45)]) == mixed
    held = arc(45, height=.01)
    assert accept(cohort(), [held]) == cohort()


def test_truncated_and_floor_bound_candidates_are_rejected():
    existing = cohort()
    truncated = arc(45).model_copy(update={"t_end": 46.6})
    floor = arc(45).model_copy(update={"t_end": 47.3})
    assert accept(existing, [truncated, floor]) == existing


def test_witnessed_apex_growth_agrees_with_direct_fit_without_hand_motion():
    original = arc(0)
    rows = np.asarray([(t, original.x_at(t), original.y_at(t), 1.)
                       for t in np.linspace(0, 2, 61)])
    apexes = _apexes(rows[:, 2], .04)
    assert apexes == [30]
    grown = _grow(rows, 30, .02)
    direct = fit_arc(rows)
    assert grown is not None
    assert np.allclose([grown.ay, grown.by, grown.cy, grown.bx, grown.cx],
                       [direct.ay, direct.by, direct.cy, direct.bx, direct.cx])
    assert _apexes(np.linspace(.4, .8, 30), .04) == []


def test_weak_cohort_skips_expensive_proposal_pass(monkeypatch):
    from juggletrack.analyze import AnalyzeConfig, analyze_detections
    from juggletrack.sim import simulate_cascade

    def unexpected(*args, **kwargs):
        raise AssertionError("weak cohort must not propose flights")

    monkeypatch.setattr("juggletrack.arcs.recover.propose_apex_flights", unexpected)
    detections = simulate_cascade(n_throws=4, seed=1).detections
    baseline = analyze_detections(detections)
    enabled = analyze_detections(detections, AnalyzeConfig(recover_stable_apexes=True))
    assert enabled == baseline


def test_growth_fast_path_matches_exact_reference_across_noise_and_clock_scales():
    rng = np.random.default_rng(20261126)
    for scale in (.1, 1., 10.):
        for offset in (0., 1e6):
            for noise in (0., .001, .006):
                times = np.linspace(0, 2, 61)
                rows = np.column_stack((times * scale + offset,
                                        .3 + .1 * times + rng.normal(0, noise, len(times)),
                                        .7 - .8 * times + .4 * times**2
                                        + rng.normal(0, noise, len(times)),
                                        rng.uniform(.1, 1, len(times))))
                for apex in _apexes(rows[:, 2], .04):
                    fast = _grow(rows, apex, .02)
                    exact = _grow(rows, apex, .02, exact=True)
                    assert fast == exact
