import json

import numpy as np
import pytest
from pydantic import ValidationError

from juggletrack.analyze import AnalyzeConfig, _events_from_arcs, analyze_detections
from juggletrack.arcs.extract import extract_arcs
from juggletrack.events.handline import estimate_hand_line
from juggletrack.sim import CascadeParams, simulate_cascade
from juggletrack.types import Arc, Detection, SessionResult


@pytest.mark.parametrize(("whole_recording", "enabled", "expected"), [
    (True, True, "whole-recording"), (True, False, "off"),
    (False, True, "streaming"), (False, False, "off"),
])
def test_fragment_recovery_mode_preserves_enrollment_exclusion(monkeypatch, whole_recording, enabled, expected):
    observed = []

    def extract(detections, *, recovery_mode, **kwargs):
        observed.append(recovery_mode)
        return []

    monkeypatch.setattr("juggletrack.analyze.extract_arcs", extract)
    detections = simulate_cascade(n_throws=3).detections
    analyze_detections(detections, whole_recording=whole_recording, recover_merged_flights=enabled)
    assert observed == [expected]


def test_end_to_end_clean_run():
    r = simulate_cascade(n_throws=12, fps=30.0, noise=0.003, dropout=0.1, seed=1)
    sr = analyze_detections(r.detections)
    assert len(sr.runs) == 1
    assert sr.runs[0].catches == 12
    assert sr.runs[0].end_reason == "stop"
    assert sr.hand_line_y == pytest.approx(r.params.hand_y, abs=0.03)
    back = SessionResult.model_validate(json.loads(sr.model_dump_json()))
    assert back == sr


def test_end_to_end_drop_run():
    r = simulate_cascade(n_throws=20, fps=30.0, drop_at_throw=8, seed=1)
    sr = analyze_detections(r.detections)
    assert len(sr.runs) == 1
    assert sr.runs[0].end_reason == "drop"
    assert len(sr.drops) == 1
    assert sr.drops[0].t == pytest.approx(r.missed_catch_t, abs=0.1)


def test_drift_cohort_gate_runs_before_drop_detection():
    """A rejected drift-cohort run must not leak a DropEvent into sr.drops.

    Reuses the turn-4 drift-cohort fixture (tests/test_extract.py::
    test_slow_drift_junk_cohort_known_gap: 3 spatially-separated, briskly
    drifting paths that each fit as a plausible arc but are structurally
    not-juggling as a run -- unidirectional, monotonic, never alternating).
    That test already confirms ``sr.runs == []``. The bug this fixture adds
    on top: give the LAST path a longer tail so it keeps being "detected"
    well past its own hand-line crossing, ending far below hand height
    (``y`` far past ``hand_line + FLOOR_MARGIN``) while still descending
    (``vy_at(t_end) > 0``) and with no later arc to continue the pattern --
    exactly the two-signal combination (``floor_descent`` +
    ``periodicity_collapse``) ``detect_drops`` mints a DropEvent for. Before
    the fix, ``_events_from_arcs`` ran ``detect_drops`` on the ungated runs
    and only filtered ``runs`` afterward, so this junk run's drop survived
    into ``sr.drops`` even though the run itself was correctly rejected.
    Gating before drop detection means the junk run's arcs never reach
    ``detect_drops`` at all.

    The control (reusing ``test_end_to_end_drop_run``'s real cascade-drop
    scenario) confirms the fix doesn't just suppress drops outright: a
    genuine drop in a genuine (non-drift-cohort) run is still detected.
    """
    fps = 30.0
    dets = []
    for k in range(3):
        t0 = 0.5 + k * 0.7
        v0, a = 0.12, 0.1
        # Paths 0 and 1 keep the original 1.2s window (they end back near
        # the hand line, same as test_slow_drift_junk_cohort_known_gap).
        # Path 2 (the last -- no later path's detections to collide with in
        # time) gets a longer window so its tail keeps falling well past
        # its own hand-line crossing instead of stopping right at it.
        dur = 2.0 if k == 2 else 1.2
        for i in range(int(dur * fps)):
            dt = i / fps
            dets.append(Detection(
                frame_idx=int((t0 + dt) * fps), t=t0 + dt,
                x=0.15 + 0.22 * k + 0.15 * dt,
                y=0.6 - v0 * dt + a * dt * dt,
            ))
    sr_junk = analyze_detections(dets)
    assert sr_junk.runs == [], "drift-cohort run gate must still reject this cohort's run"
    assert sr_junk.drops == [], "a gated-out junk run must not leak a DropEvent"

    r = simulate_cascade(n_throws=20, fps=30.0, drop_at_throw=8, seed=1)
    sr_control = analyze_detections(r.detections)
    assert len(sr_control.runs) == 1
    assert len(sr_control.drops) == 1, "a real drop in a real run must still be detected"


def test_video_end_run():
    r = simulate_cascade(n_throws=12, fps=30.0, seed=1)
    cutoff = r.catch_times[8] + 0.05
    truncated = [d for d in r.detections if d.t <= cutoff]
    sr = analyze_detections(truncated)
    assert sr.runs and sr.runs[-1].end_reason == "video_end"


def _slow_run(last_seen: float) -> list[Arc]:
    """Four slow-motion flights of 2.5 s on a hand line at y 0.7, thrown
    1.2 s apart from alternating hands. Each is seen from its throw to its
    catch, except the last, which is seen for ``last_seen`` seconds."""
    arcs = []
    for k in range(4):
        t0 = 10.0 + 1.2 * k
        x0, vx = (0.35, 0.12) if k % 2 == 0 else (0.65, -0.12)
        seen = last_seen if k == 3 else 2.5
        arcs.append(Arc(
            id=k, t_start=t0, t_end=t0 + seen, ay=0.15, by=-0.375, cy=0.7,
            bx=vx, cx=x0, n_points=int(seen * 30), rmse=0.005,
        ))
    return arcs


@pytest.mark.xfail(strict=True, reason="known gap: every top of a held ball moved up and down "
                   "grows into a flight, and no rule found separates it from a thrown ball "
                   "(docs/parameter-tuning.md)")
def test_a_held_ball_moved_up_and_down_counts_no_catch():
    """A ball held in one hand and lifted and lowered by 5% of the frame
    once a second, for 20 s, is never thrown, so no catch may count. The
    count is 19, one for nearly every top."""
    rng = np.random.default_rng(0)
    dets = [
        Detection(
            frame_idx=f, t=f / 30.0, x=0.5 + rng.normal(0, 0.005),
            y=0.6 + 0.05 * np.sin(2 * np.pi * f / 30.0) + rng.normal(0, 0.005),
        )
        for f in range(601)
    ]
    sr = analyze_detections(dets)
    assert sum(run.catches for run in sr.runs) == 0


def test_video_end_margin_follows_the_catch_witness_margin():
    """A run's end_t is the falling hand-line crossing of its last flight,
    the same time the catch on that flight must be witnessed at. When the
    witness margin, which grows with the flight, counts that catch, the end
    of the run was seen: the run stops, it does not hit the video end. When
    the crossing lies beyond the margin, the catch is not counted and the
    run hits the video end."""
    caught = _slow_run(last_seen=2.2)  # crossing 0.3 s after the last detection
    sr = _events_from_arcs(caught, caught[-1].t_end, AnalyzeConfig(), hand_line_override=0.7)
    assert [(run.catches, run.end_reason) for run in sr.runs] == [(4, "stop")]

    cut = _slow_run(last_seen=1.9)  # crossing 0.6 s after the last detection
    sr = _events_from_arcs(cut, cut[-1].t_end, AnalyzeConfig(), hand_line_override=0.7)
    assert [(run.catches, run.end_reason) for run in sr.runs] == [(3, "video_end")]


def test_video_end_margin_follows_the_flight_that_ends_the_run():
    """The video-end check reads the margin of the flight whose crossing is
    the run's end_t, not of any other flight in the run. A real-time run
    opens with a high throw of 1.5 s, whose margin is 0.225 s, and goes on
    with throws of 0.6 s every 0.3 s. Its last flight is seen until 0.2 s
    before its crossing: more than that flight's margin of 0.15 s, so its
    catch is not counted and the run hits the video end."""
    arcs = []
    for k in range(10):
        t0 = 10.0 + 0.3 * k
        flight_s = 1.5 if k == 0 else 0.6
        seen = flight_s - 0.2 if k == 9 else flight_s
        x0, vx = (0.35, 0.3 / flight_s) if k % 2 == 0 else (0.65, -0.3 / flight_s)
        arcs.append(Arc(
            id=k, t_start=t0, t_end=t0 + seen, ay=1.0, by=-flight_s, cy=0.7,
            bx=vx, cx=x0, n_points=round(seen * 30), rmse=0.005,
        ))
    sr = _events_from_arcs(arcs, arcs[-1].t_end, AnalyzeConfig(), hand_line_override=0.7)
    assert [(run.catches, run.end_reason) for run in sr.runs] == [(9, "video_end")]


def test_shuffle_invariance_end_to_end():
    """Spec property test: catch counts invariant under detection reordering."""
    r = simulate_cascade(n_throws=12, fps=30.0, noise=0.002, seed=4)
    sr_a = analyze_detections(r.detections)
    shuffled = list(r.detections)
    np.random.default_rng(0).shuffle(shuffled)
    sr_b = analyze_detections(shuffled)
    assert sr_a == sr_b


def test_empty_input():
    sr = analyze_detections([])
    assert sr.runs == [] and sr.arcs == [] and sr.drops == []


@pytest.mark.parametrize("whole", [True, False], ids=["recording", "live-window"])
@pytest.mark.parametrize(("start", "end"), [(4.0, 5.5), (5.0, 5.3), (9.0, 99.0), (0.0, 99.0)])
def test_boxes_without_confidence_change_nothing(start, end, whole):
    """In a long stretch, a short one, at the end and everywhere."""
    params = CascadeParams(g=2.0, period_s=0.4, dwell_s=0.24)
    dets = simulate_cascade(n_throws=20, params=params, noise=0.001, seed=0).detections
    seen = [d for d in dets if not start <= d.t < end]
    mixed = [d.model_copy(update={"confidence": 0.0}) if start <= d.t < end else d for d in dets]
    result, expected = (analyze_detections(boxes, whole_recording=whole) for boxes in (mixed, seen))
    if seen:
        assert (result.meta.pop("n_detections"), expected.meta.pop("n_detections")) == (len(dets), len(seen))
    assert result == expected


def test_cluster_merge_dist_rejects_negative():
    """Plan 5 task 2: cluster_merge_dist feeds cluster_detections' merge_dist
    directly -- a negative value has no sane meaning there (euclidean
    distance is never negative) and would either silently disable
    clustering in a confusing way or blow up downstream; reject it at
    config construction, matching the existing AnalyzeConfig/RealtimeConfig
    validation pattern (see RealtimeConfig._validate_envelope)."""
    with pytest.raises(ValidationError):
        AnalyzeConfig(cluster_merge_dist=-0.01)
    AnalyzeConfig(cluster_merge_dist=0.0)  # 0.0 (disables clustering) stays valid


def test_cluster_merge_dist_default_is_pinned_to_adjudicated_value():
    """IMPORTANT (final review): the shipped cluster_merge_dist=0.012 is
    the branch's most-contested tuned deliverable -- a controller-directed
    spec-6.1 adjudication (task-2b-report.md §10, quoted verbatim in
    docs/parameter-tuning.md) that overrode a
    scaffolding gate to restore a small amount of box-level clustering
    after task 2b had retired it to 0.0. No prior test distinguished 0.012
    from 0.0 or 0.023: every other fixture in the suite either forces the
    value explicitly or uses confidence=1.0 sim detections where clustering
    is a no-op at any merge_dist, so an accidental revert during a rebase
    (this constant has already moved 0.03 -> 0.023 -> 0.0 -> 0.012 across
    this branch's history) would leave the entire suite green while
    silently dropping the measured cascade-low spec-6.1 result from 53.3%
    to 31.2% (see the combo-sweep table in docs/parameter-tuning.md). Pin
    the value directly, mirroring how test_dedup_parallel_arcs_keeps_both_at_shipped_
    crossing_floor (tests/test_extract.py) pins the arc-dedup knobs
    behaviorally against the measured 0.164 crossing floor."""
    assert AnalyzeConfig().cluster_merge_dist == pytest.approx(0.012)


def test_arc_dedup_knobs_reject_out_of_range():
    """Plan 5 task 2b: arc_dedup_overlap_frac must be a fraction in [0, 1]
    (it's compared against a temporal-overlap ratio) and arc_dedup_traj_tol
    must be >= 0 (it's a normalized-distance threshold) -- same validation
    pattern as cluster_merge_dist above."""
    with pytest.raises(ValidationError):
        AnalyzeConfig(arc_dedup_overlap_frac=-0.01)
    with pytest.raises(ValidationError):
        AnalyzeConfig(arc_dedup_overlap_frac=1.01)
    with pytest.raises(ValidationError):
        AnalyzeConfig(arc_dedup_traj_tol=-0.01)
    AnalyzeConfig(arc_dedup_overlap_frac=0.0, arc_dedup_traj_tol=0.0)  # boundary, valid
    AnalyzeConfig(arc_dedup_overlap_frac=1.0)  # boundary, valid


def test_dedup_parallel_arcs_wired_into_analyze_detections():
    """analyze_detections must run dedup_parallel_arcs AFTER extract_arcs and
    BEFORE the event tail: two arcs that trace the same flight (near-
    identical trajectory over a fully-overlapping window) must collapse to
    one before throw/catch derivation, or the duplicate mints an extra
    catch. Build a duplicate-storm-shaped detection stream directly (two
    near-identical sets of detections for one flight) with clustering
    disabled (cluster_merge_dist=0.0) so only arc-level dedup can be
    responsible for the fix -- isolates this stage from the box-clustering
    stage above it."""
    from juggletrack.sim import simulate_cascade

    r = simulate_cascade(n_throws=12, fps=30.0, seed=1)
    clean = analyze_detections(r.detections, AnalyzeConfig(cluster_merge_dist=0.0))
    clean_catches = sum(run.catches for run in clean.runs)

    # Duplicate every detection with a tiny offset (well under traj_tol),
    # at a DIFFERENT confidence so box-level clustering (disabled here
    # anyway via cluster_merge_dist=0.0) could never be the one absorbing
    # them -- only dedup_parallel_arcs's trajectory comparison can.
    dupes = [
        d.model_copy(update={"x": d.x + 0.002, "y": d.y + 0.002, "confidence": 0.3})
        for d in r.detections
    ]
    dirty = analyze_detections(
        r.detections + dupes, AnalyzeConfig(cluster_merge_dist=0.0)
    )
    dirty_catches = sum(run.catches for run in dirty.runs)
    assert dirty_catches == clean_catches, (
        "duplicate-flight arcs must be deduped before event derivation, "
        f"not inflate catches (clean={clean_catches}, dirty={dirty_catches})"
    )


def test_config_plumbs_linker_knobs():
    """AnalyzeConfig's link_max_dist/link_max_dt must actually reach extract_arcs.

    Mirrors the field failure: on closer-framed footage, sparse per-sample
    displacement can exceed the default 0.08 link_max_dist and the greedy
    linker never forms fragments, so extract_arcs finds zero arcs. Simulate
    that by downsampling a clean cascade until per-sample gaps get wide
    enough to break the default linker, and confirm widening the knobs
    through AnalyzeConfig recovers the flights.

    Empirically (pinned by this test): every-3rd-frame (~10fps) sampling is
    still recovered fully by the default knobs (6/6 arcs both configs), so
    downsampling to every 4th frame (~7.5fps, per-sample dy > 0.08) is what's
    needed to make the default linker fail outright (0 arcs) while wider
    knobs still recover all 6 throws.

    Plan 5 task 2 note: this fixture has a genuine crossing (frame 52/92,
    measured min_dist=0.008) between two real balls, which briefly worried
    clustering into this test's territory. Moot as of the strict-lower-
    confidence absorption fix (detect/cluster.py): every raw sim detection
    is confidence=1.0, so two real balls always tie and NEVER merge under
    strict inequality -- clustering is a verified no-op on this (and every
    other) clean, non-duplicate-injected sim fixture. Reverted to plain
    AnalyzeConfig() (was briefly cluster_merge_dist=0.0-pinned; see
    task-2-report.md's strict-inequality addendum).
    """
    r = simulate_cascade(n_throws=6, fps=30.0, seed=1)
    sparse = [d for d in r.detections if d.frame_idx % 4 == 0]

    sr_default = analyze_detections(sparse, AnalyzeConfig())
    sr_wide = analyze_detections(
        sparse, AnalyzeConfig(link_max_dist=0.2, link_max_dt=0.35)
    )

    assert len(sr_wide.arcs) >= 4
    assert len(sr_default.arcs) < len(sr_wide.arcs)


def test_low_gravity_framing_recovers_events():
    """Normalized gravity is a framing artifact, not a physical constant.

    Meschke's tightly-cropped ground-truth footage has true-ball ay ~= 0.177
    -- below extract_arcs's pre-fix absolute floor of g_range[0]/2 == 0.25,
    so a perfectly clean, correctly-tracked cascade shot with that framing
    gets every arc pruned and the whole run vanishes (see
    .superpowers/sdd/meschke-import-report.md). Reproduce the failure mode
    directly with the simulator instead of real footage: CascadeParams(g=0.35)
    yields ay = g/2 = 0.175, in the same dead zone.

    Sim geometry check (kept here, not assumed): flight_s = n_balls*period_s
    - dwell_s = 3*0.45 - 0.25 = 1.1s (independent of g). v0 = g*flight_s/2
    = 0.35*1.1/2 ~= 0.1925. Apex rise = v0**2/(2*g) ~= 0.1925**2/0.7 ~= 0.053.
    hand_y defaults to 0.65, so the apex sits at y ~= 0.597 -- a shallow arc
    that stays safely inside [0, 1] (asserted below), unlike a naive low-g
    scenario that might send the ball out of frame.
    """
    r = simulate_cascade(n_throws=12, fps=30.0, seed=1, params=CascadeParams(g=0.35))
    assert all(0.0 <= d.y <= 1.0 and 0.0 <= d.x <= 1.0 for d in r.detections)

    sr = analyze_detections(r.detections)
    assert len(sr.runs) == 1
    assert abs(sr.runs[0].catches - 12) <= 1


def test_events_from_arcs_hand_line_override():
    """E2 (realtime.py): `_events_from_arcs`'s `hand_line_override` lets a
    caller skip re-estimating the hand line from `arcs` and force every
    downstream derivation (throws/catches/runs/drops) onto one supplied
    value instead. RealtimeAnalyzer uses this so its EMA-smoothed hand
    line drives every derivation in a cycle, not just derive_events -- see
    pipeline/realtime.py's module docstring for the bug an unpatched split
    (EMA for catches, raw for drops/runs) caused. Three things to prove:
    (1) omitting the override is unaffected (offline parity untouched);
    (2) passing the SAME value the natural estimate would give reproduces
    the natural result exactly; (3) passing a genuinely different value
    changes the derivation (proves it's actually threaded through, not
    silently ignored)."""
    r = simulate_cascade(n_throws=12, fps=30.0, seed=1)
    arcs = extract_arcs(r.detections)
    t_last = max(d.t for d in r.detections)
    natural = estimate_hand_line(arcs)

    default = _events_from_arcs(arcs, t_last, AnalyzeConfig())
    assert default.hand_line_y == natural

    same = _events_from_arcs(arcs, t_last, AnalyzeConfig(), hand_line_override=natural)
    assert same.hand_line_y == natural
    assert [run.catches for run in same.runs] == [run.catches for run in default.runs]

    # Above the hands: every arc then ends below the line, which no witness
    # margin can excuse.
    shifted = _events_from_arcs(arcs, t_last, AnalyzeConfig(), hand_line_override=natural - 0.2)
    assert shifted.hand_line_y == pytest.approx(natural - 0.2)
    assert [run.catches for run in shifted.runs] != [run.catches for run in default.runs], (
        "a meaningfully different override must change the derivation"
    )
