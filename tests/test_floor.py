from math import sqrt

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.events.catches import derive_events, reported_catches
from juggletrack.events.drops import detect_drops
from juggletrack.pipeline.offline import run_offline, save_detections_jsonl
from juggletrack.sim import CascadeParams, scheduled_flight
from juggletrack.types import Detection, SessionResult

FLOOR_Y = 0.94


def _finish(video, ending, fps=30, *, peer_hand_y=None):
    """Toss 12 is detected through hand height; the ending is visible only on video."""
    p = CascadeParams(g=2.2, floor_y=FLOOR_Y)
    peers = p if peer_hand_y is None else p.model_copy(update={"hand_y": peer_hand_y})
    flights = [scheduled_flight(p, i, 0.5 + i * p.period_s, caught=True) for i in range(14)]
    target = flights[11]
    contact = target.t0 + target.dur

    def rethrow(dt, *, cushion=0.066, sweep=0.0):
        q = min(dt, cushion)
        x, y = target.pos(contact, p)
        x += sweep * (q / cushion) ** 2
        y += p.v0 * q * (1 - q / (2 * cushion))
        flight = min(max(0.0, dt - q), 0.8)
        return x + 0.18 * flight, y + 0.5 * p.g * flight * (flight - 0.8)

    def after_hand(t):
        dt = t - contact
        if ending == "near-floor-save":
            start_brake = 0.125
            depth = 0.926
            x, y = target.pos(contact + start_brake, p)
            vy = p.v0 + p.g * start_brake
            brake_duration = 2 * (depth - y) / vy
            if dt <= start_brake:
                return target.pos(t, p)
            q = min(dt - start_brake, brake_duration)
            lift = min(1.0, max(0.0, (dt - start_brake - brake_duration - 0.08) / 0.34))
            return x - 0.06 * q + 0.045 * lift, y + vy * q * (
                1 - q / (2 * brake_duration)
            ) - 0.26 * lift**2
        if ending == "rethrow":
            return rethrow(dt)
        impact_dt = (sqrt(p.v0**2 + 2 * p.g * (FLOOR_Y - p.hand_y)) - p.v0) / p.g
        # A soft prop stops on floor contact and remains there.
        return target.pos(contact + min(dt, impact_dt), p)

    width, height, radius = 640, 480, 8
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    dets = []
    try:
        for idx in range(round((contact + 1.15) * fps) + 1):
            t = idx / fps
            frame = np.full((height, width, 3), 165, np.uint8)
            frame[432:] = (100, 108, 118)
            for flight in flights:
                if t < flight.t0 or (flight is not target and t > flight.t0 + flight.dur):
                    continue
                past_hand = flight is target and t > contact + 1e-9
                params = p if flight is target else peers
                x, y = after_hand(t) if past_hand else flight.pos(t, params)
                color = (37, 154, 243) if flight is target else (223, 136, 46)
                if not (past_hand and ending == "obscured"):
                    cv2.circle(frame, (round(x * width), round(y * height)), radius, color, -1)
                if flight is target and ending in {"held-exchange", "low-exchange"}:
                    # A matching prop waits beside the receiving hand.
                    # The marked ball stays there as the other one falls.
                    swap = contact + (0.10 if ending == "low-exchange" else 0)
                    hx, hy = target.pos(swap, p)
                    held = (round(hx * width) + 2 * radius, round(hy * height))
                    cv2.circle(frame, held, radius, color, -1)
                    mark = held if t > swap else (round(x * width), round(y * height))
                    cv2.circle(frame, mark, 2, (250, 250, 250), -1)
                if ending == "late-low-exchange" and past_hand and t - contact >= 0.43:
                    # The original ball reappears below the higher hand crop
                    # only after the other ball has reached the floor.
                    hx, hy = target.pos(contact + 0.10, p)
                    cv2.circle(frame, (round(hx * width), round(hy * height)), radius, color, -1)
                if ending == "substitution" and past_hand and t - contact >= 0.43:
                    # A second ball fell along the same projected path.
                    # The original is visible again in the receiving hand.
                    hx, hy = target.pos(contact, p)
                    cv2.circle(frame, (round(hx * width), round(hy * height)), radius, color, -1)
                if past_hand and ending in {"quick-exchange", "near-pass", "other-shade", "flash"}:
                    # The detector stops at contact. Two visible balls separate
                    # before the one on the floor comes to rest.
                    dt = t - contact
                    hx, hy = rethrow(dt, cushion=0.086, sweep=0.025)
                    shade = color
                    if ending == "near-pass":
                        # A separate prop moves across the hand after contact.
                        hx += 0.04 - 0.58 * dt
                    elif ending == "other-shade":
                        shade = (57, 124, 230)
                    if ending != "flash" or 0.07 < dt < 0.10:
                        center = (round(hx * width), round(hy * height))
                        cv2.circle(frame, center, radius, shade, -1)
                if flight is target and ending == "two-orange" and -0.10 < t - contact <= 0:
                    # A second orange ball approaches before the blue prop
                    # covers the hand. The falling orange ball could be either.
                    other = (round(x * width) + 3 * radius, round(y * height))
                    cv2.circle(frame, other, radius, color, -1)
                if past_hand and ending in {
                    "blue-rethrow", "blue-flash", "blue-stop", "two-blue", "two-orange"
                }:
                    # The blue prop covers the orange one as it crosses the hand.
                    dt = t - contact
                    hx, hy = rethrow(min(dt, 0.06) if ending == "blue-stop" else dt)
                    blue = (202, 61, 34)
                    if ending != "blue-flash" or dt < 0.04:
                        cv2.circle(frame, (round(hx * width), round(hy * height)), radius, blue, -1)
                    if ending == "two-blue":
                        cv2.circle(frame, (round(hx * width) + 3 * radius, round(hy * height)),
                                   radius, blue, -1)
                if not past_hand:
                    dets.append(
                        Detection(
                            frame_idx=idx,
                            t=t,
                            x=x,
                            y=y,
                            w=2 * radius / width,
                            h=2 * radius / height,
                        )
                    )
            writer.write(frame)
    finally:
        writer.release()
    return dets, contact


def _target_catch(session, contact):
    catches = reported_catches(session)
    target = min(catches, key=lambda catch: abs(catch.crossing_t - contact))
    assert target.crossing_t == pytest.approx(contact, abs=0.07)
    return target


def test_check_floor_removes_one_catch_and_round_trips(tmp_path):
    video, source, out = tmp_path / "soft.mp4", tmp_path / "boxes.jsonl", tmp_path / "out"
    dets, contact = _finish(video, "soft-drop")
    baseline = run_offline(video, dets, recover_color_runs=False).session
    target = _target_catch(baseline, contact)
    assert not baseline.drops and "floor_misses" not in baseline.meta
    assert all(arc.floor_rest_t is None for arc in baseline.arcs)
    assert (
        run_offline(video, dets, check_floor_y=0.995, recover_color_runs=False).session == baseline
    )

    save_detections_jsonl(dets, source)
    result = CliRunner().invoke(
        app,
        [
            "analyze",
            str(video),
            "--detections",
            str(source),
            "--check-floor-y",
            str(FLOOR_Y),
            "--no-overlay",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "1 missed drop" in result.stderr
    saved = SessionResult.model_validate_json((out / "analysis.json").read_bytes())
    assert saved.meta["floor_misses"] == 1
    assert saved.meta["floor_y"] == FLOOR_Y
    assert len(saved.runs) == len(baseline.runs) == 1
    before, after = baseline.runs[0], saved.runs[0]
    assert after.catches == before.catches - 1 and after.throws == before.throws
    assert after.arc_ids == before.arc_ids
    assert after.event_rules == 4
    arc = next(arc for arc in saved.arcs if arc.id == target.arc_id)
    impact_proof = arc.floor_rest_t
    assert impact_proof is not None and impact_proof > arc.t_end
    assert reported_catches(saved) == [
        catch for catch in reported_catches(baseline) if catch != target
    ]
    assert (
        derive_events(saved.arcs, saved.hand_line_y, rules=4)[0]
        == derive_events(baseline.arcs, baseline.hand_line_y, rules=before.event_rules)[0]
    )
    assert len(saved.drops) == 1 and saved.drops[0].arc_id == target.arc_id
    assert detect_drops(saved.arcs, saved.runs, saved.hand_line_y) == (saved.drops, saved.runs)


@pytest.mark.parametrize("fps", [24, 30, 60])
def test_floor_check_watches_a_toss_above_the_other_hands(tmp_path, fps):
    video = tmp_path / "high.mp4"
    dets, contact = _finish(video, "soft-drop", fps, peer_hand_y=0.78)
    baseline = run_offline(video, dets, recover_color_runs=False).session
    target = min(reported_catches(baseline), key=lambda c: abs(c.crossing_t - contact))
    assert target.crossing_t > contact
    assert not baseline.drops

    checked = run_offline(video, dets, check_floor_y=FLOOR_Y, recover_color_runs=False).session
    drop, = checked.drops
    assert drop.arc_id == target.arc_id
    assert drop.t == pytest.approx(target.crossing_t)
    arc = next(a for a in checked.arcs if a.id == target.arc_id)
    assert arc.floor_rest_t > drop.t
    assert reported_catches(checked) == [c for c in reported_catches(baseline) if c != target]


@pytest.mark.parametrize(
    "ending",
    [
        "near-floor-save", "rethrow", "quick-exchange", "held-exchange",
        "low-exchange", "late-low-exchange", "blue-rethrow",
    ],
)
def test_high_toss_requires_an_uninterrupted_descent(tmp_path, ending):
    video = tmp_path / "high.mp4"
    dets, _ = _finish(video, ending, peer_hand_y=0.78)
    baseline = run_offline(video, dets, recover_color_runs=False).session
    assert run_offline(
        video, dets, check_floor_y=FLOOR_Y, recover_color_runs=False,
    ).session == baseline


@pytest.mark.parametrize(
    "ending", ["near-floor-save", "rethrow", "obscured", "substitution", "quick-exchange"]
)
def test_check_floor_preserves_a_catch_without_verified_floor_rest(tmp_path, ending):
    video = tmp_path / f"{ending}.mp4"
    dets, contact = _finish(video, ending)
    baseline = run_offline(video, dets, recover_color_runs=False).session
    _target_catch(baseline, contact)
    checked = run_offline(video, dets, check_floor_y=FLOOR_Y, recover_color_runs=False).session
    assert checked == baseline


@pytest.mark.parametrize("ending", ["near-pass", "other-shade", "flash"])
def test_other_motion_at_the_hand_does_not_hide_the_loss(tmp_path, ending):
    video = tmp_path / "nearby.mp4"
    dets, contact = _finish(video, ending)
    baseline = run_offline(video, dets, recover_color_runs=False).session
    target = _target_catch(baseline, contact)
    checked = run_offline(video, dets, check_floor_y=FLOOR_Y, recover_color_runs=False).session
    assert [drop.arc_id for drop in checked.drops] == [target.arc_id]
    assert reported_catches(checked) == [c for c in reported_catches(baseline) if c != target]


@pytest.mark.parametrize("fps", [30, 60])
def test_floor_check_follows_a_loss_behind_a_different_rethrow(tmp_path, fps):
    video = tmp_path / "covered.mp4"
    dets, contact = _finish(video, "blue-rethrow", fps)
    baseline = run_offline(video, dets, recover_color_runs=False).session
    target = _target_catch(baseline, contact)
    checked = run_offline(video, dets, check_floor_y=FLOOR_Y, recover_color_runs=False).session
    assert [drop.arc_id for drop in checked.drops] == [target.arc_id]
    assert reported_catches(checked) == [c for c in reported_catches(baseline) if c != target]
    assert [a.model_copy(update={"floor_rest_t": None}) for a in checked.arcs] == baseline.arcs


@pytest.mark.parametrize("ending", ["blue-flash", "blue-stop", "two-blue", "two-orange"])
def test_floor_check_needs_one_visible_rethrow_to_resolve_an_overlap(tmp_path, ending):
    video = tmp_path / "uncertain.mp4"
    dets, contact = _finish(video, ending)
    baseline = run_offline(video, dets, recover_color_runs=False).session
    _target_catch(baseline, contact)
    checked = run_offline(video, dets, check_floor_y=FLOOR_Y, recover_color_runs=False).session
    assert checked == baseline


def test_floor_check_rejects_competing_boxes_at_the_covered_center(tmp_path):
    from juggletrack.analyze import AnalyzeConfig
    from juggletrack.pipeline.floor import check_floor

    video = tmp_path / "boxes.mp4"
    dets, contact = _finish(video, "blue-rethrow")
    original = run_offline(video, dets, recover_color_runs=False).session
    target = _target_catch(original, contact)
    arc = next(a for a in original.arcs if a.id == target.arc_id)
    # The first covered frame has two proposals near the predicted center.
    # Both have moved away from the last clear observation.
    k = int(contact * 30) + 1
    t = k / 30
    extras = [
        Detection(frame_idx=k, t=t, x=arc.x_at(t) + dx, y=arc.y_at(t),
                  w=16 / 640, h=16 / 480)
        for dx in (-0.016, 0.016)
    ]
    assert check_floor(video, dets + extras, original, FLOOR_Y, AnalyzeConfig()) == original
    # Without confidence they do not compete.
    faint = [d.model_copy(update={"confidence": 0.0}) for d in extras]
    checked = check_floor(video, dets + faint, original, FLOOR_Y, AnalyzeConfig())
    assert checked == check_floor(video, dets, original, FLOOR_Y, AnalyzeConfig()) != original


def test_floor_check_rejects_unrelated_clock(tmp_path):
    video = tmp_path / "late.mp4"
    dets, _ = _finish(video, "soft-drop")
    for d in dets:
        d.t += 0.01
    assert (
        run_offline(video, dets, check_floor_y=FLOOR_Y).session == run_offline(video, dets).session
    )


@pytest.mark.parametrize("floor", [0, 1, float("nan")])
def test_invalid_floor_level_is_rejected_before_decode(tmp_path, floor):
    with pytest.raises(ValueError, match="floor level"):
        run_offline(tmp_path / "missing.mp4", [], check_floor_y=floor)


def test_one_ground_contact_cannot_resolve_two_fits(tmp_path):
    from juggletrack.analyze import AnalyzeConfig
    from juggletrack.pipeline.floor import check_floor

    video = tmp_path / "ambiguous.mp4"
    dets, contact = _finish(video, "soft-drop")
    original = run_offline(video, dets, recover_color_runs=False).session
    target = _target_catch(original, contact)
    arc = next(a for a in original.arcs if a.id == target.arc_id)
    (run,) = original.runs
    other = arc.model_copy(update={"id": max(a.id for a in original.arcs) + 1})
    both = run.model_copy(
        update={
            "arc_ids": [*run.arc_ids, other.id],
            "catches": run.catches + 1,
            "throws": run.throws + 1,
        }
    )
    ambiguous = original.model_copy(
        update={
            "arcs": [*original.arcs, other],
            "runs": [both],
            "catches": None,
        }
    )
    assert check_floor(video, dets, ambiguous, FLOOR_Y, AnalyzeConfig()) == ambiguous


def _with_a_counted_miss(
    session, arc, contact, *, earlier=0.0, beside=0.0, fall_beside=0.0, landing=None, ahead=0
):
    """Add a flight beside ``arc`` whose ball the boxes have already shown falling past the hand.

    That ball can fall ``ahead`` frames before the ball of ``arc``.
    """
    k = int(contact * 30) + 5
    y = arc.y_at(k / 30)
    if landing:
        # The last box comes as the ball reaches this floor, and reads a little high.
        k = next(k for k in range(k, k + 30) if arc.y_at(k / 30) >= landing - 16 / 480)
        y = landing - 18 / 480
    t = k / 30
    earlier += ahead / 30
    other = arc.model_copy(
        update={
            "id": max(a.id for a in session.arcs) + 1,
            "t_start": arc.t_start - earlier,
            "t_end": arc.t_end - earlier,
            "cx": arc.cx + beside,
            "missed_fall_t": (k - ahead) / 30,
            "missed_fall_x": arc.x_at(t) + fall_beside,
            "missed_fall_y": y,
        }
    )
    (run,) = session.runs
    run = run.model_copy(update={"arc_ids": [*run.arc_ids, other.id], "throws": run.throws + 1})
    arcs = [*session.arcs, other]
    drops, runs = detect_drops(arcs, [run], session.hand_line_y)
    assert [d.arc_id for d in drops] == [other.id]
    return session.model_copy(update={"arcs": arcs, "runs": runs, "drops": drops, "catches": None})


@pytest.mark.parametrize(
    "neighbor",
    [
        pytest.param({}, id="second fit of the ball"),
        pytest.param({"earlier": 0.04, "beside": 0.05}, id="ball caught just before"),
        # A slightly higher level, so that no frame falls on the edge of the floor zone.
        pytest.param({"landing": FLOOR_Y - 3 / 480}, id="last seen on landing"),
    ],
)
def test_a_fall_that_already_counts_is_not_a_second_drop(tmp_path, neighbor):
    from juggletrack.analyze import AnalyzeConfig
    from juggletrack.pipeline.floor import check_floor

    video = tmp_path / "counted.mp4"
    dets, contact = _finish(video, "soft-drop")
    original = run_offline(video, dets, recover_color_runs=False).session
    target = _target_catch(original, contact)
    arc = next(a for a in original.arcs if a.id == target.arc_id)
    counted = _with_a_counted_miss(original, arc, contact, **neighbor)
    floor = neighbor.get("landing", FLOOR_Y)
    assert check_floor(video, dets, counted, floor, AnalyzeConfig()) == counted


@pytest.mark.parametrize(
    "neighbor",
    [
        # The balls fall 26 pixels apart. Their radius is 8 pixels.
        pytest.param({"beside": 0.05, "fall_beside": 0.04}, id="at the same moment"),
        pytest.param({"ahead": 2}, id="one behind the other"),
    ],
)
def test_two_balls_that_are_both_lost_are_two_drops(tmp_path, neighbor):
    from juggletrack.analyze import AnalyzeConfig
    from juggletrack.pipeline.floor import check_floor

    video = tmp_path / "both.mp4"
    dets, contact = _finish(video, "soft-drop")
    original = run_offline(video, dets, recover_color_runs=False).session
    target = _target_catch(original, contact)
    arc = next(a for a in original.arcs if a.id == target.arc_id)
    counted = _with_a_counted_miss(original, arc, contact, **neighbor)
    checked = check_floor(video, dets, counted, FLOOR_Y, AnalyzeConfig())
    assert {d.arc_id for d in checked.drops} == {arc.id, counted.drops[0].arc_id}


def test_a_marked_flight_outside_every_run_hides_no_loss(tmp_path):
    from juggletrack.analyze import AnalyzeConfig
    from juggletrack.pipeline.floor import check_floor

    video = tmp_path / "outside.mp4"
    dets, contact = _finish(video, "soft-drop")
    original = run_offline(video, dets, recover_color_runs=False).session
    target = _target_catch(original, contact)
    arc = next(a for a in original.arcs if a.id == target.arc_id)
    arcs = _with_a_counted_miss(original, arc, contact).arcs
    uncounted = original.model_copy(update={"arcs": arcs})
    checked = check_floor(video, dets, uncounted, FLOOR_Y, AnalyzeConfig())
    assert [d.arc_id for d in checked.drops] == [arc.id]


def test_manual_end_before_floor_rest_cannot_reclassify_the_landing(tmp_path):
    video = tmp_path / "manual-floor.mp4"
    dets, contact = _finish(video, "soft-drop")
    full = run_offline(video, dets, check_floor_y=FLOOR_Y,
                       recover_color_runs=False).session
    assert full.meta["floor_misses"] == 1
    assert len(full.drops) == 1

    # The visible ground rest occurs after this exclusive manual end. The raw
    # trailing frames must not supply the proof that changes this catch to a drop.
    selected = run_offline(video, dets, check_floor_y=FLOOR_Y,
                           recover_color_runs=False, to_s=contact + 0.30).session
    assert "floor_misses" not in selected.meta
    assert not selected.drops
    assert _target_catch(selected, contact)
