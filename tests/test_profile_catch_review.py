"""Conservative profile shortlist and source-binding safeguards."""

import json

import pytest

from juggletrack.eval import profile_catch_review as review
from juggletrack.types import Detection
from tests import test_catch_differences as helpers
from tests.test_catch_differences import flight, session, write_run

inputs = helpers.inputs


def streams():
    arc = flight()
    pts = [
        Detection(frame_idx=i, t=i / 10, x=arc.x_at(i / 10), y=arc.y_at(i / 10)) for i in range(11)
    ]
    raw = [[p.model_copy(update={"x": p.x + offset}) for p in pts] for offset in (0.0, 0.00625)]
    return arc, pts, raw


def select(accepted=None, raw_override=None, source_override=None, sessions=None):
    arc, source, raw = streams()
    return review._shortlist(
        sessions or [session(arc), session(arc.model_copy(update={"id": 9}))],
        accepted or [[], []],
        raw if raw_override is None else raw_override,
        source if source_override is None else source_override,
        320,
        240,
        6.0,
        [i / 10 for i in range(31)],
    )


def test_independently_fitted_flight_has_original_source_pts_and_is_one_candidate():
    candidates, rejected = select()
    assert len(candidates) == 1 and not rejected
    c = candidates[0]
    assert c["corroborating_counted"]
    assert not c["evidence_support"]["physical_contact_verified"]
    assert set(c["witnesses"]) == {"source", "primary", "alternate"}
    for phases in c["witnesses"].values():
        for phase in phases.values():
            assert all(p["source_pts_s"] == p["t"] for p in phase["points"])


@pytest.mark.parametrize("owner", [0, 1])
def test_same_flight_is_rejected_against_either_original_analysis(owner):
    arc, _, _ = streams()
    accepted = [[], []]
    accepted[owner] = [(arc, review.reported_catches(session(arc))[0])]
    candidates, rejected = select(accepted=accepted)
    assert not candidates and rejected["existing_reported_trajectory"] == 2


@pytest.mark.parametrize("index", [0, 1])
def test_each_original_detector_needs_four_distinct_frames_and_both_phases(index):
    _, _, raw = streams()
    raw[index] = raw[index][:3] + [raw[index][0]] * 8
    candidates, rejected = select(raw_override=raw)
    assert not candidates and rejected["insufficient_two_raw_detector_witnesses"] == 2


def test_profile_requires_separate_rise_and_fall_with_radius_extent():
    _, source, _ = streams()
    candidates, rejected = select(source_override=source[:6])
    assert not candidates and rejected["incomplete_source_rise_fall"] == 2


def test_analytic_overlap_is_direction_sensitive_and_handles_shifted_time_origin():
    a = flight()
    b = a.model_copy(update={"id": 8, "t_start": 0.1, "by": -0.96, "cy": 0.392, "cx": 0.32})
    assert review._same_flight(a, b, 320, 240, 6.4)
    assert not review._same_flight(a, b.model_copy(update={"bx": -0.2}), 320, 240, 6.4)


def test_public_entry_preserves_exact_profile_and_original_analyses(inputs, tmp_path, monkeypatch):
    video, times, points, primary, alternate = inputs
    write_run(primary, video, times, session(), points)
    write_run(
        alternate,
        video,
        times,
        session(),
        [p.model_copy(update={"x": p.x + 0.00625}) for p in points],
    )
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            dict(
                hue=7.0,
                hue_halfwidth=5.0,
                saturation_min=90.0,
                value_min=40.0,
                radius_fraction=0.025,
            )
        )
    )
    original = {p: p.read_bytes() for folder in (primary, alternate) for p in folder.iterdir()}
    supplied = []

    def proposals(frames, profiles):
        supplied.extend(profiles)
        list(frames)  # Complete the real decode span.
        return iter(points)

    monkeypatch.setattr(review, "profile_motion_proposals", proposals)
    fitted = iter([session(flight()), session(flight(9))])
    monkeypatch.setattr(review, "analyze_detections", lambda _: next(fitted))
    result = review.review_profile_catches(video, primary, alternate, profile)
    assert result["kind"] == "profile_flight_review"
    assert result["candidate_count"] == 1
    assert supplied[0].model_dump() == result["receipt"]["profile"]
    assert supplied[0].hue_halfwidth == 5.0
    assert all(p.read_bytes() == payload for p, payload in original.items())
    corrupted = json.loads((primary / "analysis.json").read_text())
    corrupted["meta"]["detector_source_sha256"] = "0" * 64
    (primary / "analysis.json").write_text(json.dumps(corrupted))
    with pytest.raises(ValueError, match="bound"):
        review.review_profile_catches(video, primary, alternate, profile)


def test_ambiguous_neighboring_report_abstains_even_on_opposite_trajectory():
    arc = flight(22, bx=-0.2)
    event = review.reported_catches(session(arc))[0]
    candidates, rejected = select(accepted=[[(arc, event)], []])
    assert not candidates and rejected["ambiguous_neighboring_report"] == 2


def test_two_compatible_cross_stream_paths_are_ambiguous():
    arc = flight()
    second = session(arc.model_copy(update={"id": 9}))
    second.arcs.append(arc.model_copy(update={"id": 10, "cx": 0.301}))
    candidates, rejected = select(sessions=[session(arc), second])
    assert not candidates and rejected["nonunique_cross_stream_path"]


def test_cloned_local_detector_centers_cannot_corroborate_shared_profile_fit():
    _, source, _ = streams()
    candidates, rejected = select(raw_override=[source, source])
    assert not candidates and rejected["same_local_observations"] == 2


def test_neighbor_checks_original_geometric_clock_too():
    from juggletrack.types import TimedCatch

    a = TimedCatch(
        arc_id=1, t=1.0, x=0.4, crossing_t=1.5, crossing_x=0.4, timing_source="ball_motion"
    )
    b = a.model_copy(update={"arc_id": 2, "t": 1.5, "crossing_t": 1.8})
    assert review._near_report(a, b)


@pytest.mark.parametrize("corruption", ["unobserved-frame-pts", "video-modified"])
def test_every_decoded_source_frame_is_verified_and_mutation_abstains(
    inputs, tmp_path, monkeypatch, corruption
):
    video, times, points, primary, alternate = inputs
    write_run(primary, video, times, session(), points)
    write_run(
        alternate,
        video,
        times,
        session(),
        [p.model_copy(update={"x": p.x + 0.00625}) for p in points],
    )
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(dict(hue=7.0, saturation_min=90.0, value_min=40.0, radius_fraction=0.025))
    )
    monkeypatch.setattr(review, "analyze_detections", lambda _: session(flight()))

    def proposals(frames, profiles):
        list(frames)
        if corruption == "video-modified":
            import os

            before = video.stat()
            os.utime(video, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))
        return iter(points)

    monkeypatch.setattr(review, "profile_motion_proposals", proposals)
    if corruption == "unobserved-frame-pts":
        changed = list(times)
        changed[20] += 0.01
        monkeypatch.setattr(review, "_source_frame_pts", lambda _: changed)
    with pytest.raises(ValueError, match="PTS|source changed"):
        review.review_profile_catches(video, primary, alternate, profile)
