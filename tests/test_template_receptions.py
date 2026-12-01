import pytest

from juggletrack.detect.template_receptions import _analysis_binding, review_candidates
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.types import Arc, Detection, Run, SessionResult


def fixture():
    a = Arc(id=4, t_start=0., t_end=1., ay=1.2, by=-1.2, cy=.5, bx=.2, cx=.3, n_points=11, rmse=0.)
    candidate = SessionResult(arcs=[a], hand_line_y=.5, runs=[
        Run(start_t=0., end_t=1., arc_ids=[4], throws=1, catches=1)])
    points = [Detection(frame_idx=i, t=t, x=a.x_at(t), y=a.y_at(t)) for i in range(11) for t in [i/10]]
    return candidate, points


def test_two_stream_candidate_preserves_source_witnesses_and_accepted_session():
    candidate, points = fixture()
    old = SessionResult()
    before = old.model_dump_json()
    report = review_candidates(old, candidate, points, points, 320, 240, 10)
    assert report["candidate_count"] == 1 and report["accepted_count"] == 0
    entry, = report["candidates"]
    assert entry["arc"]["id"] == entry["event"]["arc_id"] == 4
    assert [d["frame_idx"] for d in entry["witnesses"]["template"]["descending"]["points"]] == [6, 7, 8, 9, 10]
    assert old.model_dump_json() == before


def test_repeated_frames_partial_motion_and_existing_runs_cannot_add_a_candidate():
    candidate, points = fixture()
    for weak in ([points[0]]*6 + points[6:], points[:-4], points[3:8], []):
        report = review_candidates(SessionResult(), candidate, points, weak, 320, 240, 10)
        assert report["candidates"] == [] and report["rejected"] == {"insufficient_rise_or_fall": 1}
    before = candidate.model_dump_json()
    report = review_candidates(candidate, candidate, points, points, 320, 240, 10)
    assert report["rejected"] == {"overlaps_accepted_run": 1}
    assert report["accepted_count"] == 1 and report["candidate_count"] == 0
    assert candidate.model_dump_json() == before


def test_recorded_path_content_binding_cannot_override_explicit_digest(tmp_path):
    source = tmp_path/"video"
    source.write_bytes(b"a")
    digest = sha256_file(source)
    s = SessionResult(meta={"video_path": str(source)})
    assert _analysis_binding(s, digest) == "recorded_path_content_match"
    s.meta["detector_source_sha256"] = "b"*64
    with pytest.raises(ValueError, match="different source digest"):
        _analysis_binding(s, digest)
    s.meta["detector_source_sha256"] = digest
    assert _analysis_binding(s, digest) == "declared_source_digest_match"
