import hashlib
import json

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.practice import failed_receptions
from juggletrack.types import SessionResult
from tests.test_focal_arc_eval import inputs


@pytest.fixture()
def reception(tmp_path, monkeypatch):
    manifest, labels, analysis = inputs(tmp_path)
    video = tmp_path / "source.mp4"
    video.write_bytes(b"bound source")
    digest = hashlib.sha256(video.read_bytes()).hexdigest()
    session = SessionResult.model_validate_json(analysis.read_bytes())
    session.meta["source_sha256"] = digest
    analysis.write_text(session.model_dump_json())
    gallery, review = (json.loads(path.read_bytes()) for path in (manifest, labels))
    gallery["source_sha256"] = review["source_sha256"] = digest
    pts = []
    gallery["frames"], review["frames"] = [], []
    for i, state in enumerate([None, None, "airborne", "airborne", "airborne", "uncertain",
                               "falling", "falling"]):
        t = i * .05
        pts.append(5 + t)
        frame = dict(frame_idx=i, source_pts_s=5+t, t=t, offset_s=t-gallery["target_t"],
                     image=f"{i}.png")
        gallery["frames"].append(frame)
        center = {"x": .5, "y": session.arcs[0].y_at(t)} if state in {"airborne", "falling"} else None
        review["frames"].append(dict(**frame, state=state, center=center))
    for doc, path in ((gallery, manifest), (review, labels)):
        path.write_text(json.dumps(doc))
    monkeypatch.setattr(failed_receptions, "_source_frame_pts", lambda _: pts)
    return video, analysis, manifest, labels


def test_distinct_catch_removed_once_even_with_duplicate_windows(reception, tmp_path):
    v, a, m, r = reception
    out = tmp_path / "ledger.json"
    result = CliRunner().invoke(app, ["review-failed-receptions", *map(str, (v,a,m,r,m,r)),
                                     "--radius-px", "10", "--out", str(out)])
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_bytes())
    assert [d["status"] for d in report["decisions"]] == ["removed_after_review", "already_reviewed"]
    assert (report["automatic_catches"], report["reviewed_catches"]) == (1, 0)
    assert [e["arc_id"] for e in report["removed_catches"]] == [7]
    assert len(report["decisions"][0]["descending_witnesses"]) == 3


def test_nearby_loss_on_another_ball_keeps_original_event(reception):
    v, a, m, r = reception
    doc = json.loads(r.read_bytes())
    for f in doc["frames"]:
        if f["state"] == "airborne":
            f["center"]["x"] = .85
    r.write_text(json.dumps(doc))
    result = failed_receptions.review_failed_receptions(v, a, [(m, r)], radius_px=10)
    assert result["decisions"][0]["status"] == "no_matching_flight"
    assert result["kept_catches"] == json.loads(a.read_bytes())["catches"]


def test_review_of_retained_ball_then_separate_loss_cannot_remove_catch(reception):
    v, a, m, r = reception
    doc = json.loads(r.read_bytes())
    doc["frames"][5].update(state="held", center={"x": .5, "y": .6})
    r.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="retention"):
        failed_receptions.review_failed_receptions(v, a, [(m, r)], radius_px=10)


def test_review_checked_against_original_clock_and_video(reception, monkeypatch):
    v, a, m, r = reception
    monkeypatch.setattr(failed_receptions, "_source_frame_pts", lambda _: [5., 6.])
    with pytest.raises(ValueError, match="frame clock"):
        failed_receptions.review_failed_receptions(v, a, [(m, r)], radius_px=10)
    v.write_bytes(b"different video")
    with pytest.raises(ValueError, match="SHA-256"):
        failed_receptions.review_failed_receptions(v, a, [(m, r)], radius_px=10)
