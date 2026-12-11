import hashlib
import json
import os

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.types import Detection
from juggletrack.video.reader import VideoReader
from tests.helpers import write_test_video


@pytest.fixture
def review_inputs(tmp_path):
    video = tmp_path / "practice.mp4"
    centers = write_test_video(video, n_frames=4, size=(160, 96))
    with VideoReader(video) as reader:
        frames = [{"frame_idx": i, "t": t,
                   "centers": [{"x": centers[i][0], "y": centers[i][1], "state": "airborne"}]}
                  for i, t, _ in reader.frames()]
    review = tmp_path / "review.json"
    review.write_text(json.dumps({
        "schema_version": 1, "review_method": "synthetic",
        "source_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
        "width": 160, "height": 96, "frames": [frames[0], frames[3]],
    }))
    dets = tmp_path / "detections.jsonl"
    save_detections_jsonl([Detection(frame_idx=0, t=0, x=centers[0][0], y=centers[0][1]),
                           Detection(frame_idx=1, t=frames[1]["t"], x=.1, y=.9)], dets)
    return video, dets, review


def run(inputs, out):
    return CliRunner().invoke(app, ["reviewed-detection-eval", *map(str, inputs),
                                    "--tolerance-px", "5", "--out", str(out)])


def test_scored_recording_can_be_reproduced_without_detector(review_inputs, tmp_path):
    out = tmp_path / "reports" / "scored.json"
    result = run(review_inputs, out)
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    assert report["review_method"] == "synthetic"
    assert (report["tp"], report["fp"], report["fn"]) == (1, 0, 1)
    assert "No confirmed empty frames to assess false positives per frame." in result.output
    assert report["states"]["airborne"]["recall"] == .5
    for path, key in zip(review_inputs, ("source_sha256", "detections_sha256", "labels_sha256")):
        assert report[key] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(report["implementation_sha256"]) == 64


def test_cli_reports_confirmed_empty_false_positive_rate(review_inputs, tmp_path):
    _, _, labels = review_inputs
    doc = json.loads(labels.read_text())
    for frame in doc["frames"]:
        frame["centers"] = []
    labels.write_text(json.dumps(doc))
    out = tmp_path / "report.json"

    result = run(review_inputs, out)

    assert result.exit_code == 0, result.output
    assert "False detections on 1/2 confirmed empty frames (1 total, 0.5 per frame)." in result.output
    assert json.loads(out.read_text())["confirmed_empty_frames"]["false_positives"] == 1


def test_confirmed_empty_frame_summary_excludes_partial_ambiguous_and_positive():
    from juggletrack.eval.reviewed_centers import ReviewedCenters, evaluate_reviewed_centers

    labels = ReviewedCenters.model_validate({
        "schema_version": 1, "review_method": "synthetic", "source_sha256": "a" * 64,
        "width": 100, "height": 100,
        "frames": [
            {"frame_idx": 0, "t": 0.0, "centers": []},
            {"frame_idx": 1, "t": 0.1, "centers": []},
            {"frame_idx": 2, "t": 0.2, "exhaustive": False, "centers": []},
            {"frame_idx": 3, "t": 0.3, "centers": [
                {"x": 0.5, "y": 0.5, "state": "ambiguous"},
            ]},
            {"frame_idx": 4, "t": 0.4, "centers": [
                {"x": 0.2, "y": 0.2, "state": "airborne"},
            ]},
        ],
    })
    predictions = [
        Detection(frame_idx=0, t=0.0, x=0.1, y=0.1),
        Detection(frame_idx=0, t=0.0, x=0.9, y=0.9),
        Detection(frame_idx=2, t=0.2, x=0.8, y=0.8),  # partial empty is not a negative
        Detection(frame_idx=3, t=0.3, x=0.5, y=0.5),  # absorbed by ambiguous center
        Detection(frame_idx=3, t=0.3, x=0.9, y=0.9),  # unmatched but not judged
        Detection(frame_idx=4, t=0.4, x=0.2, y=0.2),
    ]

    report = evaluate_reviewed_centers(predictions, labels, tolerance_px=2)

    assert report["confirmed_empty_frames"] == {
        "n_frames": 2,
        "frames_with_predictions": 1,
        "false_positives": 2,
        "false_positives_per_frame": 1.0,
    }
    assert report["exhaustive_frames"]["fp"] == 3
    assert report["n_unjudged_predictions"] == 1


def test_confirmed_empty_frame_summary_has_null_rate_without_eligible_frames():
    from juggletrack.eval.reviewed_centers import ReviewedCenters, evaluate_reviewed_centers

    labels = ReviewedCenters.model_validate({
        "schema_version": 1, "review_method": "synthetic", "source_sha256": "a" * 64,
        "width": 100, "height": 100,
        "frames": [
            {"frame_idx": 0, "t": 0.0, "exhaustive": False, "centers": []},
            {"frame_idx": 1, "t": 0.1, "centers": [
                {"x": 0.5, "y": 0.5, "state": "ambiguous"},
            ]},
            {"frame_idx": 2, "t": 0.2, "centers": [
                {"x": 0.2, "y": 0.2, "state": "held"},
            ]},
        ],
    })

    report = evaluate_reviewed_centers([], labels, tolerance_px=2)

    assert report["confirmed_empty_frames"] == {
        "n_frames": 0,
        "frames_with_predictions": 0,
        "false_positives": 0,
        "false_positives_per_frame": None,
    }


@pytest.mark.parametrize("invalid", ["source", "dimensions", "pts_on_missed_frame",
                                     "missing_frame", "detection_beyond_end", "output_alias"])
def test_source_and_clock_checked_before_output(review_inputs, tmp_path, invalid):
    _, dets, labels = review_inputs
    out = tmp_path / "report.json"
    doc = json.loads(labels.read_text())
    if invalid == "source":
        doc["source_sha256"] = "b" * 64
    elif invalid == "dimensions":
        doc["height"], doc["width"] = doc["width"], doc["height"]
    elif invalid == "pts_on_missed_frame":
        doc["frames"][-1]["t"] += .02
    elif invalid == "missing_frame":
        doc["frames"][-1]["frame_idx"] = 9
    elif invalid == "detection_beyond_end":
        save_detections_jsonl([Detection(frame_idx=4, t=.2, x=.1, y=.2)], dets)
    elif invalid == "output_alias":
        os.link(labels, out)
    labels.write_text(json.dumps(doc))
    before = [p.read_bytes() for p in review_inputs]
    result = run(review_inputs, out)
    assert result.exit_code == 2, result.output
    assert [p.read_bytes() for p in review_inputs] == before
    assert out.exists() == (invalid == "output_alias")


def test_reports_oversized_box_at_correct_center_through_cli(review_inputs, tmp_path):
    _, detections, labels = review_inputs
    doc = json.loads(labels.read_bytes())
    ball = doc["frames"][0]["centers"][0]
    x, y = ball["x"], ball["y"]
    ball.update(state="visible", visible_box={
        "left": x - .025, "top": y - .025, "right": x + .025, "bottom": y + .025,
    })
    labels.write_text(json.dumps(doc))
    save_detections_jsonl([Detection(frame_idx=0, t=0, x=x, y=y, w=.20, h=.20)], detections)
    out = tmp_path/"report.json"
    result = run(review_inputs, out)
    assert result.exit_code == 0, result.output
    assert "Definite centers matched 1/2" in result.output
    assert "labeled area 1/1" in result.output
    report = json.loads(out.read_bytes())
    assert report["box_localization"]["targets"][0]["area_ratio"] == pytest.approx(16)


@pytest.mark.parametrize("binding", ["matching", "wrong_source", "stale", "old_report"])
def test_saved_detector_source_binding_checked(review_inputs, tmp_path, binding):
    video, detections, _ = review_inputs
    meta = dict(detector_binding_version=1, detector_detections_filename=detections.name,
                detector_detections_sha256=hashlib.sha256(detections.read_bytes()).hexdigest(),
                detector_source_sha256=hashlib.sha256(video.read_bytes()).hexdigest())
    if binding == "wrong_source":
        meta["detector_source_sha256"] = "f" * 64
    elif binding == "stale":
        meta.update(detector_detections_sha256="a" * 64, detector_source_sha256="f" * 64)
    elif binding == "old_report":
        meta = {"video_path": "different.mp4"}
    detections.with_name("analysis.json").write_text(json.dumps({"meta": meta}))
    out = tmp_path / "report.json"
    result = run(review_inputs, out)
    assert result.exit_code == (2 if binding == "wrong_source" else 0), result.output
    assert out.exists() == (binding != "wrong_source")
    if binding == "wrong_source":
        assert "source SHA-256 disagrees" in " ".join(result.output.split())
    else:
        status = json.loads(out.read_bytes())["detector_source_binding"]
        assert status == ("verified_detector_source" if binding == "matching" else "unbound")


def test_report_hashes_the_input_snapshots_scored(review_inputs, tmp_path, monkeypatch):
    from juggletrack.eval import reviewed_centers

    _, detections, labels = review_inputs
    labels_digest = hashlib.sha256(labels.read_bytes()).hexdigest()
    detections_digest = hashlib.sha256(detections.read_bytes()).hexdigest()
    evaluate = reviewed_centers.evaluate_reviewed_centers

    def replace_inputs(*args, **kwargs):
        labels.write_text("{}")
        detections.write_text("")
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(reviewed_centers, "evaluate_reviewed_centers", replace_inputs)
    out = tmp_path / "report.json"
    result = run(review_inputs, out)
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_bytes())
    assert report["labels_sha256"] == labels_digest
    assert report["detections_sha256"] == detections_digest
    assert (report["tp"], report["fp"], report["fn"]) == (1, 0, 1)


@pytest.mark.parametrize("past_end", [False, True])
@pytest.mark.parametrize("review_tail", [False, True])
def test_underreported_header_uses_decoded_bounds(
    review_inputs, tmp_path, monkeypatch, past_end, review_tail,
):
    video, detections, labels = review_inputs
    original_init = VideoReader.__init__

    def underreported_init(self, path):
        original_init(self, path)
        if str(path) == str(video):
            self.info.frame_count = 3  # Four frames really decode.

    monkeypatch.setattr(VideoReader, "__init__", underreported_init)
    doc = json.loads(labels.read_text())
    if not review_tail:
        doc["frames"] = doc["frames"][:1]
        labels.write_text(json.dumps(doc))
    final = json.loads(labels.read_text())["frames"][-1]
    idx = 4 if past_end else 3
    save_detections_jsonl([Detection(frame_idx=idx, t=.1, x=.5, y=.5)], detections)
    out = tmp_path / "report.json"
    result = run(review_inputs, out)
    assert result.exit_code == (2 if past_end else 0), result.output
    assert out.exists() == (not past_end)
    if past_end:
        assert "frame 4" in " ".join(result.output.split())
    else:
        report = json.loads(out.read_text())
        assert report["n_reviewed_frames"] == len(doc["frames"])
        assert final["frame_idx"] == (3 if review_tail else 0)


@pytest.mark.parametrize("alias", ["direct", "hardlink", "symlink"])
def test_report_preserves_detector_sidecar(review_inputs, tmp_path, alias):
    _, detections, _ = review_inputs
    sidecar = detections.with_name("analysis.json")
    original = '{"meta": {}}'
    sidecar.write_text(original)
    out = sidecar if alias == "direct" else tmp_path / "out.json"
    if alias == "hardlink":
        os.link(sidecar, out)
    elif alias == "symlink":
        out.symlink_to(sidecar)
    result = run(review_inputs, out)
    assert result.exit_code == 2, result.output
    assert sidecar.read_text() == original
