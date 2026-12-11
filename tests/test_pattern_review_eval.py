import copy
import hashlib
import json
from unittest.mock import Mock, call

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.review import export_source_review, pattern_interval_page_data
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.types import Detection, Run
from tests.helpers import cli_words, write_test_video
from tests.test_patterns import alternating
from tests.test_source_review import known_pts


@pytest.fixture()
def artifacts(tmp_path, monkeypatch):
    times = [0, .25, 1, 1.5, 2, 3, 4, 5, 6.75, 7, 7.25, 12, 13, 13.5, 14, 14.5]
    video = tmp_path / "source.mp4"
    write_test_video(video, n_frames=len(times), fps=10, size=(80, 60))
    known_pts(monkeypatch, [t + 5 for t in times])
    gallery = tmp_path / "gallery"
    manifest = export_source_review(video, gallery, frames=(0, len(times) - 1),
                                    pattern_intervals=True)
    page = pattern_interval_page_data(manifest)
    session = alternating()
    session.meta.update(source_sha256=sha256_file(video), frames_decoded=len(times))
    session.arcs.append(session.arcs[0].model_copy(update=dict(id=10, t_start=7, t_end=7.5)))
    session.runs[0].arc_ids.append(10)
    session.runs[0].end_t = 14
    session.runs.append(Run(start_t=14, end_t=14, throws=0, catches=0, arc_ids=[]))
    analysis = tmp_path / "analysis.json"
    analysis.write_text(session.model_dump_json())

    def endpoint(idx):
        row = page["frames"][idx]
        return {k: row[k] for k in ("frame_idx", "t", "source_pts_s")}

    def interval(kind, first, last, family=None):
        return dict(kind=kind, family=family, first=endpoint(first), last=endpoint(last))

    cascade = "cascade-like"
    review = dict(schema_version=1, kind="pattern_interval_review", **page["binding"],
                  intervals=[
                      interval("pause", 0, 0),
                      interval("pattern", 2, 3, cascade),
                      interval("pattern", 4, 4, "asynchronous fountain-like"),
                      interval("pause", 5, 5),
                      interval("pattern", 6, 6, "3-ball cascade"),
                      interval("uncertain", 7, 7),
                      interval("pattern", 9, 11, cascade),
                      interval("pause", 12, 13),
                      interval("pattern", 14, 14, cascade),
                      interval("pause", 15, 15),
                  ])
    return video, gallery, analysis, session, manifest, review


def evaluate(tmp_path, artifacts, *, out=None):
    video, gallery, analysis, _, _, review = artifacts
    review_json = tmp_path / "portable.json"
    review_json.write_text(json.dumps(review))
    report = out or tmp_path / "report.json"
    result = CliRunner().invoke(app, [
        "pattern-review-eval", str(video), str(analysis), str(review_json),
        "--gallery", str(gallery), "--window-seconds", "6", "--out", str(report),
    ])
    return result, report


def test_pattern_review_scores_original_frames_and_preserves_distinct_coverage(tmp_path, artifacts):
    result, report = evaluate(tmp_path, artifacts)
    assert result.exit_code == 0, result.output
    assert "6–6 · 3-ball cascade · tracker cascade-like 1/1 · unscored family" in result.output
    assert "Pause · tracker cascade-like 1/1 · named output during pause 1" in result.output
    assert "Pause · tracker skipped window 2/2" in result.output
    assert "Unreviewed frames: 2" in result.output
    report = json.loads(report.read_bytes())
    assert report["analysis_sha256"] == sha256_file(artifacts[2])
    categories = {name: count for name, count in report["counts"].items() if count}
    assert categories == {
        "match": 2, "wrong_family": 1, "pause_named_output": 1,
        "unsupported_human_family": 1, "excluded_uncertain": 1, "excluded_unreviewed": 2,
        "occupied_undetermined": 3, "skipped_window": 2, "ambiguous_run": 1, "no_run": 2,
    }
    by_first = {i["first"]["frame_idx"]: i for i in report["intervals"]}
    assert by_first[2]["first"] == {"frame_idx": 2, "t": 1.0, "source_pts_s": 6.0}
    assert by_first[6]["family"] == "3-ball cascade"
    assert by_first[6]["segments"][0]["output_family"] == "cascade-like"
    assert by_first[9]["segments"][0]["window_index"] == 1  # internal boundary starts next slot
    assert by_first[12]["segments"][0]["run_numbers"] == [1]
    assert by_first[12]["segments"][0]["output_family"] is None
    assert by_first[14]["segments"][0]["run_numbers"] == [1, 2]
    assert by_first[15]["segments"][0]["coverage"] == "no_run"


def test_pattern_review_includes_occupied_final_endpoint_and_descriptive_family(tmp_path, artifacts):
    _, _, analysis, session, _, review = artifacts
    session.runs.pop()
    session.runs[0].end_t = 7.0
    session.runs[0].arc_ids.pop()
    for i, arc in enumerate(session.arcs):
        arc.cx = .5
        arc.bx = (-.2 if i % 2 else .2) / arc.duration()
    analysis.write_text(session.model_dump_json())
    result, report = evaluate(tmp_path, artifacts)
    assert result.exit_code == 0, result.output
    report = json.loads(report.read_bytes())
    assert report["counts"]["descriptive_only"] == 4
    assert report["counts"]["pause_no_named_output"] == 1
    by_first = {i["first"]["frame_idx"]: i for i in report["intervals"]}
    assert by_first[9]["segments"][0]["category"] == "descriptive_only"
    assert by_first[9]["segments"][0]["last_frame_idx"] == 9
    assert by_first[9]["segments"][0]["window_index"] == 0
    assert review["source_pts_offset_s"] == 5


def test_pattern_review_refuses_invalid_reviews_and_no_clobber(tmp_path, artifacts):
    video, gallery, analysis, session, manifest, review = artifacts
    original = copy.deepcopy(review)
    manifest_path = gallery / "manifest.json"
    original_manifest = manifest_path.read_bytes()
    analysis_payload = analysis.read_bytes()
    mutations = [
        ("endpoint", lambda: review["intervals"][1]["last"].update(t=1.51)),
        ("cannot overlap", lambda: review["intervals"].append(review["intervals"][0])),
        ("native frame digest", lambda: review.update(native_frames_sha256="0" * 64)),
        ("no source SHA-256", lambda: analysis.write_text(
            session.model_copy(update={"meta": {}}).model_dump_json()
        )),
        ("conflicting", lambda: analysis.write_text(session.model_copy(update={
            "meta": dict(session.meta, detector_source_sha256="1" * 64)
        }).model_dump_json())),
    ]
    for error, mutate in mutations:
        mutate()
        result, out = evaluate(tmp_path, artifacts)
        assert result.exit_code != 0 and error in cli_words(result.output), result.output
        assert not out.exists()
        review.update(copy.deepcopy(original))
        analysis.write_bytes(analysis_payload)

    # Even a consistent digest cannot substitute altered interior timing.
    manifest["frames"][8]["t"] += .01
    manifest_path.write_text(json.dumps(manifest))
    review.update(pattern_interval_page_data(manifest)["binding"])
    result, out = evaluate(tmp_path, artifacts)
    assert result.exit_code != 0 and "native source at frame 8" in cli_words(result.output), result.output
    assert not out.exists()
    manifest_path.write_bytes(original_manifest)
    review.update(original)
    result, out = evaluate(tmp_path, artifacts, out=video)
    assert result.exit_code != 0 and "overwrite an input" in cli_words(result.output), result.output
    assert sha256_file(out) == session.meta["source_sha256"]
    out = tmp_path / "already-there.json"
    out.write_text("preserve")
    result, _ = evaluate(tmp_path, artifacts, out=out)
    assert result.exit_code != 0 and "new --out file" in cli_words(result.output), result.output
    assert out.read_text() == "preserve"


def test_pattern_review_checks_saved_detector_clock(tmp_path, artifacts):
    video, _, analysis, session, _, _ = artifacts
    sidecar = analysis.with_name("detections.jsonl")
    session.meta.update(detector_source_sha256=sha256_file(video),
                        detector_detections_filename=sidecar.name)
    for time, accepted in [(3.0, True), (3.1, False)]:
        row = Detection(frame_idx=5, t=time, x=.4, y=.5)
        payload = (row.model_dump_json() + "\n").encode()
        sidecar.write_bytes(payload)
        session.meta["detector_detections_sha256"] = hashlib.sha256(payload).hexdigest()
        analysis.write_text(session.model_dump_json())
        result, report = evaluate(tmp_path, artifacts, out=tmp_path / f"report-{time}.json")
        if accepted:
            assert result.exit_code == 0, result.output
            assert json.loads(report.read_bytes())["detector_clock_stream_sha256"] == (
                session.meta["detector_detections_sha256"]
            )
        else:
            assert result.exit_code != 0 and "native clock at frame 5" in cli_words(result.output)
            assert not report.exists()


def test_pattern_review_batch_keeps_single_report_and_orders_widths(tmp_path, artifacts):
    video, gallery, analysis, _, _, review = artifacts
    review_json = tmp_path / "portable-batch.json"
    review_json.write_text(json.dumps(review))
    single_reports = []
    for width in (6, 3, 3.0000000000000004):
        out = tmp_path / f"single-{width}.json"
        result = CliRunner().invoke(app, [
            "pattern-review-eval", str(video), str(analysis), str(review_json),
            "--gallery", str(gallery), "--window-seconds", str(width), "--out", str(out),
        ])
        assert result.exit_code == 0, result.output
        single_reports.append(json.loads(out.read_bytes()))
    batch_out = tmp_path / "batch.json"
    result = CliRunner().invoke(app, [
        "pattern-review-eval", str(video), str(analysis), str(review_json),
        "--gallery", str(gallery), "--window-seconds", "6", "--window-seconds", "3",
        "--window-seconds", "3.0000000000000004", "--out", str(batch_out),
    ])
    assert result.exit_code == 0, result.output
    batch = json.loads(batch_out.read_bytes())
    assert batch == {"schema_version": 1, "kind": "pattern_review_eval_batch",
                     "reports": single_reports}
    assert [report["window_seconds"] for report in batch["reports"]] == [6.0, 3.0, 3.0000000000000004]
    assert batch["reports"][0]["analysis_sha256"] == sha256_file(analysis)
    assert "Pattern verdicts for 6s windows" in result.output
    assert "Pattern verdicts for 3s windows" in result.output
    assert "Pattern verdicts for 3.0000000000000004s windows" in result.output
    assert batch["reports"][0]["counts"] != batch["reports"][1]["counts"]


def test_pattern_review_batch_verifies_source_once(tmp_path, artifacts, monkeypatch):
    import juggletrack.eval.pattern_review as evaluator

    video, gallery, analysis, session, _, review = artifacts
    review_json = tmp_path / "portable-once.json"
    review_json.write_text(json.dumps(review))
    sidecar = analysis.with_name("detections.jsonl")
    session.meta.update(detector_source_sha256=sha256_file(video),
                        detector_detections_filename=sidecar.name)
    payload = (Detection(frame_idx=5, t=3.0, x=.4, y=.5).model_dump_json() + "\n").encode()
    sidecar.write_bytes(payload)
    session.meta["detector_detections_sha256"] = hashlib.sha256(payload).hexdigest()
    analysis.write_text(session.model_dump_json())

    checks = {}
    for name in ("_source_frame_pts", "_check_source_clock", "_check_sidecar", "sha256_file"):
        checks[name] = Mock(wraps=getattr(evaluator, name))
        monkeypatch.setattr(evaluator, name, checks[name])
    out = tmp_path / "verified-once.json"
    result = CliRunner().invoke(app, [
        "pattern-review-eval", str(video), str(analysis), str(review_json),
        "--gallery", str(gallery), "--window-seconds", "6", "--window-seconds", "3",
        "--out", str(out),
    ])
    assert result.exit_code == 0, result.output
    checks["_source_frame_pts"].assert_called_once_with(video)
    checks["_check_source_clock"].assert_called_once()
    checks["_check_sidecar"].assert_called_once()
    assert checks["sha256_file"].call_args_list == [call(video), call(video)]


def test_pattern_review_batch_rejects_bad_widths_before_analysis_read(tmp_path, artifacts, monkeypatch):
    video, gallery, analysis, _, _, review = artifacts
    review_json = tmp_path / "portable-invalid-width.json"
    review_json.write_text(json.dumps(review))

    def unexpected_read(*args, **kwargs):
        raise AssertionError("analysis read should follow width validation")

    monkeypatch.setattr("juggletrack.cli._read_analysis", unexpected_read)
    for widths, message in [(["6", "6"], "distinct"), (["0"], "finite and positive"),
                            (["nan"], "finite and positive")]:
        out = tmp_path / f"invalid-{'-'.join(widths)}.json"
        args = ["pattern-review-eval", str(video), str(analysis), str(review_json),
                "--gallery", str(gallery)]
        for width in widths:
            args += ["--window-seconds", width]
        args += ["--out", str(out)]
        result = CliRunner().invoke(app, args)
        assert result.exit_code != 0 and message in cli_words(result.output), result.output
        assert not out.exists()
