import json
import os
import re
from itertools import groupby
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.sim import CascadeParams, simulate_cascade
from juggletrack.types import ColorRecoveredRun, Detection, DropEvent, SessionResult
from juggletrack.video.reader import VideoReader
from tests.helpers import write_test_video
from tests.test_live_run_records import HAND, _flight

runner = CliRunner()

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def plain(output: str) -> str:
    """Rich splits a styled option token, so "--model" is absent from coloured bytes."""
    return _ANSI.sub("", output)


@pytest.fixture()
def workspace(tmp_path):
    sim = simulate_cascade(n_throws=12, fps=30.0, seed=1)
    n_frames = max(d.frame_idx for d in sim.detections) + 1
    video = tmp_path / "cascade.mp4"
    write_test_video(video, n_frames=n_frames, fps=30.0)
    dets = tmp_path / "dets.jsonl"
    save_detections_jsonl(sim.detections, dets)
    return sim, video, dets, tmp_path


@pytest.fixture()
def workspace_with_junk(tmp_path):
    """Same as `workspace`, plus a persistent background false positive (see
    tests/test_autolabel.py's `_persistent_junk_cascade`) parked at (0.91,
    0.71) for the whole video, AND a junk-only idle tail well past the run
    (activity windows exclude near-run frames from negative mining, so the
    lead-in junk alone no longer yields candidates -- the idle tail is what
    `--negatives` mines).
    """
    sim = simulate_cascade(n_throws=12, fps=30.0, seed=1)
    real = list(sim.detections)
    fps = 30.0
    run_frames = max(d.frame_idx for d in real) + 1
    # idle tail: junk continues 2s after the run ends, for 30 frames
    tail_start = run_frames + int(2.0 * fps)
    n_frames = tail_start + 30
    rng = np.random.default_rng(11)
    junk = []
    for i in list(range(run_frames)) + list(range(tail_start, n_frames)):
        t = i / fps
        for _ in range(2):
            x = 0.91 + float(rng.uniform(-0.005, 0.005))
            y = 0.71 + float(rng.uniform(-0.005, 0.005))
            junk.append(Detection(frame_idx=i, t=t, x=x, y=y))
    video = tmp_path / "cascade.mp4"
    write_test_video(video, n_frames=n_frames, fps=fps)
    dets = tmp_path / "dets.jsonl"
    save_detections_jsonl(real + junk, dets)
    return sim, video, dets, tmp_path


def test_analyze_with_saved_detections(workspace):
    from juggletrack.cli import app

    sim, video, dets, tmp = workspace
    out = tmp / "out"
    result = runner.invoke(app, [
        "analyze", str(video), "--out", str(out), "--detections", str(dets),
        "--link-max-dist", "0.2",
    ])
    assert result.exit_code == 0, result.output
    sr = SessionResult.model_validate(json.loads((out / "analysis.json").read_text()))
    assert sr.runs and sr.runs[0].catches == 12
    assert (out / "overlay.mp4").exists()
    assert "catches" in result.output


@pytest.mark.parametrize("replay", [False, True])
def test_analyze_warns_when_stride_exceeds_link_limit(workspace, monkeypatch, replay):
    from juggletrack.cli import app

    sim, video, dets, tmp = workspace
    _replay_as_yolo(monkeypatch, sim.detections)
    source = ["--detections", str(dets)] if replay else ["--model", "x.pt"]
    result = runner.invoke(app, [
        "analyze", str(video), *source, "--no-overlay", "--out", str(tmp / "stride6"),
        "--stride", "6",
    ])
    assert result.exit_code == 0, result.output
    assert "--stride 1" in result.stderr
    assert "0.18" in result.stderr and "0.200" in result.stderr
    assert "--from-s" in result.stderr and "--to-s" in result.stderr
    assert "--out retry" in result.stderr


@pytest.mark.parametrize("stride", [1, 3])
def test_analyze_dense_sampling_does_not_warn(workspace, monkeypatch, stride):
    from juggletrack.cli import app

    sim, video, _, tmp = workspace
    _replay_as_yolo(monkeypatch, sim.detections)
    result = runner.invoke(app, [
        "analyze", str(video), "--model", "x.pt", "--no-overlay", "--out", str(tmp / f"stride{stride}"),
        "--stride", str(stride),
    ])
    assert result.exit_code == 0, result.output
    assert "warning: --stride" not in result.stderr


def test_zero_catches_after_skipping_frames_suggests_retry(workspace):
    from juggletrack.cli import app

    _, video, dets, tmp = workspace
    save_detections_jsonl([], dets)
    result = runner.invoke(app, [
        "analyze", str(video), "--detections", str(dets), "--no-overlay",
        "--stride", "2", "--out", str(tmp / "out"),
    ])
    assert result.exit_code == 0, result.output
    assert "no catches" in result.stderr and "--stride 1" in result.stderr
    assert "--from-s" in result.stderr and "--to-s" in result.stderr
    assert "--out retry" in result.stderr
    assert "Omit --detections" in result.stderr and "--save-intermediates" in result.stderr
    assert "nominal gap" not in result.stderr


def test_stride_can_break_static_filter_before_linking(workspace):
    from juggletrack.cli import app

    _, video, dets, tmp = workspace
    result = runner.invoke(app, [
        "analyze", str(video), "--detections", str(dets), "--no-overlay",
        "--stride", "5", "--out", str(tmp / "out"),
    ])
    assert result.exit_code == 0, result.output
    assert "background filter" in result.stderr
    assert "link across frames" not in result.stderr


def _replay_as_yolo(monkeypatch, dets):
    monkeypatch.setattr(
        "juggletrack.detect.yolo.YOLODetector",
        lambda model_path, **kwargs: FakeDetector(dets),
    )


def _overlay_frames(out_dir):
    with VideoReader(out_dir / "overlay.mp4") as reader:
        return [frame for _, _, frame in reader.frames()]


def test_analyze_overlay_draws_the_detections_it_analysed(workspace, monkeypatch):
    from juggletrack.cli import app

    sim, video, _, tmp = workspace
    _replay_as_yolo(monkeypatch, sim.detections)
    for dots in ("all", "none"):
        result = runner.invoke(app, [
            "analyze", str(video), "--model", "x.pt", "--out", str(tmp / dots), "--dots", dots,
        ])
        assert result.exit_code == 0, result.output
    with_dots, without_dots = _overlay_frames(tmp / "all"), _overlay_frames(tmp / "none")
    assert any(not np.array_equal(a, b) for a, b in zip(with_dots, without_dots))


def test_analyze_overlay_ignores_stale_detections_in_out_dir(workspace, monkeypatch):
    from juggletrack.cli import app

    sim, video, _, tmp = workspace
    _replay_as_yolo(monkeypatch, sim.detections)
    stale = tmp / "stale"
    stale.mkdir()
    save_detections_jsonl(
        [Detection(frame_idx=i, t=i / 30.0, x=0.02, y=0.02) for i in range(5)],
        stale / "detections.jsonl",
    )
    for out in (stale, tmp / "clean"):
        result = runner.invoke(app, [
            "analyze", str(video), "--model", "x.pt", "--out", str(out), "--dots", "all",
        ])
        assert result.exit_code == 0, result.output
    stale_frames, clean_frames = _overlay_frames(stale), _overlay_frames(tmp / "clean")
    assert all(np.array_equal(a, b) for a, b in zip(stale_frames, clean_frames))


def test_analyze_replay_without_overlay_decodes_no_frames(workspace, monkeypatch):
    from juggletrack.cli import app

    _, video, dets, tmp = workspace

    def no_decoding(self):
        raise AssertionError("a frame was decoded")

    monkeypatch.setattr(VideoReader, "frames", no_decoding)
    out = tmp / "replay"
    result = runner.invoke(app, [
        "analyze", str(video), "--out", str(out), "--detections", str(dets), "--no-overlay",
    ])
    assert result.exit_code == 0, result.output
    sr = SessionResult.model_validate_json((out / "analysis.json").read_text())
    assert [r.catches for r in sr.runs] == [12]


def flat(output: str) -> str:
    return " ".join(plain(output).replace("│", " ").split())


@pytest.mark.parametrize("command", ["analyze", "live"])
@pytest.mark.parametrize("past_end", [False, True])
def test_replay_verifies_frames_past_an_underreported_header(
    tmp_path, monkeypatch, command, past_end,
):
    from juggletrack.cli import app

    video = tmp_path / "short.mp4"
    write_test_video(video, n_frames=5, fps=30.0)
    original_init = VideoReader.__init__
    original_frames = VideoReader.frames
    validation_passes = []

    def underreported_init(self, path):
        original_init(self, path)
        if Path(path) == video:
            self.info.frame_count = 4

    monkeypatch.setattr(VideoReader, "__init__", underreported_init)

    def counted_frames(self):
        if Path(self.info.path) == video:
            validation_passes.append(self.info.path)
        yield from original_frames(self)

    monkeypatch.setattr(VideoReader, "frames", counted_frames)
    idx = 5 if past_end else 4
    dets = tmp_path / "dets.jsonl"
    save_detections_jsonl([Detection(frame_idx=idx, t=idx / 30, x=.5, y=.5)], dets)
    out = tmp_path / "out"
    args = [command, str(video), "--detections", str(dets), "--out", str(out)]
    args.append("--no-display" if command == "live" else "--no-overlay")
    result = runner.invoke(app, args)
    assert result.exit_code == (2 if past_end else 0), result.output
    if command == "analyze":
        assert len(validation_passes) == 1
    if past_end:
        assert "frame 5" in flat(result.output)
        assert "5 frames" in flat(result.output)
        assert not out.exists()
    else:
        report = "live_session.json" if command == "live" else "analysis.json"
        assert (out / report).exists()
        if command == "analyze":
            meta = json.loads((out / report).read_text())["meta"]
            assert meta["frames_decoded"] == 5
            assert meta["decoded_last_t"] == pytest.approx(4 / 30.)


@pytest.mark.parametrize("command", ["analyze", "live", "label", "coverage"])
def test_detections_past_the_end_of_the_video_are_rejected(workspace, command):
    from juggletrack.cli import app

    sim, video, _, tmp = workspace
    longer = tmp / "longer.jsonl"
    with VideoReader(video) as reader:
        frame_count = reader.info.frame_count
    beyond = Detection(frame_idx=frame_count, t=frame_count / 30.0, x=0.5, y=0.5)
    save_detections_jsonl([*sim.detections, beyond], longer)
    args = [command, str(video), "--detections", str(longer)]
    if command != "coverage":
        args += ["--out", str(tmp / "out")]
    if command == "live":
        args.append("--no-display")
    result = runner.invoke(app, args)
    output = flat(result.output)
    assert result.exit_code == 2, output
    assert re.search(r"Invalid value for '?--detections'?", output), output
    assert f"frame {frame_count}" in output and f"{frame_count} frames" in output


class _NeverDetects:
    def detect(self, frame, frame_idx, t):
        raise AssertionError("detection started before --out was checked")


@pytest.mark.parametrize("command", ["analyze", "label", "live"])
def test_unusable_out_fails_before_detection(workspace, monkeypatch, command):
    from juggletrack.cli import app

    _, video, _, tmp = workspace
    monkeypatch.setattr(
        "juggletrack.detect.yolo.YOLODetector", lambda model_path, **kwargs: _NeverDetects(),
    )
    taken = tmp / "taken"
    taken.write_text("")
    args = [command, str(video), "--model", "x.pt", "--out", str(taken)]
    if command == "live":
        args.append("--no-display")
    result = runner.invoke(app, args)
    output = flat(result.output)
    assert result.exit_code == 2, output
    assert re.search(r"Invalid value for '?--out'?", output), output


@pytest.mark.parametrize("case", ["bad-row", "missing-model", "other-video"])
@pytest.mark.parametrize("command", ["analyze", "label", "live"])
def test_rejected_command_leaves_no_out_directory(workspace, command, case):
    from juggletrack.cli import app

    sim, video, dets, tmp = workspace
    if case == "bad-row":
        bad = tmp / "bad.jsonl"
        bad.write_text('{"frame_idx": 2, "t": 0.07, "x": 0.5, "y": 0.5}\n{"frame_idx": 3')
        source = ["--detections", str(bad)]
    elif case == "missing-model":
        source = ["--model", str(tmp / "nope" / "best.pt")]
    else:
        longer = tmp / "longer.jsonl"
        save_detections_jsonl(
            [*sim.detections, Detection(frame_idx=10_000, t=333.3, x=0.5, y=0.5)], longer,
        )
        source = ["--detections", str(longer)]
    out = tmp / "out" / "run"
    args = [command, str(video), *source, "--out", str(out)]
    if command == "live":
        args.append("--no-display")
    result = runner.invoke(app, args)
    assert result.exit_code == 2, result.output
    assert not (tmp / "out").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
@pytest.mark.parametrize(("mode", "target"), [
    (0o555, "locked"), (0o555, "locked/run"),   # read-only
    (0o600, "locked"), (0o600, "locked/run"),   # may not be searched
    (0o000, "locked/run"),                      # no access at all
])
@pytest.mark.parametrize("command", ["analyze", "label", "live"])
def test_out_in_a_directory_it_cannot_write_fails_before_detection(
    workspace, monkeypatch, command, target, mode,
):
    from juggletrack.cli import app

    _, video, _, tmp = workspace
    monkeypatch.setattr(
        "juggletrack.detect.yolo.YOLODetector", lambda model_path, **kwargs: _NeverDetects(),
    )
    locked = tmp / "locked"
    locked.mkdir()
    locked.chmod(mode)
    try:
        args = [command, str(video), "--model", "x.pt", "--out", str(tmp / target)]
        if command == "live":
            args.append("--no-display")
        result = runner.invoke(app, args)
    finally:
        locked.chmod(0o755)
    output = flat(result.output)
    assert list(locked.iterdir()) == []
    assert result.exit_code == 2, output
    assert re.search(r"Invalid value for '?--out'?", output), output
    assert "not writable" in output


@pytest.mark.parametrize("command", ["analyze", "label", "live"])
def test_out_that_is_a_dangling_symlink_fails_before_detection(workspace, monkeypatch, command):
    from juggletrack.cli import app

    _, video, _, tmp = workspace
    monkeypatch.setattr(
        "juggletrack.detect.yolo.YOLODetector", lambda model_path, **kwargs: _NeverDetects(),
    )
    link = tmp / "dangling"
    link.symlink_to(tmp / "nowhere")
    args = [command, str(video), "--model", "x.pt", "--out", str(link)]
    if command == "live":
        args.append("--no-display")
    result = runner.invoke(app, args)
    output = flat(result.output)
    assert result.exit_code == 2, output
    assert re.search(r"Invalid value for '?--out'?", output), output
    assert not (tmp / "nowhere").exists()


@pytest.mark.parametrize(("command", "help_text"), [
    ("analyze", "Output directory (default outputs/<stem>)"),
    ("label", "Output directory (default outputs/labels/<stem>)"),
    ("live", "Directory to write live_session.json into"),
])
def test_out_help_says_it_is_a_directory(command, help_text):
    from juggletrack.cli import app

    result = runner.invoke(app, [command, "--help"])
    assert result.exit_code == 0
    assert help_text in flat(result.output)


@pytest.mark.parametrize(("video", "cwd", "folder"), [
    ("evening/take-01/raw.mp4", ".", "take-01"),
    ("evening/take-01/continuation/raw.mp4", ".", "take-01-continuation"),
    ("raw.mp4", "evening/take-01", "take-01"),
    ("../raw.mp4", "evening/take-01/notes", "take-01"),
    ("latest/raw.mp4", ".", "take-02"),
    ("evening/take-01/practice.mp4", ".", "practice"),
])
def test_analyze_names_the_results_of_a_take_after_its_folder(workspace, monkeypatch, video, cwd, folder):
    from juggletrack.cli import app

    _, source, dets, tmp = workspace
    where = tmp / cwd
    where.mkdir(parents=True, exist_ok=True)
    (tmp / "take-02").mkdir()
    (tmp / "latest").symlink_to("take-02")
    (where / video).parent.mkdir(parents=True, exist_ok=True)
    source.rename(where / video)
    monkeypatch.chdir(where)
    result = runner.invoke(app, ["analyze", video, "--detections", str(dets), "--no-overlay"])
    assert result.exit_code == 0, result.output
    assert [p.relative_to("outputs") for p in Path("outputs").rglob("analysis.json")] == [Path(folder, "analysis.json")]


def test_label_names_the_pictures_of_a_take_after_its_folder(workspace, monkeypatch):
    from juggletrack.cli import app

    _, source, dets, tmp = workspace
    video = tmp / "take-01" / "raw.mp4"
    video.parent.mkdir()
    source.rename(video)
    monkeypatch.chdir(tmp)
    result = runner.invoke(app, ["label", str(video), "--detections", str(dets)])
    assert result.exit_code == 0, result.output
    assert [p.name for p in (tmp / "outputs" / "labels").iterdir()] == ["take-01"]


def test_analyze_prints_the_count_before_it_makes_the_marked_video(workspace, monkeypatch):
    import juggletrack.cli as cli
    from juggletrack.pipeline import overlay

    def disk_full(video, session, out_path, **kwargs):
        cli.typer.echo("rendering")
        raise OSError("no space left on device")

    monkeypatch.setattr(overlay, "render_overlay", disk_full)
    _, video, dets, tmp = workspace
    out = tmp / "out"
    result = runner.invoke(cli.app, ["analyze", str(video), "--detections", str(dets), "--out", str(out)])
    assert result.exit_code == 1 and (out / "analysis.json").exists()
    *_, run, throws, total, summary, making, rendering = result.output.splitlines()
    assert run.startswith("run 1: ") and "catches 12" in run and throws.startswith("  throws: ")
    assert total.startswith("total: 12 catches") and summary.endswith(f"results in {out}")
    assert making == f"making the marked video {out / 'overlay.mp4'}" and rendering == "rendering"


def test_analyze_no_overlay(workspace):
    from juggletrack.cli import app

    _, video, dets, tmp = workspace
    out = tmp / "out2"
    result = runner.invoke(app, [
        "analyze", str(video), "--out", str(out),
        "--detections", str(dets), "--no-overlay",
    ])
    assert result.exit_code == 0, result.output
    assert (out / "analysis.json").exists()
    assert not (out / "overlay.mp4").exists()


@pytest.mark.parametrize("value", ["inf", "nan"])
def test_analyze_rejects_non_finite_link_distance_as_usage_error(workspace, value):
    from juggletrack.cli import app

    _, video, dets, tmp = workspace
    out = tmp / "out_nonfinite"
    result = runner.invoke(app, [
        "analyze", str(video), "--out", str(out), "--detections", str(dets),
        "--link-max-dist", value,
    ])
    output = plain(result.output)
    assert result.exit_code == 2, output
    assert re.search(r"Invalid value for '?--link-max-dist'?: Input should be a finite number",
                     output), output
    assert not out.exists()


def test_analyze_dots_option_passthrough(workspace):
    from juggletrack.cli import app

    sim, video, dets, tmp = workspace
    out = tmp / "out_dots"
    result = runner.invoke(app, [
        "analyze", str(video), "--out", str(out), "--detections", str(dets),
        "--link-max-dist", "0.2", "--dots", "all",
    ])
    assert result.exit_code == 0, result.output
    assert (out / "overlay.mp4").exists()


def test_analyze_dots_invalid_choice_rejected(workspace):
    from juggletrack.cli import app

    _, video, dets, tmp = workspace
    out = tmp / "out_dots_bad"
    result = runner.invoke(app, [
        "analyze", str(video), "--out", str(out), "--detections", str(dets),
        "--dots", "bogus",
    ])
    assert result.exit_code != 0


def test_eval_command(workspace, tmp_path):
    from juggletrack.cli import app

    sim, video, dets, tmp = workspace
    out = tmp / "out3"
    runner.invoke(app, [
        "analyze", str(video), "--out", str(out),
        "--detections", str(dets), "--no-overlay",
    ])
    labels = {
        "video": str(video),
        "runs": [{"start_t": sim.run_start, "end_t": sim.run_end, "catches": 12}],
        "drops": [],
    }
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps(labels))
    report_path = tmp_path / "eval.json"
    result = runner.invoke(app, [
        "eval", str(out / "analysis.json"), str(labels_path),
        "--out", str(report_path),
    ])
    assert result.exit_code == 0, result.output
    report = json.loads(report_path.read_text())
    assert report["frac_catch_within_1"] == 1.0
    assert "catch" in result.output.lower()


def test_label_command_with_saved_detections(workspace):
    from juggletrack.cli import app

    sim, video, dets, tmp = workspace
    out = tmp / "labels_out"
    result = runner.invoke(app, [
        "label", str(video), "--out", str(out), "--detections", str(dets),
    ])
    assert result.exit_code == 0, result.output
    assert (out / "annotations.json").exists()
    assert (out / "review_manifest.json").exists()
    assert any((out / "images").iterdir())
    assert "boxes" in result.output and "review" in result.output


def test_label_warns_when_stride_exceeds_link_limit(workspace, monkeypatch):
    from juggletrack.cli import app

    sim, video, _, tmp = workspace
    _replay_as_yolo(monkeypatch, sim.detections)
    result = runner.invoke(app, [
        "label", str(video), "--model", "x.pt", "--out", str(tmp / "label_stride6"),
        "--stride", "6",
    ])
    assert result.exit_code == 0, result.output
    assert "--stride 1" in result.stderr
    assert "0.18" in result.stderr and "0.200" in result.stderr


def test_label_saved_replay_stride_does_not_emit_sampling_warning(workspace):
    from juggletrack.cli import app

    _, video, dets, tmp = workspace
    result = runner.invoke(app, [
        "label", str(video), "--out", str(tmp / "label_replay_stride6"),
        "--detections", str(dets), "--stride", "6",
    ])
    assert result.exit_code == 0, result.output
    assert "warning: --stride" not in result.stderr


def test_label_command_negatives_option(workspace_with_junk):
    from juggletrack.cli import app

    sim, video, dets, tmp = workspace_with_junk
    out = tmp / "labels_out"
    negatives = tmp / "negatives_out"
    result = runner.invoke(app, [
        "label", str(video), "--out", str(out), "--detections", str(dets),
        "--negatives", str(negatives),
        # 'none' keeps the test hermetic (no stock-model download); the CLI
        # default is yolo11n.pt so field mining gets the person veto for free
        "--neg-person-model", "none",
    ])
    assert result.exit_code == 0, result.output
    # the normal label export still happens
    assert (out / "annotations.json").exists()
    # plus the hard-negative export
    assert (negatives / "annotations.json").exists()
    assert (negatives / "negatives_manifest.json").exists()
    coco = json.loads((negatives / "annotations.json").read_text())
    assert coco["annotations"] == []
    assert coco["images"]
    assert coco["categories"] == [{"id": 1, "name": "ball"}]
    for im in coco["images"]:
        assert (negatives / "images" / im["file_name"]).exists()
    assert "negatives" in result.output.lower()
    # the CLI echo must surface n_skipped_active too, not just
    # n_skipped_ambiguous -- both are useful diagnostics for why a
    # candidate frame count came out lower than expected.
    assert "skipped active" in result.output.lower()
    # ...and the contamination-gate counters (transient/floor/person), so a
    # mining run that rejected real-ball frames says so instead of silently
    # yielding fewer images.
    assert "transient" in result.output.lower()
    assert "person" in result.output.lower()


def test_label_command_without_negatives_skips_export(workspace):
    from juggletrack.cli import app

    _, video, dets, tmp = workspace
    out = tmp / "labels_out2"
    result = runner.invoke(app, [
        "label", str(video), "--out", str(out), "--detections", str(dets),
    ])
    assert result.exit_code == 0, result.output
    assert "negatives" not in result.output.lower()


def expected_coverage(dets, n_sampled):
    from collections import Counter

    per_frame = Counter(d.frame_idx for d in dets)
    return [
        f"{sum(1 for v in per_frame.values() if v >= k) / n_sampled:.1%}" for k in (1, 2, 3)
    ]


def printed_coverage(output):
    match = re.search(r"coverage >=1: (\S+)  >=2: (\S+)  >=3: (\S+)", output)
    assert match, output
    return list(match.groups())


def test_coverage_command(workspace):
    from juggletrack.cli import app

    sim, video, dets, tmp = workspace
    result = runner.invoke(app, [
        "coverage", str(video), "--detections", str(dets),
    ])
    assert result.exit_code == 0, result.output
    assert f"detections {len(sim.detections)} over 197 sampled frames" in result.output
    assert printed_coverage(result.output) == expected_coverage(sim.detections, 197)


def test_coverage_with_stride_scores_the_sampled_frames(workspace):
    from juggletrack.cli import app

    sim, video, _, tmp = workspace
    even = [d for d in sim.detections if d.frame_idx % 2 == 0]
    strided = tmp / "stride2.jsonl"
    save_detections_jsonl(even, strided)
    result = runner.invoke(app, [
        "coverage", str(video), "--detections", str(strided), "--stride", "2",
    ])
    assert result.exit_code == 0, result.output
    assert "over 99 sampled frames" in result.output
    assert printed_coverage(result.output) == expected_coverage(even, 99)


def test_coverage_rejects_detections_off_the_stride_grid(workspace):
    from juggletrack.cli import app

    sim, video, _, tmp = workspace
    strided = tmp / "stride2.jsonl"
    save_detections_jsonl([d for d in sim.detections if d.frame_idx % 2 == 0], strided)
    result = runner.invoke(app, [
        "coverage", str(video), "--detections", str(strided), "--stride", "3",
    ])
    output = flat(result.output)
    assert result.exit_code == 2, output
    assert re.search(r"Invalid value for '?--stride'?", output), output
    assert "not on the --stride 3 grid" in output


def test_live_command_file_replay(workspace):
    from juggletrack.cli import app

    sim, video, dets, tmp = workspace
    out = tmp / "live_out"
    result = runner.invoke(app, [
        "live", str(video), "--detections", str(dets),
        "--no-display", "--out", str(out),
    ])
    assert result.exit_code == 0, result.output
    assert "catches" in result.output and "fps" in result.output
    saved = json.loads((out / "live_session.json").read_text())
    assert saved["catches_total"] == 12
    assert "Primary runs: last 12 catches, best 12 catches" in result.output
    assert saved["primary_runs"]["schema_version"] == 1
    record, = saved["primary_runs"]["records"]
    assert record["catches"] == 12
    assert record["end_reason"] == "finalize"
    assert record["end_t"] == saved["t"]


def test_live_names_every_streak_before_the_totals(tmp_path):
    from juggletrack.cli import app

    video, dets, out = tmp_path / "three.mp4", tmp_path / "dets.jsonl", tmp_path / "live_out"
    detections, end = [], 0
    for throws, drop in ((12, 11), (20, None), (7, None)):
        streak = simulate_cascade(n_throws=throws, drop_at_throw=drop).detections
        detections += [d.model_copy(update={"frame_idx": d.frame_idx + end, "t": d.t + end / 30}) for d in streak]
        end = detections[-1].frame_idx + 120
    write_test_video(video, n_frames=end, fps=30.0)
    save_detections_jsonl(detections, dets)
    result = runner.invoke(app, [
        "live", str(video), "--detections", str(dets), "--no-display", "--out", str(out),
    ])
    assert result.exit_code == 0, result.output
    saved = json.loads((out / "live_session.json").read_text())["primary_runs"]["records"]
    spans = [f"{r['start_t']:.2f}s to {r['last_catch_t']:.2f}s" for r in saved]
    *new, totals, best = result.stdout.splitlines()
    assert new == [
        f"run 1: {spans[0]}  catches 11  drops 1",
        f"run 2: {spans[1]}  catches 20  no drop seen",
        f"run 3: {spans[2]}  catches 7  no drop seen",
        f"results in {out / 'live_session.json'}",
    ]
    assert totals.startswith("3 runs, 38 catches, 1 drop seen @ ")
    assert best == "Primary runs: last 7 catches, best 20 catches"


@pytest.mark.parametrize("drops,words", [(0, "0 drops seen"), (1, "1 drop seen"), (2, "2 drops seen")])
def test_live_ends_with_the_drops_it_saw(workspace, monkeypatch, drops, words):
    import juggletrack.pipeline.live as live
    from juggletrack.cli import app
    from juggletrack.pipeline.realtime import RealtimeState

    state = RealtimeState(t=15, runs_completed=2, catches_total=5, drops_total=drops)
    monkeypatch.setattr(live, "run_live", lambda *args, **kwargs: (state, 30.0))
    _, video, dets, _ = workspace
    result = runner.invoke(app, ["live", str(video), "--detections", str(dets), "--no-display"])
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [f"2 runs, 5 catches, {words} @ 30 fps"]


def test_live_names_the_streaks_when_saving_fails(workspace, monkeypatch):
    import juggletrack.cli as cli
    import juggletrack.pipeline.live as live
    from juggletrack.pipeline.realtime import RealtimeState, RunRecord

    def practiced(*args, practice, **kwargs):
        practice.primary_runs = (
            RunRecord(start_t=1, end_t=9, catches=5, throws=6, drops=0, end_reason="close", last_catch_t=7),
            RunRecord(start_t=12, end_t=15, catches=0, throws=1, drops=1, end_reason="close"),
        )
        return RealtimeState(t=15, runs_completed=2, catches_total=5, drops_total=1), 30.0

    def disk_full(*args, **kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(live, "run_live", practiced)
    monkeypatch.setattr(cli, "_atomic_report", disk_full)
    _, video, dets, tmp = workspace
    result = runner.invoke(cli.app, [
        "live", str(video), "--detections", str(dets), "--no-display", "--out", str(tmp / "live_out"),
    ])
    assert result.exit_code == 1
    assert result.stdout.splitlines() == [
        "run 1: 1.00s to 7.00s  catches 5  no drop seen",
        "run 2: 12.00s  catches 0  drops 1",
        "2 runs, 5 catches, 1 drop seen @ 30 fps",
        "Primary runs: last 5 catches, best 5 catches",
    ]
    assert result.stderr.splitlines()[-1] == "this session could not be saved: no space left on device"


def test_live_saves_the_session_when_printing_fails(workspace, monkeypatch):
    import juggletrack.cli as cli

    def reader_gone(*args, **kwargs):
        raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(cli.typer, "echo", reader_gone)
    _, video, dets, tmp = workspace
    result = runner.invoke(cli.app, [
        "live", str(video), "--detections", str(dets), "--no-display",
        "--out", str(tmp / "live_out"), "--drop-timeline", str(tmp / "drops.json"),
    ])
    assert result.exit_code == 1
    saved = json.loads((tmp / "live_out" / "live_session.json").read_text())
    assert [r["catches"] for r in saved["primary_runs"]["records"]] == [12]
    assert json.loads((tmp / "drops.json").read_text())["confirmations"] == []


def test_live_keeps_the_sessions_already_in_the_folder(workspace):
    from juggletrack.cli import app

    _, video, dets, tmp = workspace
    out = tmp / "practice"

    def practice(frames, kept=None):
        result = runner.invoke(app, [
            "live", str(video), "--detections", str(dets), "--no-display",
            "--max-frames", str(frames), "--out", str(out),
        ])
        assert result.exit_code == 0, result.output
        assert re.findall("earlier session kept as (.*)", result.stdout) == ([str(out / kept)] if kept else [])
        return (out / "live_session.json").read_bytes()

    first, second, third = practice(60), practice(120, "live_session-1.json"), practice(180, "live_session-2.json")
    assert len({first, second, third}) == 3
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {
        "live_session-1.json": first, "live_session-2.json": second, "live_session.json": third,
    }
    # A deleted session leaves a gap. The highest number stays the newest.
    (out / "live_session-1.json").unlink()
    newest = practice(60, "live_session-3.json")
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {
        "live_session-2.json": second, "live_session-3.json": third, "live_session.json": newest,
    }


def test_live_preview_is_a_separate_hud_line_only(workspace, monkeypatch):
    from juggletrack.cli import app

    _, video, dets, tmp = workspace
    labels = []
    monkeypatch.setattr("juggletrack.pipeline.live.draw_live_text",
                        lambda frame, large, lines: labels.extend(lines))
    saved = []
    for mode, flags in [("normal", []), ("preview", ["--preview-catches"])]:
        labels.clear()
        out = tmp / mode
        result = runner.invoke(app, [
            "live", str(video), "--detections", str(dets), "--no-display",
            "--catch-events", "--out", str(out), *flags,
        ])
        assert result.exit_code == 0, result.output
        pending = [line for line in labels if line.startswith("Pending catches")]
        if flags:
            assert pending[0] == "Pending catches: 0"
            assert "Pending catches: 1" in pending
        else:
            assert not pending
        session = json.loads((out / "live_session.json").read_text())
        session.pop("last_analysis_ms")
        saved.append(session)
    assert saved[0] == saved[1]


def test_live_command_saves_the_drop_that_ended_a_streak(tmp_path):
    from juggletrack.cli import app

    sim = simulate_cascade(n_throws=12, drop_at_throw=11)
    video, dets, out = tmp_path / "drop.mp4", tmp_path / "dets.jsonl", tmp_path / "live_out"
    write_test_video(video, n_frames=330, fps=30.0)
    save_detections_jsonl(sim.detections, dets)
    result = runner.invoke(app, [
        "live", str(video), "--detections", str(dets), "--no-display", "--out", str(out),
    ])
    assert result.exit_code == 0, result.output
    assert "1 runs, 11 catches, 1 drop seen @ " in result.output
    saved = json.loads((out / "live_session.json").read_text())
    record, = saved["primary_runs"]["records"]
    assert record["end_reason"] == "close"
    assert record["drops"] == saved["drops_total"] == 1


def test_live_command_saves_catches_confirmed_after_the_streak_closed(tmp_path):
    from juggletrack.cli import app

    sim = simulate_cascade(n_throws=8, noise=0.008, dropout=0.25, seed=8)
    video, dets, out = tmp_path / "late.mp4", tmp_path / "dets.jsonl", tmp_path / "live_out"
    write_test_video(video, n_frames=330, fps=30.0)
    save_detections_jsonl(sim.detections, dets)
    result = runner.invoke(app, [
        "live", str(video), "--detections", str(dets), "--no-display", "--out", str(out),
    ])
    assert result.exit_code == 0, result.output
    assert "Primary runs: last 6 catches, best 6 catches" in result.output
    assert "Other primary catches" not in result.output
    saved = json.loads((out / "live_session.json").read_text())
    record, = saved["primary_runs"]["records"]
    assert record["end_reason"] == "close"
    assert record["catches"] == saved["catches_total"] == 6


def test_live_command_detections_with_webcam_index_rejected(workspace):
    """S7: --detections replays a saved detections.jsonl keyed by frame_idx
    against FILE-source frame timestamps (see FakeDetector); a webcam
    index has no frames to replay against."""
    from juggletrack.cli import app

    _, _, dets, _ = workspace
    result = runner.invoke(app, ["live", "0", "--detections", str(dets), "--no-display"])
    assert result.exit_code != 0
    assert "file source" in result.output.lower()


def test_live_command_non_ascii_digit_source_stays_a_string(workspace, monkeypatch):
    """S4: '²' (superscript 2) is str.isdigit()==True but not ASCII;
    requiring isascii() too keeps it as a file-path-shaped string instead
    of either crashing int() or (for other non-ASCII digits int() accepts,
    like full-width '３') silently misinterpreting it as a webcam
    index. run_live is monkeypatched here purely to avoid actually trying
    to open a bogus source -- this test is about argument parsing, not
    video I/O."""
    import shutil

    import juggletrack.pipeline.live as live_module
    from juggletrack.cli import app
    from juggletrack.pipeline.realtime import RealtimeState

    _, video, dets, tmp = workspace
    shutil.copy(video, tmp / "²")
    monkeypatch.chdir(tmp)
    captured = {}

    def fake_run_live(src, detector, **kwargs):
        captured["src"] = src
        return RealtimeState(t=0.0), 0.0

    monkeypatch.setattr(live_module, "run_live", fake_run_live)
    result = runner.invoke(app, [
        "live", "²", "--detections", str(dets), "--no-display",
    ])
    assert result.exit_code == 0, result.output
    assert captured["src"] == "²"


@pytest.mark.parametrize("command", ["analyze", "live", "coverage", "label"])
def test_inference_commands_explain_missing_default_model(workspace, monkeypatch, command):
    from juggletrack.cli import app

    def unexpected_model_load(*args, **kwargs):
        raise AssertionError("missing defaults must fail before loading/downloading weights")

    monkeypatch.setattr("juggletrack.detect.yolo.YOLODetector", unexpected_model_load)
    _, video, _, tmp = workspace
    monkeypatch.chdir(tmp)
    monkeypatch.delenv("JUGGLETRACK_MODEL", raising=False)
    result = runner.invoke(app, [command, str(video)])
    output = " ".join(plain(result.output).replace("│", " ").split())
    assert result.exit_code == 2, output
    # No --model was passed, so the error must not blame that option.
    assert not re.search(r"Invalid value for '?--model", output)
    assert "relative to the current directory" in output
    assert "--model" in output
    assert "JUGGLETRACK_MODEL" in output


@pytest.mark.parametrize(("args", "environment", "named"), [
    (["--model", "models/juggletrack-v9/best.pt"], None, "--model"),
    ([], "/nonexistent/best.pt", "JUGGLETRACK_MODEL"),
])
def test_missing_weights_path_is_a_usage_error(workspace, monkeypatch, args, environment, named):
    from juggletrack.cli import app

    def unexpected_model_load(*args, **kwargs):
        raise AssertionError("a missing weights path must fail before the detector is built")

    monkeypatch.setattr("juggletrack.detect.yolo.YOLODetector", unexpected_model_load)
    _, video, _, tmp = workspace
    monkeypatch.chdir(tmp)
    monkeypatch.delenv("JUGGLETRACK_MODEL", raising=False)
    if environment is not None:
        monkeypatch.setenv("JUGGLETRACK_MODEL", environment)
    result = runner.invoke(app, ["analyze", str(video), "--no-overlay", *args])
    output = flat(result.output)
    assert result.exit_code == 2, output
    assert f"{named} weights not found" in output


@pytest.mark.parametrize(("args", "environment", "expected"), [
    (["--model", "x.pt"], None, "x.pt"),
    ([], "y.pt", "y.pt"),
    (["--model", "x.pt"], "y.pt", "x.pt"),
])
def test_analyze_forwards_selected_model_to_detector(
    workspace, monkeypatch, args, environment, expected,
):
    from juggletrack.cli import app
    from juggletrack.detect.fake import FakeDetector

    sim, video, _, tmp = workspace
    captured = {}

    def capturing_detector(model_path, **kwargs):
        captured["model_path"] = model_path
        return FakeDetector(sim.detections)

    monkeypatch.setattr("juggletrack.detect.yolo.YOLODetector", capturing_detector)
    monkeypatch.chdir(tmp)
    monkeypatch.delenv("JUGGLETRACK_MODEL", raising=False)
    if environment is not None:
        monkeypatch.setenv("JUGGLETRACK_MODEL", environment)
    result = runner.invoke(app, [
        "analyze", str(video), "--out", str(tmp / "out"), "--no-overlay", *args,
    ])
    assert result.exit_code == 0, result.output
    assert captured["model_path"] == expected


@pytest.mark.parametrize(("command", "option", "value"), [
    (command, option, value)
    for command in ("analyze", "label", "coverage", "live")
    for option, value in (("--conf", "5"), ("--conf", "-0.1"), ("--imgsz", "0"))
] + [("live", "--max-frames", "-5"), ("live", "--max-frames", "0")])
def test_out_of_range_detector_options_are_usage_errors(
    workspace, monkeypatch, command, option, value,
):
    from juggletrack.cli import app

    def unexpected_model_load(*args, **kwargs):
        raise AssertionError("an out-of-range option must fail before the detector is built")

    monkeypatch.setattr("juggletrack.detect.yolo.YOLODetector", unexpected_model_load)
    _, video, _, tmp = workspace
    args = [command, str(video), "--model", "x.pt", option, value]
    if command != "coverage":
        args += ["--out", str(tmp / "out")]
    if command == "live":
        args.append("--no-display")
    result = runner.invoke(app, args)
    output = flat(result.output)
    assert result.exit_code == 2, output
    assert re.search(rf"Invalid value for '?{option}'?", output), output


@pytest.mark.parametrize("args", [
    ["analyze", "--model", "x.pt", "--no-overlay", "--out"],
    ["label", "--model", "x.pt", "--out"],
    ["label", "--detector", "motion", "--out"],
    ["coverage", "--model", "x.pt"],
], ids=["analyze", "label", "label-motion", "coverage"])
def test_decoding_commands_warn_once_when_the_video_ends_early(workspace, monkeypatch, args):
    from juggletrack.cli import app
    from tests.test_pipeline_offline import decode_only_first

    sim, video, _, tmp = workspace
    _replay_as_yolo(monkeypatch, sim.detections)

    def invoke(name):
        command, *options = args
        out = [str(tmp / name)] if options[-1] == "--out" else []
        return runner.invoke(app, [command, str(video), *options, *out])

    full = invoke("full")
    assert full.exit_code == 0, full.output
    assert "warning" not in full.stderr

    decode_only_first(monkeypatch, 100)
    cut = invoke("cut")
    assert cut.exit_code == 0, cut.output
    warning = (
        f"warning: decoded 100 of the 197 frames the header of {video} reports; "
        "the file may be cut short or its header may be stale"
    )
    assert cut.stderr.splitlines().count(warning) == 1, cut.stderr
    assert "warning" not in cut.stderr.replace(warning, "")
    if args[0] == "coverage":
        assert "over 100 sampled frames" in cut.stdout
    if args[0] == "analyze":
        assert cut.stdout.splitlines()[-1].startswith("1 run(s)")


def test_coverage_replay_keeps_the_header_count_and_does_not_warn(workspace, monkeypatch):
    from juggletrack.cli import app
    from tests.test_pipeline_offline import decode_only_first

    _, video, dets, _ = workspace
    decode_only_first(monkeypatch, 100)
    result = runner.invoke(app, ["coverage", str(video), "--detections", str(dets)])
    assert result.exit_code == 0, result.output
    assert "over 197 sampled frames" in result.stdout
    assert "warning" not in result.stderr


@pytest.mark.parametrize("replay", [False, True])
def test_live_missing_file_source_is_a_usage_error(workspace, monkeypatch, replay):
    from juggletrack.cli import app

    sim, _, dets, tmp = workspace
    monkeypatch.chdir(tmp)
    _replay_as_yolo(monkeypatch, sim.detections)
    missing = "nope.mp4"
    source = ["--detections", dets.name] if replay else ["--model", "x.pt"]
    result = runner.invoke(app, ["live", missing, *source, "--no-display"],
                           env={"COLUMNS": "1000"})
    output = flat(result.output)
    assert result.exit_code == 2, output
    assert re.search(r"Invalid value for '?source'?", output, re.IGNORECASE), output
    assert f"{missing}: the file does not exist" in output or f"{missing} does not exist" in output


def _fake_capture(monkeypatch, *, opens=True, frames=3):
    """Replace cv2.VideoCapture in the live loop; return the sources it was asked to open."""
    import cv2

    import juggletrack.pipeline.live as live_module

    sources = []

    class Capture:
        def __init__(self, source):
            sources.append(source)
            self.left = frames

        def isOpened(self):
            return opens

        def get(self, prop):
            return 30.0 if prop == cv2.CAP_PROP_FPS else 0.0

        def read(self):
            if not self.left:
                return False, None
            self.left -= 1
            return True, np.zeros((48, 64, 3), np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(live_module.cv2, "VideoCapture", Capture)
    return sources


@pytest.mark.parametrize("source", ["http://127.0.0.1:8765/clip.mp4", "seq/f_%03d.png"])
def test_live_hands_a_stream_or_image_sequence_to_the_capture(monkeypatch, source):
    from juggletrack.cli import app

    _replay_as_yolo(monkeypatch, [])
    opened = _fake_capture(monkeypatch)
    result = runner.invoke(app, ["live", source, "--model", "x.pt", "--no-display"])
    assert result.exit_code == 0, result.output
    assert opened == [source]
    assert "0 runs, 0 catches, 0 drops seen @ " in result.output


@pytest.mark.parametrize("source", ["http://127.0.0.1:8765/clip.mp4", "seq/f_%03d.png"])
def test_live_replays_detections_over_a_stream_or_image_sequence(workspace, monkeypatch, source):
    """A replay cannot count the frames of a source that is not a local file,
    so it skips that check and still hands the source to the capture."""
    from juggletrack.cli import app

    _, _, dets, _ = workspace
    opened = _fake_capture(monkeypatch)
    result = runner.invoke(app, ["live", source, "--detections", str(dets), "--no-display"])
    assert result.exit_code == 0, result.output
    assert opened == [source]
    assert "runs," in result.output


@pytest.mark.parametrize("source", ["http://127.0.0.1:8765/clip.mp4", "seq/f_%03d.png"])
def test_live_stream_that_will_not_open_is_a_usage_error(monkeypatch, source):
    from juggletrack.cli import app

    _replay_as_yolo(monkeypatch, [])
    _fake_capture(monkeypatch, opens=False)
    result = runner.invoke(app, ["live", source, "--model", "x.pt", "--no-display"],
                           env={"COLUMNS": "1000"})
    output = flat(result.output)
    assert result.exit_code == 2, output
    assert re.search(r"Invalid value for '?source'?", output, re.IGNORECASE), output
    assert f"could not open source {source}" in output
    assert "does not exist" not in output and "camera" not in output


def test_live_detector_error_on_an_open_camera_is_not_blamed_on_the_camera(monkeypatch):
    from juggletrack.cli import app

    class Boom:
        def detect(self, frame, frame_idx, t):
            raise ValueError("expected 3 channels but got 1")

    monkeypatch.setattr("juggletrack.detect.yolo.YOLODetector", lambda model_path, **kw: Boom())
    _fake_capture(monkeypatch)
    result = runner.invoke(app, ["live", "0", "--model", "x.pt", "--no-display"])
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, ValueError)
    assert str(result.exception) == "expected 3 channels but got 1"
    assert "camera" not in result.output


def test_live_camera_that_will_not_open_is_a_usage_error(workspace, monkeypatch):
    import juggletrack.pipeline.live as live_module
    from juggletrack.cli import app

    class ClosedCapture:
        def __init__(self, source):
            pass

        def isOpened(self):
            return False

    sim, _, _, _ = workspace
    _replay_as_yolo(monkeypatch, sim.detections)
    monkeypatch.setattr(live_module.cv2, "VideoCapture", ClosedCapture)
    result = runner.invoke(app, ["live", "7", "--model", "x.pt", "--no-display"])
    output = flat(result.output)
    assert result.exit_code == 2, output
    assert re.search(r"Invalid value for '?source'?", output, re.IGNORECASE), output
    assert "could not open source: 7" in output and "camera" in output


def test_detections_with_a_non_finite_value_are_a_usage_error(workspace, monkeypatch):
    from juggletrack.cli import app

    sim, video, _, tmp = workspace
    # Relative CLI paths avoid Rich eliding the middle of pytest's long temp path.
    monkeypatch.chdir(tmp)
    bad = tmp / "nan.jsonl"
    save_detections_jsonl(sim.detections[:3], bad)
    with bad.open("a") as f:
        f.write('{"frame_idx": 20, "t": 0.67, "x": NaN, "y": 0.5}\n')
    result = runner.invoke(app, [
        "analyze", video.name, "--detections", bad.name, "--out", "out",
    ], env={"COLUMNS": "1000"})
    output = flat(result.output)
    assert result.exit_code == 2, output
    assert re.search(r"Invalid value for '?--detections'?", output), output
    assert "nan.jsonl:4: x is not finite (nan)" in output


def test_version_flag_prints_the_installed_version():
    from importlib.metadata import version

    from juggletrack.cli import app

    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == f"juggletrack {version('juggletrack')}"


def test_package_runs_as_a_module():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "juggletrack", "--help"], capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "analyze" in result.stdout


def test_analyze_has_a_help_summary():
    from juggletrack.cli import app

    root = runner.invoke(app, ["--help"], env={"COLUMNS": "200"})
    listed = next(line for line in plain(root.output).splitlines() if " analyze " in line)
    assert listed.replace("│", "").split()[1:], listed
    own = runner.invoke(app, ["analyze", "--help"])
    assert listed.replace("│", "").split()[1] in plain(own.output)


def _analyze_replay(video, dets, out, *extra):
    from juggletrack.cli import app

    result = runner.invoke(app, [
        "analyze", str(video), "--detections", str(dets), "--out", str(out), "--no-overlay",
        *extra,
    ])
    assert result.exit_code == 0, result.output
    session = SessionResult.model_validate_json((out / "analysis.json").read_text())
    return result.output.splitlines(), session


def test_analyze_summary_reports_each_run_and_the_totals(tmp_path):
    sim = simulate_cascade(n_throws=20, fps=30.0, drop_at_throw=8, seed=1)
    video = tmp_path / "drop.mp4"
    write_test_video(video, n_frames=max(d.frame_idx for d in sim.detections) + 1, fps=30.0)
    dets = tmp_path / "drop.jsonl"
    save_detections_jsonl(sim.detections, dets)
    out = tmp_path / "out"
    lines, session = _analyze_replay(video, dets, out)

    assert any(r.end_reason == "drop" and r.catches != r.throws for r in session.runs)
    run_lines = [line for line in lines if line.startswith("run ")]
    assert [int(re.search(r"catches (\d+)", line).group(1)) for line in run_lines] == [
        r.catches for r in session.runs
    ]
    assert [re.search(r"end=(\w+)", line).group(1) for line in run_lines] == [
        r.end_reason for r in session.runs
    ]
    catches, throws = (sum(r.catches for r in session.runs), sum(r.throws for r in session.runs))
    assert f"total: {catches} catches, {throws} throws" in lines
    assert lines[-1] == f"{len(session.runs)} run(s), 1 drop seen; results in {out}"


@pytest.mark.parametrize("until,saved,printed", [
    (np.inf, "stop", "no drop seen"),
    # The recording ends while a ball is in the air.
    (4.0, "video_end", "end=video_end"),
])
def test_analyze_summary_says_how_a_run_without_a_drop_ended(workspace, until, saved, printed):
    sim, video, _, tmp = workspace
    dets = tmp / "part.jsonl"
    save_detections_jsonl([d for d in sim.detections if d.t < until], dets)
    lines, session = _analyze_replay(video, dets, tmp / "out", "--patterns")

    [run] = session.runs
    assert run.end_reason == saved
    assert re.search(r"  catches \d+  (.*)  pattern=", lines[0]).group(1) == printed


def test_analyze_summary_marks_a_run_that_began_before_the_clip(tmp_path):
    sim = simulate_cascade(n_throws=12, fps=30.0, seed=1)
    cut = [
        d.model_copy(update={"frame_idx": d.frame_idx - 30, "t": d.t - 1.0})
        for d in sim.detections if d.frame_idx >= 30
    ]
    video = tmp_path / "cut.mp4"
    write_test_video(video, n_frames=max(d.frame_idx for d in cut) + 1, fps=30.0)
    dets = tmp_path / "cut.jsonl"
    save_detections_jsonl(cut, dets)
    lines, session = _analyze_replay(video, dets, tmp_path / "out")

    assert session.runs[0].start_t < 0
    assert lines[0] == (
        f"run 1: 0.00s to {session.runs[0].end_t:.2f}s (began before the clip)  "
        f"catches {session.runs[0].catches}  no drop seen"
    )


@pytest.fixture()
def sparse_workspace(tmp_path):
    """Every 4th frame of a 6-throw cascade: the default linker distance finds
    no arcs here and a wider one finds them, so the knob visibly matters."""
    sim = simulate_cascade(n_throws=6, fps=30.0, seed=1)
    video = tmp_path / "six.mp4"
    write_test_video(video, n_frames=max(d.frame_idx for d in sim.detections) + 1, fps=30.0)
    dets = tmp_path / "sparse.jsonl"
    save_detections_jsonl([d for d in sim.detections if d.frame_idx % 4 == 0], dets)
    return video, dets, tmp_path


def _leaving(tmp_path, edges=("top",) * 4, *, keep=1, in_view=False):
    """One ball a second leaves the picture, at the edge given for that second."""
    video, dets = tmp_path / "leaving.mp4", tmp_path / "leaving.jsonl"
    write_test_video(video, n_frames=30 * len(edges), fps=30.0)
    boxes = []
    for i in range(0, 30 * len(edges), keep):
        d = (7.5 - i % 30) / 30
        balls = [(.4, .5 + .1 * np.sin(i / 5))] if in_view else []
        if d > 0:
            balls.append({"top": (.5, d), "side": (1 - d, .7)}[edges[i // 30]])
        boxes += [Detection(frame_idx=i, t=i / 30, x=x, y=y) for x, y in balls]
    save_detections_jsonl(boxes, dets)
    return video, dets


def _picture_hints(video, dets, out, *args):
    from juggletrack.cli import app

    result = runner.invoke(app, ["analyze", str(video), "--detections", str(dets),
                                 "--out", str(out), "--no-overlay", *args])
    assert result.exit_code == 0, result.output
    assert "left the picture" not in result.stdout
    hints = [line for line in result.stderr.splitlines() if "left the picture" in line]
    # After the totals.
    assert not hints or hints == result.output.splitlines()[-1:]
    return hints


@pytest.mark.parametrize("in_view", [False, True])
@pytest.mark.parametrize("edges,keep,args,at", [
    (("top",) * 4, 1, [], "top, for example at 1.3s"),
    (("side",) * 4, 1, [], "side, for example at 1.3s"),
    # Balls carried out at the side must not hide the throws that cost catches.
    (("side",) * 6 + ("top",) * 3, 1, [], "top, for example at 7.3s"),
    (("top",) * 4, 1, ["--stride", "2"], "top, for example at 1.3s"),
    # The file was saved with --stride 2, the replay does not say so.
    (("top",) * 4, 2, [], "top, for example at 1.3s"),
    (("top",) * 4, 1, ["--from-s", "0.5"], "top, for example at 2.3s"),
])
def test_analyze_says_once_that_balls_left_the_picture(tmp_path, in_view, edges, keep, args, at):
    [hint] = _picture_hints(*_leaving(tmp_path, edges, keep=keep, in_view=in_view),
                            tmp_path / "out", *args)
    assert hint.startswith(f"Balls left the picture at the {at}. ")
    assert hint.endswith("one and a half times as far away." if "top" in at
                         else "move the camera further back.")


@pytest.mark.parametrize("args", [
    ["--from-s", "2.5"],
    # The second ball is still in the picture in the last frame before the limit.
    ["--to-s", "1.25"],
])
def test_analyze_reads_only_the_selected_part_for_leaving_balls(tmp_path, args):
    assert not _picture_hints(*_leaving(tmp_path), tmp_path / "out", *args)


def test_analyze_does_not_mention_the_picture_when_throws_stay_inside(workspace):
    _, video, dets, tmp = workspace
    assert not _picture_hints(video, dets, tmp / "out")


def test_analyze_without_detections_does_not_mention_the_picture(tmp_path):
    video, dets = _leaving(tmp_path)
    dets.write_text("")
    assert not _picture_hints(video, dets, tmp_path / "out")


def _hands_at(y, n_throws=12, until=np.inf, after=0., **drop):
    """Throws with the hands at ``y`` and the floor far below the picture, seen up to ``until``."""
    sim = simulate_cascade(n_throws=n_throws, params=CascadeParams(hand_y=y, floor_y=2.), **drop)
    return [d.model_copy(update={"frame_idx": d.frame_idx + round(after * 30), "t": d.t + after})
            for d in sim.detections if d.t <= until]


def _analyze_hands(tmp_path, detections):
    """The saved runs, their printed lines and what went to stderr."""
    from juggletrack.cli import app

    video, dets = tmp_path / "hands.mp4", tmp_path / "hands.jsonl"
    write_test_video(video, n_frames=max(d.frame_idx for d in detections) + 60, fps=30.0)
    save_detections_jsonl(detections, dets)
    result = runner.invoke(app, ["analyze", str(video), "--detections", str(dets),
                                 "--out", str(tmp_path / "out"), "--no-overlay"])
    assert result.exit_code == 0, result.output
    runs = json.loads((tmp_path / "out" / "analysis.json").read_text())["runs"]
    lines = [line for line in result.stdout.splitlines() if line.startswith("run ")]
    return runs, lines, result.stderr


@pytest.mark.parametrize("n_throws", [3, 12])
def test_analyze_says_that_low_hands_hide_a_drop(tmp_path, n_throws):
    [run], [line], hint = _analyze_hands(
        tmp_path, _hands_at(.93, n_throws, drop_at_throw=n_throws - 1))
    assert run["end_reason"] == "stop"
    assert line.endswith("no drop seen (hands too low)")
    assert "close to the lower edge" in hint and "a quarter of the picture" in hint


def test_analyze_leaves_a_drop_it_saw_with_low_hands_as_it_is(tmp_path):
    _, [line], hint = _analyze_hands(tmp_path, _hands_at(.88, drop_at_throw=11))
    assert line.endswith("end=drop") and "lower edge" in hint


def test_analyze_judges_low_hands_only_after_three_catches(tmp_path):
    two = _hands_at(.93, 3, until=2.)
    [run], _, hint = _analyze_hands(tmp_path, two)
    assert run["catches"] == 2 and "lower edge" not in hint
    # Another streak with enough catches brings the hint, whatever comes after it.
    twelve = _hands_at(.93)
    pause = _hands_at(.93, 3, until=2., after=15.)
    runs, lines, hint = _analyze_hands(tmp_path, twelve + pause)
    assert [run["catches"] for run in runs] == [12, 2] and "lower edge" in hint
    assert ["too low" in line for line in lines] == [True, False]


def test_live_says_which_streaks_had_low_hands(tmp_path):
    from juggletrack.cli import app

    streaks = (
        _hands_at(.93, drop_at_throw=11),               # the ball falls out of the picture unseen
        _hands_at(.88, drop_at_throw=11, after=15.),
        _hands_at(.93, 3, until=2., after=30.),         # two catches are too few to judge the hands
        _hands_at(.65, after=45.),
        _hands_at(.93, after=60.),                      # the recording stops in this one
    )
    video, dets = tmp_path / "hands.mp4", tmp_path / "hands.jsonl"
    detections = [d for streak in streaks for d in streak]
    write_test_video(video, n_frames=detections[-1].frame_idx + 1, fps=30.0)
    save_detections_jsonl(detections, dets)
    result = runner.invoke(app, ["live", str(video), "--detections", str(dets), "--no-display"])
    assert result.exit_code == 0, result.output
    lines = [line for line in result.stdout.splitlines() if line.startswith("run ")]
    assert [line.split("  ", 2)[2] for line in lines] == [
        "no drop seen (hands too low)", "drops 1", "no drop seen", "no drop seen",
        "no drop seen (hands too low)",
    ]


@pytest.mark.parametrize("y,drop,ending", [
    (.84, {}, "no drop seen"),
    (.65, {"drop_at_throw": 11}, "end=drop"),
])
def test_analyze_does_not_mention_hands_with_room(tmp_path, y, drop, ending):
    _, [line], hint = _analyze_hands(tmp_path, _hands_at(y, **drop))
    assert line.endswith(ending) and "lower edge" not in hint


@pytest.mark.parametrize("own,session,low", [(.93, .65, True), (.65, .93, False)])
def test_analyze_judges_a_recovered_run_by_its_own_hands(tmp_path, monkeypatch, own, session, low):
    from juggletrack.pipeline import offline

    analyse = offline.run_offline

    def recovered(*args, **kwargs):
        result, *rest = analyse(*args, **kwargs)
        runs = [ColorRecoveredRun(**run.model_dump(), hand_line_y=own) for run in result.runs]
        return result.model_copy(update={"runs": runs, "hand_line_y": session}), *rest

    monkeypatch.setattr(offline, "run_offline", recovered)
    _, [line], hint = _analyze_hands(tmp_path, _hands_at(.65))
    assert ("too low" in line, "lower edge" in hint) == (low, low)


def test_analyze_link_max_dist_reaches_the_linker(sparse_workspace):
    video, dets, tmp = sparse_workspace
    arcs = {
        dist: len(_analyze_replay(video, dets, tmp / dist, "--link-max-dist", dist)[1].arcs)
        for dist in ("0.08", "0.2")
    }
    assert arcs["0.08"] < arcs["0.2"], arcs


def test_label_link_max_dist_reaches_the_linker(sparse_workspace):
    from juggletrack.cli import app

    video, dets, tmp = sparse_workspace
    boxes = {}
    for dist in ("0.08", "0.2"):
        result = runner.invoke(app, [
            "label", str(video), "--detections", str(dets), "--out", str(tmp / dist),
            "--link-max-dist", dist,
        ])
        assert result.exit_code == 0, result.output
        boxes[dist] = int(re.search(r"(\d+) boxes", result.output).group(1))
    assert boxes["0.08"] < boxes["0.2"], boxes


def test_live_max_frames_stops_the_replay_early(workspace):
    from juggletrack.cli import app

    _, video, dets, tmp = workspace
    out = tmp / "live_short"
    result = runner.invoke(app, [
        "live", str(video), "--detections", str(dets), "--no-display",
        "--max-frames", "60", "--out", str(out),
    ])
    assert result.exit_code == 0, result.output
    saved = json.loads((out / "live_session.json").read_text())
    assert saved["t"] < 2.0
    assert saved["catches_total"] < 12


@pytest.mark.parametrize("undo", [False, True])
@pytest.mark.parametrize("correction", ["-", "s"])
def test_live_break_correction_keeps_automatic_counts(workspace, monkeypatch, correction, undo):
    import cv2

    import juggletrack.pipeline.live as live
    from juggletrack.cli import app

    sim, _, dets, tmp = workspace
    video = tmp / "with-break.mp4"
    write_test_video(video, n_frames=sim.detections[-1].frame_idx + 180, fps=30.0)
    command = ["live", str(video), "--detections", str(dets)]
    baseline = runner.invoke(app, [*command, "--no-display", "--out", str(tmp)])
    assert baseline.exit_code == 0, baseline.output
    automatic = json.loads((tmp / "live_session.json").read_text())
    counts = [record["catches"] for record in automatic["primary_runs"]["records"]]
    assert counts[-1] > 0

    lines = []
    frame_lines = []
    keys = [ord(correction), ord("u")] if undo else [ord(correction)]

    def press(delay):
        in_break = any(line.startswith("Best primary run:") for line in frame_lines)
        lines.extend(frame_lines)
        frame_lines.clear()
        if keys and in_break:
            return keys.pop(0)
        return -1

    monkeypatch.setattr(live, "draw_live_text", lambda frame, large, lines: frame_lines.extend(lines))
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "waitKeyEx", press)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    result = runner.invoke(app, [*command, "--display", "--out", str(tmp)])
    assert result.exit_code == 0, result.output
    assert not keys
    report = json.loads((tmp / "live_session.json").read_text())
    practice = report.pop("practice", None)
    del report["last_analysis_ms"], automatic["last_analysis_ms"]
    assert report == automatic
    total = automatic["catches_total"]
    assert f"{total} catches," in result.output
    assert f"Primary runs: last {counts[-1]} catches, best {max(counts)} catches" in result.output
    assert any(line.startswith(f"Practice {total - 1} ") for line in lines)
    adjusted = [*counts[:-1], counts[-1] - 1]
    edited = f"catches {counts[-1]} (corrected to {adjusted[-1]})  no drop seen"
    assert (edited in result.output) == (correction == "s" and not undo)
    if correction == "s":
        recent = ", ".join(str(count) for count in adjusted[-5:])
        assert any("[s]" in line for line in lines)
        assert f"Practice runs: {recent}  best {max(adjusted)}" in lines
    if undo:
        assert practice is None
        assert "Practice total" not in result.output
    elif correction == "s":
        assert practice == {
            "catches_total": total - 1, "manually_removed": 1, "primary_run_catches": adjusted,
        }
        assert (
            f"Practice runs: last {adjusted[-1]} catches, best {max(adjusted)} catches"
            in result.output
        )
    else:
        assert practice == {"catches_total": total - 1, "manually_removed": 1}
    if not undo:
        assert f"Practice total: {total - 1} catches" in result.output
    if undo or correction == "-":
        assert "Practice runs" not in result.output


def test_live_review_score_corrects_a_drop_first_reported_at_shutdown(tmp_path, monkeypatch):
    import cv2

    from juggletrack.cli import app

    sim = simulate_cascade(n_throws=12, drop_at_throw=11, seed=1)
    video, dets = tmp_path / "short.mp4", tmp_path / "dets.jsonl"
    frames = max(d.frame_idx for d in sim.detections) + 1
    write_test_video(video, n_frames=frames, fps=30.0)
    save_detections_jsonl(sim.detections, dets)
    screens = []
    keys = iter([ord("d"), ord("u"), ord("d"), 13])

    def show(title, image):
        if title == "juggletrack score":
            screens.append(image.tobytes())

    monkeypatch.setattr(cv2, "imshow", show)
    monkeypatch.setattr(cv2, "waitKeyEx", lambda _: next(keys) if screens else -1)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "destroyWindow", lambda title: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    result = runner.invoke(app, [
        "live", str(video), "--detections", str(dets), "--display", "--review-score",
        "--out", str(tmp_path / "out"), "--drop-timeline", str(tmp_path / "drops.json"),
    ])
    assert result.exit_code == 0, result.output
    assert len(screens) == 4
    assert screens[0] == screens[2] != screens[1] == screens[3]
    report = json.loads((tmp_path / "out/live_session.json").read_text())
    timeline = json.loads((tmp_path / "drops.json").read_text())
    assert [d["phase"] for d in timeline["confirmations"]] == ["finalize"]
    assert report["drops_total"] == report["practice"]["manually_removed_drops"] == 1
    assert report["practice"]["drops_total"] == 0
    assert report["practice"]["catches_total"] == report["catches_total"]
    assert "Practice drops: 0 (1 manually removed)" in result.output


def test_live_review_score_records_an_added_missed_drop(tmp_path, monkeypatch):
    import cv2

    from juggletrack.cli import app

    sim = simulate_cascade(n_throws=12, seed=1)
    video, dets = tmp_path / "missed-drop.mp4", tmp_path / "missed-drop-dets.jsonl"
    frames = max(d.frame_idx for d in sim.detections) + 1
    write_test_video(video, n_frames=frames, fps=30.0)
    save_detections_jsonl(sim.detections, dets)
    keys = iter([ord("a"), ord("u"), ord("a"), 13])
    screens = []

    def show(title, image):
        if title == "juggletrack score":
            screens.append(image)

    monkeypatch.setattr(cv2, "imshow", show)
    monkeypatch.setattr(cv2, "waitKeyEx", lambda _: next(keys) if screens else -1)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "destroyWindow", lambda title: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    result = runner.invoke(app, [
        "live", str(video), "--detections", str(dets), "--display", "--review-score",
        "--out", str(tmp_path / "out"),
    ])

    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / "out/live_session.json").read_text())
    assert len(screens) == 4
    assert screens[0].tobytes() == screens[2].tobytes() != screens[1].tobytes()
    assert report["drops_total"] == 0
    assert report["practice"] == {
        "catches_total": report["catches_total"],
        "manually_removed": 0,
        "drops_total": 1,
        "manually_added_drops": 1,
    }
    assert "Practice drops: 1 (1 manually added)" in result.output


def test_live_review_score_requires_a_display():
    from juggletrack.cli import app

    result = runner.invoke(app, ["live", "--review-score", "--no-display"])
    assert result.exit_code == 2
    assert "requires a display" in plain(result.output)


@pytest.mark.parametrize("undo", [False, True])
def test_live_drop_correction_keeps_automatic_counts(tmp_path, monkeypatch, undo):
    import cv2

    import juggletrack.pipeline.live as live
    from juggletrack.cli import app

    sim = simulate_cascade(n_throws=12, drop_at_throw=11, seed=1)
    video, dets = tmp_path / "drop-with-idle-tail.mp4", tmp_path / "drop-dets.jsonl"
    write_test_video(video, n_frames=max(d.frame_idx for d in sim.detections) + 180, fps=30.0)
    save_detections_jsonl(sim.detections, dets)
    command = ["live", str(video), "--detections", str(dets), "--catch-events"]

    baseline = runner.invoke(app, [*command, "--no-display", "--out", str(tmp_path / "automatic")])
    assert baseline.exit_code == 0, baseline.output
    automatic = json.loads((tmp_path / "automatic" / "live_session.json").read_text())
    assert automatic["drops_total"] == 1

    lines = []
    frame_lines = []
    keys = [ord("d"), ord("u")] if undo else [ord("d")]

    def press(_delay):
        idle_after_drop = any(
            line.startswith("runs ") and "drops seen 1" in line for line in frame_lines
        )
        lines.extend(frame_lines)
        frame_lines.clear()
        # The late idle tail makes this a correction after the automatic drop.
        if keys and idle_after_drop:
            return keys.pop(0)
        return -1

    monkeypatch.setattr(live, "draw_live_text", lambda frame, large, lines: frame_lines.extend(lines))
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "waitKeyEx", press)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    result = runner.invoke(app, [*command, "--display", "--out", str(tmp_path / "display")])
    assert result.exit_code == 0, result.output
    assert not keys
    report = json.loads((tmp_path / "display" / "live_session.json").read_text())
    practice = report.pop("practice", None)
    del report["last_analysis_ms"], automatic["last_analysis_ms"]
    assert report == automatic
    assert "[d] drop -1" in lines
    assert "Practice drops 0" in lines
    assert "[u] undo drop edit" in lines
    if undo:
        assert practice is None
        assert "Practice drops:" not in result.output
    else:
        assert practice == {
            "catches_total": automatic["catches_total"],
            "manually_removed": 0,
            "drops_total": 0,
            "manually_removed_drops": 1,
        }
        assert "Practice drops: 0 (1 manually removed)" in result.output


@pytest.mark.parametrize("undos, expected", [
    (0, {"catches_total": 7, "manually_removed": 2, "drops_total": 0,
         "manually_removed_drops": 1, "primary_run_catches": [4, 3]}),
    (2, {"catches_total": 8, "manually_removed": 1, "primary_run_catches": [4, 4]}),
])
def test_live_corrections_stay_on_their_streak_when_late_catches_arrive(
    tmp_path, monkeypatch, undos, expected,
):
    """The last landing of each streak is found only after the juggler corrected that streak."""
    import cv2

    import juggletrack.pipeline.live as live
    from juggletrack.cli import app
    from juggletrack.pipeline import realtime

    first = [_flight(i, 1 + 0.5 * i, 2 + 0.5 * i) for i in range(5)]
    second = [_flight(10 + i, 6.1 + i, 7.1 + i) for i in range(4)]
    events_from_arcs = realtime._events_from_arcs

    def analysis(window, *_args, **_kwargs):
        now = window[-1].t
        found = (first if now > 9.5 else first[:-1]) + (second if now > 12.5 else second[:-1])
        return SessionResult(arcs=[a for a in found if a.t_end <= now], hand_line_y=HAND, meta={"t_last": now})

    monkeypatch.setattr(realtime, "analyze_detections", analysis)
    monkeypatch.setattr(realtime, "_events_from_arcs", lambda *args, **kwargs: events_from_arcs(
        *args, **kwargs).model_copy(update={"drops": [DropEvent(t=3.2, x=0.5, arc_id=None)]}))

    video, dets = tmp_path / "two-streaks.mp4", tmp_path / "clock.jsonl"
    write_test_video(video, n_frames=435, fps=30.0)
    save_detections_jsonl(
        [Detection(frame_idx=i, t=i / 30, x=0.5, y=0.5, w=0.02, h=0.02, conf=0.9) for i in range(435)], dets,
    )
    steps = [("history: 4", "s"), ("[d] drop -1", "d"), ("history: 5, 3", "s")] + [("history: 5, 4", "u")] * undos
    frame_lines, corrected = [], []

    def press(_delay):
        idle = any(line.startswith("Best primary run:") for line in frame_lines)
        corrected.extend(line for line in frame_lines if line.startswith("Practice runs:"))
        ready = steps and idle and steps[0][0] in frame_lines
        frame_lines.clear()
        return ord(steps.pop(0)[1]) if ready else -1

    monkeypatch.setattr(live, "draw_live_text", lambda frame, large, lines: frame_lines.extend(lines))
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "waitKeyEx", press)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    result = runner.invoke(app, [
        "live", str(video), "--detections", str(dets), "--display", "--out", str(tmp_path / "out"),
    ])
    assert result.exit_code == 0, result.output
    assert not steps

    shown = [line for line, _ in groupby(corrected)]
    assert shown[:5] == [
        "Practice runs: 3  best 3", "Practice runs: 4  best 4", "Practice runs: 4, 3  best 4",
        "Practice runs: 4, 2  best 4", "Practice runs: 4, 3  best 4",
    ]
    report = json.loads((tmp_path / "out" / "live_session.json").read_text())
    assert [r["catches"] for r in report["primary_runs"]["records"]] == [5, 4]
    assert (report["catches_total"], report["drops_total"]) == (9, 1)
    assert report["practice"] == expected
