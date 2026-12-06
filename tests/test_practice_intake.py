import hashlib
import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.practice_intake import intake_practice_video


def _video(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (64, 48))
    assert writer.isOpened()
    for i in range(4):
        writer.write(np.zeros((48, 64, 3), dtype="uint8"))
    writer.release()
    return path


def test_intake_copies_bytes_and_records_explicit_use(tmp_path):
    source = _video(tmp_path / "clip.mp4")
    out = tmp_path / "private"
    report = intake_practice_video(
        source, out, creator_group="person-a", session_group="session-1",
        source_kind="camera-original", continuity="continuous",
        allowed_use=["private-review", "training"],
    )
    stored = out / report["video"]["filename"]
    assert stored.read_bytes() == source.read_bytes()
    assert report["video"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert report["video"]["decoded_frame_count"] == 4
    assert report["video"]["displayed_dimensions_px"] == {"width": 64, "height": 48}
    assert report["allowed_uses"] == ["private-review", "training"]
    assert "consent" not in json.dumps(report).lower()
    assert "source_path" not in report["video"]
    assert "permission_note" not in report
    assert report["creator_group"] == "person-a"
    assert (out.stat().st_mode & 0o777) == 0o700


def test_intake_keeps_original_when_native_pts_unavailable(tmp_path, monkeypatch):
    source = _video(tmp_path / "clip.mp4")
    monkeypatch.setattr("juggletrack.data.review._source_frame_pts",
                        lambda _path: (_ for _ in ()).throw(ValueError("no pts")))
    report = intake_practice_video(
        source, tmp_path / "private", creator_group="p", session_group="s",
        source_kind="unknown", continuity="unknown", allowed_use=["private-evaluation"],
    )
    assert report["video"]["native_pts_clock"] == {
        "available": False, "basis": "unavailable", "reason": "native_pts_unavailable"
    }
    assert (tmp_path / "private" / "original.mp4").read_bytes() == source.read_bytes()


def test_cli_refuses_existing_destination_and_bad_video(tmp_path):
    video = _video(tmp_path / "clip.mp4")
    out = tmp_path / "already"
    out.mkdir()
    args = ["practice-intake", str(video), "--out", str(out), "--creator-group", "p",
            "--session-group", "s", "--source-kind", "unknown", "--continuity", "unknown",
            "--allowed-use", "training"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code != 0
    assert out.is_dir() and not list(out.iterdir())

    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    bad_args = ["practice-intake", str(bad), "--out", str(tmp_path / "failed"), *args[4:]]
    result = CliRunner().invoke(app, bad_args)
    assert result.exit_code != 0
    assert not (tmp_path / "failed").exists()


def test_function_rejects_invalid_values_and_normalizes_aliases(tmp_path):
    source = _video(tmp_path / "clip.mp4")
    base = dict(source_kind="unknown", continuity="unknown", allowed_use=["training"])
    for update in (
        {"source_kind": "guess"}, {"continuity": "edited?"},
        {"allowed_use": ["public-release"]}, {"allowed_use": []},
        {"allowed_use": ["training", "training"]},
    ):
        with pytest.raises(ValueError):
            intake_practice_video(source, tmp_path / "rejected", creator_group="p",
                                  session_group="s", **(base | update))
        assert not (tmp_path / "rejected").exists()

    report = intake_practice_video(source, tmp_path / "normalized", creator_group="  person-a ",
                                   session_group=" session-1 ", **base)
    assert (report["creator_group"], report["session_group"]) == ("person-a", "session-1")
    with pytest.raises(ValueError, match="new"):
        intake_practice_video(source, tmp_path / "normalized", creator_group="p", session_group="s",
                              **base)
    with pytest.raises(ValueError, match="regular video"):
        intake_practice_video(tmp_path / "missing.mp4", tmp_path / "missing-out", creator_group="p",
                              session_group="s", **base)


def test_source_mutation_during_intake_aborts_and_cleans_partial_output(tmp_path, monkeypatch):
    source = _video(tmp_path / "clip.mp4")
    from juggletrack.data import review

    original_pts = review._source_frame_pts

    def mutate_after_probe(path):
        pts = original_pts(path)
        source.write_bytes(source.read_bytes() + b"changed")
        return pts

    monkeypatch.setattr(review, "_source_frame_pts", mutate_after_probe)
    out = tmp_path / "mutated"
    with pytest.raises(ValueError, match="source changed"):
        intake_practice_video(source, out, creator_group="p", session_group="s",
                              source_kind="unknown", continuity="unknown",
                              allowed_use=["training"])
    assert not out.exists()

    source = _video(tmp_path / "cli-clip.mp4")

    def cli_mutate_after_probe(path):
        pts = original_pts(path)
        source.write_bytes(source.read_bytes() + b"changed")
        return pts

    monkeypatch.setattr(review, "_source_frame_pts", cli_mutate_after_probe)
    cli_out = tmp_path / "cli-mutated"
    result = CliRunner().invoke(app, ["practice-intake", str(source), "--out", str(cli_out),
                                      "--creator-group", "p", "--session-group", "s",
                                      "--source-kind", "unknown", "--continuity", "unknown",
                                      "--allowed-use", "training"])
    assert result.exit_code != 0
    assert not cli_out.exists()


def test_cli_rejects_duplicate_missing_and_invalid_allowed_use(tmp_path):
    source = _video(tmp_path / "clip.mp4")
    common = ["practice-intake", str(source), "--creator-group", "  alias  ",
              "--session-group", "session", "--source-kind", "unknown",
              "--continuity", "unknown"]
    runner = CliRunner()
    for i, uses in enumerate(([], ["training", "training"], ["nope"])):
        out = tmp_path / f"cli-{i}"
        args = [*common, "--out", str(out), *[part for use in uses for part in
                                               ("--allowed-use", use)]]
        result = runner.invoke(app, args)
        assert result.exit_code != 0
        assert not out.exists()
    invalid_kind = runner.invoke(app, [*common[:common.index("--source-kind") + 1], "bad",
                                       *common[common.index("--source-kind") + 2:], "--out",
                                       str(tmp_path / "bad-kind"), "--allowed-use", "training"])
    assert invalid_kind.exit_code != 0
    assert not (tmp_path / "bad-kind").exists()
