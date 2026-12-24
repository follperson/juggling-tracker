import json

import pytest
import yaml
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.dataset import assemble_dataset
from juggletrack.data.training_check import check_training_data
from tests.test_dataset import make_coco_source

AUDITED = """[lab]
audited = 2026-01-01
[new]
title = "nobody has looked at these labels"
[bad]
audited = 2026-01-01
rejected = "every tenth box is wrong"
"""


@pytest.fixture
def build(tmp_path):
    """Write a dataset from (split, recording, source, labels of its pictures)."""
    sources = tmp_path / "sources.toml"
    sources.write_text(AUDITED)

    def _build(*recordings, **extra):
        origins = {}
        for split, name, source, labels in recordings:
            for kind in ("images", "labels"):
                (tmp_path / kind / split).mkdir(parents=True, exist_ok=True)
            origins[f"{name}_"] = {"recording": name, "source": source, **extra.get(name, {})}
            for i, label in enumerate(labels):
                (tmp_path / "images" / split / f"{name}_{i}.jpg").touch()
                if label is not None:
                    (tmp_path / "labels" / split / f"{name}_{i}.txt").write_text(label)
        (tmp_path / "recordings.json").write_text(json.dumps(origins))
        data = tmp_path / "data.yaml"
        data.write_text(yaml.safe_dump(
            {"path": str(tmp_path), "train": "images/train", "val": "images/val"}))
        return check_training_data(data, sources=sources, min_ball_free=0.25)

    return _build


BALL = "0 0.5 0.5 0.1 0.1\n"
GOOD = ("train", "a", "lab", [BALL, BALL, BALL, ""])
VAL = ("val", "b", "lab", [BALL])


def test_a_good_list_has_no_problems(build):
    assert build(GOOD, VAL) == []


def test_a_source_nobody_audited_is_named(build):
    [problem] = build(GOOD, ("train", "c", "new", ["", BALL]), ("val", "b", "other", [BALL]))
    assert "never audited: new, other" in problem


def test_a_source_rejected_after_its_audit_is_named_with_the_reason(build):
    [problem] = build(GOOD, ("train", "c", "bad", ["", BALL]), VAL)
    assert "rejected after an audit: bad (every tenth box is wrong)" in problem


def test_a_recording_in_both_splits_is_named(build):
    [problem] = build(GOOD, ("val", "a", "lab", [BALL]))
    assert "both train and val: a" in problem


def test_a_test_recording_is_refused(build):
    [problem] = build(GOOD, VAL, a={"test": True})
    assert "test recordings in use: a" in problem


def test_too_few_pictures_without_a_ball(build):
    [problem] = build(("train", "a", "lab", [BALL] * 4 + [""]), VAL)
    assert "20.0% of the training pictures show no ball" in problem


def test_a_missing_label_file_does_not_count_as_ball_free(build):
    unlabelled, share = build(("train", "a", "lab", [BALL, BALL, BALL, None]), VAL)
    assert "no label file for a_3.jpg" in unlabelled
    assert "0.0% of the training pictures" in share


def test_a_picture_of_unknown_origin_is_named(build, tmp_path):
    build(GOOD, VAL)
    (tmp_path / "images/train/stray_1.jpg").touch()
    (tmp_path / "labels/train/stray_1.txt").write_text("")
    [problem] = check_training_data(
        tmp_path / "data.yaml", sources=tmp_path / "sources.toml", min_ball_free=0.25)
    assert "no recording known for stray_1.jpg" in problem


def test_a_text_list_counts_repeated_pictures(build, tmp_path):
    build(GOOD, VAL)
    pictures = [str(tmp_path / f"images/train/a_{i}.jpg") for i in (0, 1, 2, 2, 2, 3)]
    (tmp_path / "train.txt").write_text("\n".join(pictures) + "\n")
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(tmp_path), "train": "train.txt", "val": "images/val"}))
    [problem] = check_training_data(
        tmp_path / "data.yaml", sources=tmp_path / "sources.toml", min_ball_free=0.25)
    assert "16.7%" in problem


def test_an_assembled_dataset_names_its_unaudited_sources(tmp_path):
    sources = [make_coco_source(tmp_path / "src", name, 2) for name in ("clip-a", "clip-b")]
    (sources[0] / "manifest.json").write_text(json.dumps({"training_source": "meschke"}))
    assemble_dataset(sources, tmp_path / "out")
    problems = check_training_data(tmp_path / "out" / "data.yaml", min_ball_free=0)
    assert problems == ["labels never audited: clip-b (see docs/training-data.md)"]


def test_train_stops_before_training_on_unchecked_data(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("juggletrack.train.finetune.train_detector",
                        lambda data, **kw: calls.append(data) or tmp_path / "best.pt")
    data = tmp_path / "data.yaml"
    data.write_text("train: images/train\nval: images/val\n")
    refused = CliRunner().invoke(app, ["train", str(data)])
    assert refused.exit_code == 1 and "recordings.json is missing" in refused.output
    assert calls == []
    assert CliRunner().invoke(app, ["train", str(data), "--skip-data-check"]).exit_code == 0
    assert calls == [data]
