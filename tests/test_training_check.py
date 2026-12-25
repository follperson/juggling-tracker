import json

import pytest
import yaml
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data import training_check
from juggletrack.data.dataset import assemble_dataset
from juggletrack.data.training_check import MIN_BALL_FREE, SOURCES, check_training_data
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
def root(tmp_path):
    """The dataset folder. Its parent is also called `images`, as real ones can be."""
    path = tmp_path / "images" / "set"
    path.mkdir(parents=True)
    (path / "sources.toml").write_text(AUDITED)
    return path


@pytest.fixture
def check(root):
    """Check the dataset, with some keys of data.yaml changed."""
    def _check(floor=0.25, without=None, **config):
        config = {"path": str(root), "train": "images/train", "val": "images/val", **config}
        config.pop(without, None)
        (root / "data.yaml").write_text(yaml.safe_dump(config))
        return check_training_data(
            root / "data.yaml", sources=root / "sources.toml", min_ball_free=floor)
    return _check


@pytest.fixture
def build(root, check):
    """Write a dataset from (split, recording, source, labels of its pictures) and check it."""
    def _build(*recordings, floor=0.25, **extra):
        origins = {}
        for split, name, source, labels in recordings:
            for kind in ("images", "labels"):
                (root / kind / split).mkdir(parents=True, exist_ok=True)
            origins[f"{name}_"] = {"recording": name, "source": source, **extra.get(name, {})}
            for i, label in enumerate(labels):
                (root / "images" / split / f"{name}_{i}.jpg").write_bytes(b"picture")
                if label is not None:
                    (root / "labels" / split / f"{name}_{i}.txt").write_text(label)
        (root / "recordings.json").write_text(json.dumps(origins))
        return check(floor)

    return _build


BALL = "0 0.5 0.5 0.1 0.1\n"
GOOD = ("train", "a", "lab", [BALL, BALL, BALL, ""])
VAL = ("val", "b", "lab", [BALL])


def test_a_good_list_has_no_problems(build):
    assert build(GOOD, VAL) == []


def test_a_source_nobody_audited_is_named(build):
    [problem] = build(GOOD, ("train", "c", "new", ["", BALL]), ("val", "b", "other", [BALL]))
    assert "never audited: new, other" in problem


@pytest.mark.parametrize("split", ["train", "val"])
def test_a_source_rejected_after_its_audit_is_named_with_the_reason(build, split):
    [problem] = build(GOOD, (split, "c", "bad", ["", BALL]), VAL)
    assert "rejected after an audit: bad (every tenth box is wrong)" in problem


def test_a_recording_in_both_splits_is_named(build):
    [problem] = build(GOOD, ("val", "a", "lab", [BALL]))
    assert "both train and val: a" in problem


def test_the_longest_matching_name_decides_the_recording(build):
    assert build(GOOD, ("val", "a_2", "lab", [BALL])) == []


@pytest.mark.parametrize("name", ["a", "b"])
def test_a_test_recording_is_refused_in_either_split(build, name):
    [problem] = build(GOOD, VAL, **{name: {"test": True}})
    assert f"test recordings in use: {name}" in problem


def test_one_marked_entry_marks_the_whole_recording(build):
    [problem] = build(GOOD, VAL, ("train", "a-raw", "lab", []),
                      **{"a-raw": {"recording": "a", "test": True}})
    assert "test recordings in use: a" in problem


def test_validating_on_the_training_pictures_needs_a_single_recording(build, check):
    build(GOOD, VAL)
    assert check(val="images/train") == []
    build(GOOD, ("train", "c", "lab", ["", BALL]), VAL)
    [problem] = check(val="images/train")
    assert "train and val are the same pictures, of 2 recordings" in problem


def test_too_few_pictures_without_a_ball(build):
    [problem] = build(("train", "a", "lab", [BALL] * 4 + [""]), ("val", "b", "lab", ["", ""]))
    assert "1 of 5 different training pictures show no ball (20.0%)" in problem


def test_two_of_a_hundred_without_a_ball_are_enough(build):
    assert build(("train", "a", "lab", [BALL] * 49 + [""]), VAL, floor=MIN_BALL_FREE) == []
    assert len(build(("train", "a", "lab", [BALL] * 50 + [""]), VAL, floor=MIN_BALL_FREE)) == 1


def test_a_missing_label_file_does_not_count_as_ball_free(build):
    unlabelled, share = build(("train", "a", "lab", [BALL, BALL, BALL, None]), VAL)
    assert "no label file for a_3.jpg" in unlabelled
    assert "0 of 4 different training pictures" in share


def test_a_validation_picture_needs_a_label_file_too(build):
    [problem] = build(GOOD, ("val", "b", "lab", [BALL, None]))
    assert "no label file for b_1.jpg" in problem


@pytest.mark.parametrize("damage", ["deleted", "empty", "dangling link"])
def test_a_picture_that_training_cannot_read_does_not_count(build, check, root, damage):
    build(GOOD, VAL)
    (root / "train.txt").write_text("".join(f"./images/train/a_{i}.jpg\n" for i in range(4)))
    picture = root / "images/train/a_3.jpg"  # the only one without a ball
    picture.unlink()
    if damage == "empty":
        picture.touch()
    elif damage == "dangling link":
        picture.symlink_to(root / "moved/a_3.jpg")
    absent, share = check(train="train.txt")
    assert "missing or empty picture files: a_3.jpg" in absent
    assert "0 of 3 different training pictures" in share


def test_a_list_whose_pictures_are_all_gone_fails(build, check, root):
    build(GOOD, VAL)
    (root / "train.txt").write_text("".join(f"./images/train/a_{i}.jpg\n" for i in range(4)))
    for picture in (root / "images/train").iterdir():
        picture.unlink()
    [problem] = check(train="train.txt")
    assert "missing or empty picture files: a_0.jpg, a_1.jpg, a_2.jpg and 1 more" in problem


@pytest.mark.parametrize("split", ["train", "val"])
@pytest.mark.parametrize("name", ["stray.jpg", "STRAY.JPG", "stray.webp", "deep/er/stray.png"])
def test_every_picture_that_training_reads_is_checked(build, check, root, split, name):
    build(GOOD, VAL)
    picture = root / "images" / split / name
    label = (root / "labels" / split / name).with_suffix(".txt")
    for path in (picture, label):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(BALL)
    [problem] = check(floor=0.1)
    assert f"no recording known for {picture.name}" in problem


def test_the_picture_formats_are_those_of_the_trainer():
    from ultralytics.data.utils import IMG_FORMATS

    assert training_check._IMAGES == {f".{suffix}" for suffix in IMG_FORMATS}


def test_pictures_behind_a_linked_folder_are_checked(build, check, root, tmp_path):
    build(GOOD, VAL)
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere/stray.jpg").write_bytes(b"picture")
    (root / "images/train/more").symlink_to(tmp_path / "elsewhere")
    unknown, unlabelled = check(floor=0.1)
    assert "no recording known for stray.jpg" in unknown
    assert "no label file for stray.jpg" in unlabelled


def test_showing_a_picture_again_does_not_raise_the_ball_free_share(build, check, root):
    build(GOOD, VAL)
    for kind, suffix in (("images", "jpg"), ("labels", "txt")):
        (root / kind / f"train/a_4.{suffix}").symlink_to(root / kind / f"train/a_3.{suffix}")
    (root / "train.txt").write_text(
        "".join(f"./images/train/a_{i}.jpg\n" for i in (0, 1, 2, 3, 3, 3, 4)))
    assert check(train="train.txt") == []
    [problem] = check(train="train.txt", floor=0.3)
    assert "1 of 4 different training pictures" in problem


def test_a_smoke_test_may_repeat_its_pictures(build, check, root):
    build(GOOD, VAL)
    (root / "train.txt").write_text(
        "".join(f"./images/train/a_{i}.jpg\n" for i in (0, 1, 2, 3, 3)))
    assert check(train="train.txt", val="images/train") == []


@pytest.mark.parametrize(("folder", "line", "message"), [
    ("..", "set/images/train", None),
    ("../..", "set/images/train", "missing or empty picture files"),
    (".", "images/train", "no label file"),  # training replaces /images/, so it finds none here
])
def test_other_relative_lines_start_in_the_working_directory(
        build, check, root, monkeypatch, folder, line, message):
    build(GOOD, VAL)
    (root / "train.txt").write_text("\n".join(f"{line}/a_{i}.jpg" for i in range(4)) + "\n")
    monkeypatch.chdir(root / folder)
    problems = check(train="train.txt")
    if message is None:
        assert problems == []
    else:
        assert message in problems[0] and "a_0.jpg, a_1.jpg, a_2.jpg and 1 more" in problems[0]


@pytest.mark.parametrize("config", [
    {"path": None},
    {"train": ["images/train"]},
    {"train": "../images/train"},
    {"without": "val", "validation": "images/val"},
])
def test_the_spellings_of_data_yaml_that_training_accepts(build, check, config):
    build(GOOD, VAL)
    assert check(**config) == []


@pytest.mark.parametrize(("config", "message"), [
    ({"val": "images/nowhere"}, "images/nowhere, named in"),
    ({"val": None}, "names no pictures for val"),
    ({"val": None, "validation": "images/val"}, "names no pictures for val"),
    ({"train": "labels/train"}, "names no pictures for train"),
])
def test_a_split_without_pictures_is_named(build, check, config, message):
    build(GOOD, VAL)
    [problem] = check(**config)
    assert message in problem


@pytest.mark.parametrize(("audit", "message"), [
    ("audited = false", "never audited: lab"),
    ("audited = true\nrejected = false", None),
])
def test_the_values_of_the_audit_count(build, root, audit, message):
    (root / "sources.toml").write_text(f"[lab]\n{audit}\n")
    problems = build(GOOD, VAL)
    assert problems == [] if message is None else message in problems[0]


@pytest.mark.parametrize("entry", [
    "a", [], {}, {"source": "lab"}, {"recording": ""}, {"recording": "a", "source": ["lab"]},
    {"recording": "a", "source": "lab", "Test": True},
])
def test_a_wrong_entry_in_recordings_json_is_named(build, check, root, entry):
    build(GOOD, VAL)
    known = json.loads((root / "recordings.json").read_text())
    (root / "recordings.json").write_text(json.dumps({**known, "a_": entry}))
    [problem] = check()
    assert "wrong entry for a_" in problem


def test_recordings_json_must_be_a_mapping(build, check, root):
    build(GOOD, VAL)
    (root / "recordings.json").write_text("[]")
    [problem] = check()
    assert "must map the start of each file name" in problem


def test_an_assembled_dataset_with_ball_free_pictures_passes(tmp_path):
    sources = [make_coco_source(tmp_path / "src", name, 2) for name in ("one", "two")]
    for src in sources:
        (src / "manifest.json").write_text(json.dumps({"training_source": "meschke"}))
        coco = json.loads((src / "annotations.json").read_text())
        coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] == 1]
        (src / "annotations.json").write_text(json.dumps(coco))
    assemble_dataset(sources, tmp_path / "out")
    assert check_training_data(tmp_path / "out/data.yaml") == []


def test_assembly_refuses_directories_whose_pictures_could_be_mixed_up(tmp_path):
    sources = [make_coco_source(tmp_path / "src", name, 1) for name in ("rf", "rf_frame")]
    with pytest.raises(ValueError, match="rf_frame_000000 could come from either directory"):
        assemble_dataset(sources, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_an_assembled_dataset_names_its_unaudited_sources(tmp_path):
    sources = [make_coco_source(tmp_path / "src", name, 2) for name in ("clip-a", "clip-b")]
    (sources[0] / "manifest.json").write_text(json.dumps({"training_source": "meschke"}))
    assemble_dataset(sources, tmp_path / "out")
    problems = check_training_data(tmp_path / "out" / "data.yaml", min_ball_free=0)
    [problem] = problems
    assert "labels never audited: clip-b (no training_source named)" in problem


def test_an_assembled_dataset_carries_recordings_and_test_marks(tmp_path):
    sources = [make_coco_source(tmp_path / "src", name, 2) for name in ("one", "owner", "three")]
    manifest = {"training_source": "meschke", "recording_id": "take-1", "test": True}
    (sources[0] / "manifest.json").write_text(json.dumps(manifest))
    assemble_dataset(sources, tmp_path / "out", recordings={"owner": "take-1"})
    known = json.loads((tmp_path / "out/recordings.json").read_text())
    assert known["one_"] == {"recording": "take-1", "source": "meschke", "test": True}
    assert known["owner_"] == {"recording": "take-1"}  # a folder name is not an audited source
    problems = check_training_data(tmp_path / "out/data.yaml", min_ball_free=0)
    assert "test recordings in use: take-1" in problems


def test_the_shipped_audit_refuses_the_clip_with_the_worst_labels(build, root):
    root.joinpath("sources.toml").write_text(SOURCES.read_text())
    [problem] = build(("train", "a", "one-cycle", ["", BALL]), ("val", "b", "meschke", [BALL]))
    assert "rejected after an audit: one-cycle" in problem


def test_the_command_fails_on_problems_and_names_them(build, root):
    build(("train", "a", "meschke", ["", BALL]), ("val", "b", "owner", [BALL]))
    passed = CliRunner().invoke(app, ["check-training-data", str(root / "data.yaml")])
    assert passed.exit_code == 0 and "training data: OK" in passed.output
    (root / "images/train/stray.jpg").write_bytes(b"picture")
    failed = CliRunner().invoke(app, ["check-training-data", str(root / "data.yaml")])
    assert failed.exit_code == 1 and "no recording known for stray.jpg" in failed.output


def test_train_stops_before_training_on_unchecked_data(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("juggletrack.train.finetune.train_detector",
                        lambda data, **kw: calls.append(data) or tmp_path / "best.pt")
    data = tmp_path / "data.yaml"
    data.write_text("train: images/train\nval: images/val\n")
    refused = CliRunner().invoke(app, ["train", str(data)])
    assert refused.exit_code == 1 and "recordings.json is missing" in refused.output
    assert "Training did not start" in refused.output and "--skip-data-check" in refused.output
    assert calls == []
    assert CliRunner().invoke(app, ["train", str(data), "--skip-data-check"]).exit_code == 0
    assert calls == [data]
