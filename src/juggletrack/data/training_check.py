"""Check a training list before a detector learns from it.

`recordings.json` beside `data.yaml` says where each picture comes from. It
maps the start of a picture's file name to its recording and source:
`{"clip-a_": {"recording": "clip-a", "source": "meschke"}}`. The longest match
wins. `"test": true` marks a recording that no training may touch.

Paths are read the way Ultralytics reads them. A picture that training would
see and this check would not is worse than no check.

`training_sources.toml` holds the label audit of each source. See
docs/training-data.md.
"""
from __future__ import annotations

import glob
import json
import tomllib
from collections import defaultdict
from pathlib import Path

import yaml

RECORDINGS = "recordings.json"
SOURCES = Path(__file__).with_name("training_sources.toml")
MIN_BALL_FREE = 0.02
# ultralytics.data.utils.IMG_FORMATS. A copy, because importing it loads torch.
_IMAGES = {
    ".avif", ".bmp", ".dng", ".heic", ".heif", ".jp2", ".jpeg", ".jpg", ".mpo", ".png", ".tif",
    ".tiff", ".webp",
}


def _pictures(root: Path, entry: str | list[str]) -> list[Path]:
    """Pictures of one split, with repeats: folders, or text files of paths.

    A line that starts with `./` is relative to its text file, any other
    relative line to the working directory.
    """
    found = []
    for item in [entry] if isinstance(entry, str) else entry:
        path = (root / item).resolve()
        if not path.exists() and item.startswith("../"):
            path = (root / item[3:]).resolve()
        if path.is_dir():
            found += glob.glob(f"{glob.escape(str(path))}/**/*.*", recursive=True)
        else:
            lines = path.read_text().strip().splitlines()
            found += [path.parent / line if line.startswith("./") else line for line in lines]
    return sorted(p for p in map(Path, found) if p.suffix.lower() in _IMAGES)


def _label(picture: Path) -> Path:
    """The label file Ultralytics reads: the last `/images/` becomes `/labels/`."""
    return Path("/labels/".join(str(picture).rsplit("/images/", 1))).with_suffix(".txt")


def _exists(picture: Path) -> bool:
    """False for a missing or empty file and a dangling link: training drops those silently."""
    try:
        return picture.stat().st_size > 0
    except OSError:
        return False


def _is_origin(origin) -> bool:
    return (
        isinstance(origin, dict)
        and set(origin) <= {"recording", "source", "test"}
        and all(isinstance(origin.get(key, "-"), str) for key in ("recording", "source"))
        and bool(origin.get("recording"))
    )


def _some(items) -> str:
    items = sorted(map(str, items))
    more = f" and {len(items) - 3} more" if len(items) > 3 else ""
    return ", ".join(items[:3]) + more


def check_training_data(
    data_yaml: str | Path, *, sources: Path = SOURCES, min_ball_free: float = MIN_BALL_FREE,
) -> list[str]:
    """Return what is wrong with a training list; an empty list means it passes."""
    data_yaml = Path(data_yaml)
    config = yaml.safe_load(data_yaml.read_text()) or {}
    known_path = data_yaml.with_name(RECORDINGS)
    if not known_path.exists():
        return [
            f"{known_path} is missing, so no picture can be traced to its recording: build the "
            "dataset again with assemble_dataset, or write the file (see docs/training-data.md)"
        ]
    known = json.loads(known_path.read_text())
    if not isinstance(known, dict):
        return [f"{known_path} must map the start of each file name to its recording"]
    if malformed := [name for name, origin in known.items() if not _is_origin(origin)]:
        return [
            f"{known_path}: wrong entry for {_some(malformed)}. An entry names a recording, and "
            "besides that only a source and a test mark"
        ]
    prefixes = sorted(known, key=len, reverse=True)
    test_recordings = {origin["recording"] for origin in known.values() if origin.get("test")}
    audits = tomllib.loads(sources.read_text())

    root = Path(config.get("path") or data_yaml.parent)
    validation = config["val"] if "val" in config else config.get("validation")
    entries = {"train": config.get("train"), "val": validation}
    try:
        splits = {split: _pictures(root, entry) for split, entry in entries.items() if entry}
    except FileNotFoundError as error:
        return [f"{error.filename}, named in {data_yaml}, does not exist"]
    if empty := [split for split in entries if not splits.get(split)]:
        return [f"{data_yaml} names no pictures for {_some(empty)}"]
    # A build with one recording validates on its own training pictures. That is
    # a smoke test, and data/dataset.py documents it.
    validates_on_train = set(splits["val"]) == set(splits["train"])
    if validates_on_train:
        del splits["val"]

    problems = []
    unknown, absent, unlabelled, unaudited, rejected, held_back = (set() for _ in range(6))
    splits_of = defaultdict(set)
    # Files, not names: a repeated picture or a second link to it teaches no new background.
    present, ball_free = set(), set()
    for split, pictures in splits.items():
        for picture in pictures:
            prefix = next((p for p in prefixes if picture.name.startswith(p)), None)
            if prefix is None:
                unknown.add(picture.name)
            else:
                origin = known[prefix]
                splits_of[origin["recording"]].add(split)
                source = origin.get("source", f"{origin['recording']} (no training_source named)")
                audit = audits.get(source, {})
                if not audit.get("audited"):
                    unaudited.add(source)
                elif audit.get("rejected"):
                    rejected.add(f"{source} ({audit['rejected']})")
                if origin["recording"] in test_recordings:
                    held_back.add(origin["recording"])
            if not _exists(picture):
                absent.add(picture.name)
                continue
            if split == "train":
                present.add(picture.resolve())
            label = _label(picture)
            if not label.exists():
                unlabelled.add(picture.name)
            elif split == "train" and not label.read_text().strip():
                ball_free.add(picture.resolve())

    if unknown:
        problems.append(f"no recording known for {_some(unknown)}: add them to {known_path}")
    if unaudited:
        problems.append(f"labels never audited: {_some(unaudited)} (see docs/training-data.md)")
    if rejected:
        problems.append(f"rejected after an audit: {_some(rejected)}")
    if held_back:
        problems.append(f"test recordings in use: {_some(held_back)}")
    if both := {recording for recording, used in splits_of.items() if len(used) > 1}:
        problems.append(f"recordings in both train and val: {_some(both)}")
    if validates_on_train and len(splits_of) > 1:
        problems.append(f"train and val are the same pictures, of {len(splits_of)} recordings")
    if absent:
        problems.append(f"missing or empty picture files: {_some(absent)}")
    if unlabelled:
        problems.append(
            f"no label file for {_some(unlabelled)}: training would read them as pictures "
            "without a ball. Write an empty file if that is true"
        )
    if present and len(ball_free) / len(present) < min_ball_free:
        problems.append(
            f"{len(ball_free)} of {len(present)} different training pictures show no ball "
            f"({len(ball_free) / len(present):.1%}), at least {min_ball_free:.0%} should"
        )
    return problems
