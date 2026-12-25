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


def _some(items) -> str:
    items = sorted(map(str, items))
    more = f" and {len(items) - 3} more" if len(items) > 3 else ""
    return ", ".join(items[:3]) + more


def check_training_data(
    data_yaml: str | Path, *, sources: Path = SOURCES, min_ball_free: float = MIN_BALL_FREE,
) -> list[str]:
    """Return what is wrong with a training list; an empty list means it passes."""
    data_yaml = Path(data_yaml)
    config = yaml.safe_load(data_yaml.read_text())
    known_path = data_yaml.with_name(RECORDINGS)
    if not known_path.exists():
        return [
            f"{known_path} is missing, so no picture can be traced to its recording: build the "
            "dataset again with assemble_dataset, or write the file (see docs/training-data.md)"
        ]
    known = json.loads(known_path.read_text())
    prefixes = sorted(known, key=len, reverse=True)
    test_recordings = {origin["recording"] for origin in known.values() if origin.get("test")}
    audits = tomllib.loads(sources.read_text())

    root = Path(config.get("path") or data_yaml.parent)
    entries = {"train": config.get("train"), "val": config.get("val") or config.get("validation")}
    try:
        splits = {split: _pictures(root, entry) for split, entry in entries.items() if entry}
    except FileNotFoundError as error:
        return [f"{error.filename}, named in {data_yaml}, does not exist"]
    if empty := [split for split in entries if not splits.get(split)]:
        return [f"{data_yaml} names no pictures for {_some(empty)}"]
    # A build with one recording validates on its own training pictures. That is
    # a smoke test, and data/dataset.py documents it.
    validates_on_train = splits["val"] == splits["train"]
    if validates_on_train:
        del splits["val"]

    problems = []
    unknown, unlabelled, unaudited, rejected, held_back = (set() for _ in range(5))
    splits_of = defaultdict(set)
    ball_free = set()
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
                if "audited" not in audit:
                    unaudited.add(source)
                elif "rejected" in audit:
                    rejected.add(f"{source} ({audit['rejected']})")
                if origin["recording"] in test_recordings:
                    held_back.add(origin["recording"])
            label = _label(picture)
            if not label.exists():
                unlabelled.add(picture.name)
            elif split == "train" and not label.read_text().strip():
                ball_free.add(picture)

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
    if unlabelled:
        problems.append(
            f"no label file for {_some(unlabelled)}: training would read them as pictures "
            "without a ball. Write an empty file if that is true"
        )
    # A repeated picture counts once: showing it again teaches no new background.
    share = len(ball_free) / len(set(splits["train"]))
    if share < min_ball_free:
        problems.append(
            f"{share:.1%} of the different training pictures show no ball, at least "
            f"{min_ball_free:.0%} should"
        )
    return problems
