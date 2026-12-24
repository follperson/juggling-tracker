"""Check a training list before a detector learns from it.

`recordings.json` beside `data.yaml` says where each picture comes from. It
maps the start of a picture's file name to its recording and source:
`{"clip-a_": {"recording": "clip-a", "source": "meschke"}}`. The longest match
wins. `"test": true` marks a recording that no training may touch.

`training_sources.toml` holds the label audit of each source. See
docs/training-data.md.
"""
from __future__ import annotations

import json
import tomllib
from collections import defaultdict
from pathlib import Path

import yaml

RECORDINGS = "recordings.json"
SOURCES = Path(__file__).with_name("training_sources.toml")
MIN_BALL_FREE = 0.04
_IMAGES = {".jpg", ".jpeg", ".png"}


def _pictures(root: Path, entry: str) -> list[Path]:
    """Pictures of one split, with repeats: a folder, or a text file of paths."""
    path = root / entry
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.suffix.lower() in _IMAGES)
    lines = path.read_text().splitlines()
    return [path.parent / line.strip() for line in lines if line.strip()]


def _label(picture: Path) -> Path:
    """The label file Ultralytics reads: the last `images` folder becomes `labels`."""
    parts = list(picture.parts)
    if "images" in parts:
        parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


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
    root = data_yaml.parent / config.get("path", ".")
    known_path = data_yaml.with_name(RECORDINGS)
    if not known_path.exists():
        return [f"{known_path} is missing, so no picture can be traced to its recording"]
    known = json.loads(known_path.read_text())
    prefixes = sorted(known, key=len, reverse=True)
    audits = tomllib.loads(sources.read_text())

    # A build with one recording validates on its own training pictures. That is
    # a smoke test, and data/dataset.py documents it.
    splits = {"train": _pictures(root, config["train"])}
    if config["val"] != config["train"]:
        splits["val"] = _pictures(root, config["val"])

    problems = []
    unknown, unlabelled, unaudited, rejected, held_back = (set() for _ in range(5))
    splits_of = defaultdict(set)
    ball_free = 0
    for split, pictures in splits.items():
        for picture in pictures:
            prefix = next((p for p in prefixes if picture.name.startswith(p)), None)
            if prefix is None:
                unknown.add(picture.name)
            else:
                origin = known[prefix]
                splits_of[origin["recording"]].add(split)
                audit = audits.get(origin["source"], {})
                if "audited" not in audit:
                    unaudited.add(origin["source"])
                elif "rejected" in audit:
                    rejected.add(f"{origin['source']} ({audit['rejected']})")
                if origin.get("test"):
                    held_back.add(origin["recording"])
            label = _label(picture)
            if not label.exists():
                unlabelled.add(picture.name)
            elif split == "train" and not label.read_text().strip():
                ball_free += 1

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
    if unlabelled:
        problems.append(
            f"no label file for {_some(unlabelled)}: training would read them as pictures "
            "without a ball. Write an empty file if that is true"
        )
    share = ball_free / len(splits["train"]) if splits["train"] else 0.0
    if share < min_ball_free:
        problems.append(
            f"{share:.1%} of the training pictures show no ball, at least {min_ball_free:.0%} should"
        )
    return problems
