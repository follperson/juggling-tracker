"""Assemble ultralytics-ready datasets from COCO source dirs.

COCO stays canonical (spec: framework-neutral); this derives the YOLO layout.
Split is BY RECORDING — never by frame (spec §6).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import cv2
import yaml

# Confirmed same footage in issue #38; do not infer equivalence from numeric IDs
# alone (e.g. ss6_id_109 is a different recording).
_MESCHKE_DUPLICATES = {"trick_6btransition_id_103", "trick_6btransition_id_109"}
_MESCHKE_RECORDING = "meschke-trick_6btransition_id_103"


def meschke_recording_id(video_path: str | Path) -> str:
    stem = Path(video_path).stem
    return _MESCHKE_RECORDING if stem in _MESCHKE_DUPLICATES else f"meschke-{stem}"


def source_recording_id(src: Path, *, manifest: dict | None = None) -> str:
    """Read exported provenance, with support for the historical issue #38 sources."""
    manifest_path = src / "manifest.json"
    if manifest is None:
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    known_names = {f"meschke-{stem}" for stem in _MESCHKE_DUPLICATES}
    known_pair = src.name in known_names or any(
        isinstance(manifest.get(key), (str, os.PathLike))
        and Path(manifest[key]).stem in _MESCHKE_DUPLICATES
        for key in ("source_video", "source_csv")
    )
    recording = manifest.get("recording_id")
    if recording is not None:
        if not isinstance(recording, str) or not recording.strip():
            raise ValueError(f"invalid recording_id in {manifest_path}")
        if known_pair and recording not in known_names:
            raise ValueError(f"recording_id conflicts with verified Meschke recording: {manifest_path}")
        return _MESCHKE_RECORDING if recording in known_names else recording
    return _MESCHKE_RECORDING if known_pair else src.name


def _recordings_for(sources: list[Path], explicit: dict[str, str]) -> dict[str, str]:
    if any(not isinstance(r, str) or not r.strip() for r in explicit.values()):
        raise ValueError("recordings values must be nonempty strings")
    identity = {src.name: source_recording_id(src) for src in sources}
    # A caller may refer to a recording by the directory name it had before
    # manifests carried an ID, including a known alias absent from this build.
    aliases = {name: key for name, key in identity.items() if name != key}
    aliases.update({key: key for key in set(aliases.values())})
    aliases.update({f"meschke-{stem}": _MESCHKE_RECORDING for stem in _MESCHKE_DUPLICATES})

    overrides: dict[str, str] = {}
    for name, value in explicit.items():
        key = identity[name]
        if key in overrides and overrides[key] != value:
            raise ValueError(f"conflicting recordings for {key}: {overrides[key]}, {value}")
        overrides[key] = value

    def resolve(key: str) -> str:
        visited = set()
        while key in overrides:
            value = overrides[key]
            if value not in aliases:
                return value
            target = aliases[value]
            if target == key:
                return key
            if key in visited:
                raise ValueError(f"cyclic recording references at {key}")
            visited.add(key)
            key = target
        return key

    return {name: resolve(key) for name, key in identity.items()}


def _check_split_images(sources: list[Path], coco_by_source: dict[str, dict],
                        recording_of: dict[str, str], val_recs: set[str]) -> None:
    """Reject exact decoded-image leakage; this does not detect near duplicates.

    Decode once per input image, retaining only hashes and paths rather than
    decoded frames. Include shape in the digest, so differing dimensions do not
    compare equal merely because their flattened pixels match.
    """
    seen: dict[bytes, tuple[bool, Path]] = {}
    for src in sources:
        is_val = recording_of[src.name] in val_recs
        for im in coco_by_source[src.name]["images"]:
            path = src / "images" / im["file_name"]
            pixels = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if pixels is None:
                raise ValueError(f"cannot read image {path}")
            digest = hashlib.sha256(str(pixels.shape).encode())
            digest.update(memoryview(pixels))
            key = digest.digest()
            if key in seen and seen[key][0] != is_val:
                raise ValueError(
                    f"duplicate decoded image across train/val: {seen[key][1]} and {path}; "
                    "group their sources with recordings"
                )
            seen.setdefault(key, (is_val, path))


def assemble_dataset(
    source_dirs: list[Path],
    out_dir: Path,
    *,
    val_fraction: float = 0.2,
    seed: int = 0,
    recordings: dict[str, str] | None = None,
) -> dict:
    """Write a dataset into an empty directory, splitting by recording.

    `recordings` maps a source directory's name to its recording id, so the
    labels, negatives and crops of one recording land on the same side.
    Exported recording provenance and the verified Meschke 103/109 alias pair
    also group sources automatically. Explicit mappings may broaden a group;
    conflicting mappings within a known recording are an error. A source with
    neither provenance nor a mapping is its own recording; unknown keys fail.
    Validation takes the
    `n_val` recordings that rank first by a hash of the seed and the
    recording id, so reordering sources moves nothing and adding one can
    displace at most the recording at the edge of the validation set.

    Reusing a populated output can leave old images in the opposite split.
    Refuse that operation before writing; use a new versioned directory.
    A single recording, however many sources it has, remains useful for
    training smoke tests, but its validation path aliases training and is
    not an accuracy measurement.
    """
    sources = [Path(s) for s in source_dirs]
    if not sources:
        raise ValueError("provide at least one source directory")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1 (exclusive)")
    if (len({s.name for s in sources}) != len(sources)
            or len({s.resolve() for s in sources}) != len(sources)):
        raise ValueError("source directories must have unique names and unique resolved paths")
    unknown = sorted(map(str, set(recordings or {}) - {s.name for s in sources}))
    if unknown:
        raise ValueError(f"recordings keys name no source: {', '.join(unknown)}")

    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"use an empty output directory: {out} already contains data")

    recording_of = _recordings_for(sources, recordings or {})
    rec_ids = set(recording_of.values())
    n_val = min(len(rec_ids) - 1, max(1, round(val_fraction * len(rec_ids))))
    ranked = sorted(rec_ids, key=lambda r: hashlib.sha256(f"{seed}:{r}".encode()).hexdigest())
    val_recs = set(ranked[:n_val])

    # Validate before creating any outputs, including the data.yaml success marker.
    coco_by_source = {s.name: json.loads((s / "annotations.json").read_text()) for s in sources}
    if val_recs:
        _check_split_images(sources, coco_by_source, recording_of, val_recs)

    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {"train_sources": [], "val_sources": [],
             "n_train_images": 0, "n_val_images": 0,
             "n_train_boxes": 0, "n_val_boxes": 0}

    for src in sources:
        split = "val" if recording_of[src.name] in val_recs else "train"
        stats[f"{split}_sources"].append(src.name)
        coco = coco_by_source[src.name]
        anns_by_image: dict[int, list[dict]] = {}
        for ann in coco["annotations"]:
            anns_by_image.setdefault(ann["image_id"], []).append(ann)
        for im in coco["images"]:
            stem = f"{src.name}_{Path(im['file_name']).stem}"
            shutil.copyfile(src / "images" / im["file_name"],
                            out / "images" / split / f"{stem}.jpg")
            lines = []
            for ann in anns_by_image.get(im["id"], []):
                x, y, w, h = ann["bbox"]
                cx, cy = (x + w / 2) / im["width"], (y + h / 2) / im["height"]
                lines.append(
                    f"0 {cx:.6f} {cy:.6f} {w / im['width']:.6f} {h / im['height']:.6f}"
                )
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
            stats[f"n_{split}_images"] += 1
            stats[f"n_{split}_boxes"] += len(lines)

    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val" if stats["n_val_images"] else "images/train",
        "names": {0: "ball"},
    }, sort_keys=False))
    return stats
