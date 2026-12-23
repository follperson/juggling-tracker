import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from juggletrack.data.dataset import assemble_dataset


def make_coco_source(root: Path, name: str, n_images: int, boxes_per_image: int = 1):
    """Minimal COCO source with distinct pixel content for each recording."""
    import cv2

    src = root / name
    (src / "images").mkdir(parents=True)
    images, annotations = [], []
    for i in range(n_images):
        fn = f"frame_{i:06d}.jpg"
        seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big")
        pixels = np.random.default_rng(seed + i).integers(0, 256, (48, 64, 3), dtype=np.uint8)
        cv2.imwrite(str(src / "images" / fn), pixels)
        images.append({"id": i + 1, "file_name": fn, "width": 64, "height": 48})
        for b in range(boxes_per_image):
            annotations.append({
                "id": len(annotations) + 1, "image_id": i + 1, "category_id": 1,
                "bbox": [16.0 + b, 12.0, 8.0, 6.0], "area": 48.0, "iscrowd": 0,
            })
    (src / "annotations.json").write_text(json.dumps({
        "images": images, "annotations": annotations,
        "categories": [{"id": 1, "name": "ball"}],
    }))
    return src


def test_assemble_splits_by_source(tmp_path):
    sources = [make_coco_source(tmp_path, f"vid{i}", n_images=3) for i in range(4)]
    out = tmp_path / "ds"
    stats = assemble_dataset(sources, out, val_fraction=0.25, seed=0)
    assert len(stats["val_sources"]) == 1
    assert len(stats["train_sources"]) == 3
    assert stats["n_train_images"] == 9 and stats["n_val_images"] == 3
    # no source appears in both splits
    assert not set(stats["train_sources"]) & set(stats["val_sources"])
    # every train image has a matching label file
    for img in (out / "images" / "train").iterdir():
        assert (out / "labels" / "train" / (img.stem + ".txt")).exists()


def test_yolo_label_contents(tmp_path):
    src = make_coco_source(tmp_path, "only", n_images=1)
    out = tmp_path / "ds"
    assemble_dataset([src], out, seed=0)
    txts = list((out / "labels" / "train").glob("*.txt"))
    assert len(txts) == 1
    parts = txts[0].read_text().split()
    # bbox [16, 12, 8, 6] in 64x48 -> cx=20/64, cy=15/48, w=8/64, h=6/48
    assert parts[0] == "0"
    assert [float(p) for p in parts[1:]] == pytest.approx([0.3125, 0.3125, 0.125, 0.125])


def test_data_yaml(tmp_path):
    sources = [make_coco_source(tmp_path, f"v{i}", 2) for i in range(2)]
    out = tmp_path / "ds"
    assemble_dataset(sources, out, val_fraction=0.5, seed=1)
    cfg = yaml.safe_load((out / "data.yaml").read_text())
    assert cfg["names"] == {0: "ball"}
    assert cfg["path"] == str(out.resolve())
    assert cfg["train"] == "images/train" and cfg["val"] == "images/val"


def test_single_source_degenerate_val(tmp_path):
    src = make_coco_source(tmp_path, "solo", 2)
    out = tmp_path / "ds"
    stats = assemble_dataset([src], out, seed=0)
    assert stats["val_sources"] == []
    cfg = yaml.safe_load((out / "data.yaml").read_text())
    assert cfg["val"] == "images/train"  # degenerate fallback, flagged in stats


def test_deterministic_split(tmp_path):
    sources = [make_coco_source(tmp_path, f"d{i}", 1) for i in range(5)]
    a = assemble_dataset(sources, tmp_path / "dsA", val_fraction=0.4, seed=7)
    b = assemble_dataset(sources, tmp_path / "dsB", val_fraction=0.4, seed=7)
    assert a["val_sources"] == b["val_sources"]


def test_rebuild_refuses_existing_dataset_without_modifying_it(tmp_path):
    sources = [make_coco_source(tmp_path, f"vid{i}", 1) for i in range(4)]
    out = tmp_path / "ds"
    assemble_dataset(sources, out, seed=0)
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}

    with pytest.raises(ValueError, match="empty output directory"):
        assemble_dataset(sources, out, seed=1)

    after = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert after == before


def test_duplicate_source_names_rejected_before_writing(tmp_path):
    a = make_coco_source(tmp_path / "a", "clip", 1)
    b = make_coco_source(tmp_path / "b", "clip", 1)
    out = tmp_path / "ds"
    with pytest.raises(ValueError, match="unique"):
        assemble_dataset([a, b], out)
    assert not out.exists()


def test_source_aliases_cannot_cross_splits(tmp_path):
    src = make_coco_source(tmp_path, "clip", 1)
    alias = tmp_path / "alias"
    alias.symlink_to(src, target_is_directory=True)
    with pytest.raises(ValueError, match="unique"):
        assemble_dataset([src, alias], tmp_path / "ds")


@pytest.mark.parametrize("fraction", [0, 1, -0.1, 1.1, float("nan")])
def test_invalid_validation_fraction_rejected_before_writing(tmp_path, fraction):
    sources = [make_coco_source(tmp_path, f"v{i}", 1) for i in range(2)]
    out = tmp_path / "ds"
    with pytest.raises(ValueError, match="val_fraction"):
        assemble_dataset(sources, out, val_fraction=fraction)
    assert not out.exists()


def test_high_validation_fraction_keeps_a_training_source(tmp_path):
    sources = [make_coco_source(tmp_path, f"v{i}", 1) for i in range(2)]
    stats = assemble_dataset(sources, tmp_path / "ds", val_fraction=0.9)
    assert stats["n_train_images"] == 1
    assert stats["n_val_images"] == 1


def test_empty_sources_rejected(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        assemble_dataset([], tmp_path / "ds")


def _split_of(stats: dict) -> dict[str, str]:
    return {**{s: "train" for s in stats["train_sources"]},
            **{s: "val" for s in stats["val_sources"]}}


def test_one_recordings_sources_share_a_split(tmp_path):
    sources, recordings = [], {}
    for r in range(5):
        for kind, n_boxes in (("labels", 1), ("neg", 0)):
            src = make_coco_source(tmp_path, f"{kind}-rec{r}", 1, boxes_per_image=n_boxes)
            sources.append(src)
            recordings[src.name] = f"rec{r}"
    for seed in range(20):
        split = _split_of(assemble_dataset(
            sources, tmp_path / f"ds{seed}", seed=seed, recordings=recordings,
        ))
        assert all(split[f"labels-rec{r}"] == split[f"neg-rec{r}"] for r in range(5))
        assert {split[f"labels-rec{r}"] for r in range(5)} == {"train", "val"}


def test_reordering_sources_moves_none_across_the_split(tmp_path):
    sources = [make_coco_source(tmp_path, f"s{i:02d}", 1) for i in range(20)]
    a = _split_of(assemble_dataset(sources, tmp_path / "a", seed=0))
    b = _split_of(assemble_dataset(list(reversed(sources)), tmp_path / "b", seed=0))
    assert a == b


def test_adding_a_source_moves_at_most_one_other(tmp_path):
    # Validation membership is a ranking of per-recording hashes, so a new
    # recording can only displace the one at the edge of the validation set.
    sources = [make_coco_source(tmp_path, f"s{i:02d}", 1) for i in range(20)]
    a = _split_of(assemble_dataset(sources, tmp_path / "a", seed=0))
    for extra in range(20, 26):
        more = sources + [make_coco_source(tmp_path, f"s{extra:02d}", 1)]
        b = _split_of(assemble_dataset(more, tmp_path / f"b{extra}", seed=0))
        assert sum(a[k] != b[k] for k in a) <= 1


def test_seed_chooses_the_validation_recordings(tmp_path):
    sources = [make_coco_source(tmp_path, f"s{i:02d}", 1) for i in range(10)]
    val_sets = {
        tuple(assemble_dataset(sources, tmp_path / f"ds{seed}", seed=seed)["val_sources"])
        for seed in range(6)
    }
    assert len(val_sets) > 1


def test_recordings_key_naming_no_source_rejected_before_writing(tmp_path):
    # A misspelt key would leave its source as a recording of its own, free
    # to land on the other side of the split from the rest of its recording.
    sources = [make_coco_source(tmp_path, n, 1) for n in ("labels-a", "neg-a", "labels-b")]
    out = tmp_path / "ds"
    with pytest.raises(ValueError) as err:
        assemble_dataset(sources, out, recordings={
            "labels-a": "a", "negs-a": "a", "labels-b": "b", "crop-b": "b",
        })
    assert "negs-a" in str(err.value) and "crop-b" in str(err.value)
    assert "labels-a" not in str(err.value)
    assert not out.exists()


def test_recordings_key_that_is_not_a_string_is_rejected_with_the_keys(tmp_path):
    # The sources are Path objects, so keying the mapping by Path is an easy
    # mistake. It names no source directory and fails the same way as a typo.
    sources = [make_coco_source(tmp_path, n, 1) for n in ("a", "b")]
    out = tmp_path / "ds"
    with pytest.raises(ValueError) as err:
        assemble_dataset(sources, out, recordings={sources[0]: "r", sources[1]: "r"})
    assert str(sources[0]) in str(err.value) and str(sources[1]) in str(err.value)
    assert not out.exists()


@pytest.mark.parametrize("provenance", [None, "source_video", "source_csv", "recording_id"])
def test_verified_meschke_pair_share_recording(tmp_path, provenance):
    sources = []
    for ident in (103, 109):
        stem = f"trick_6btransition_id_{ident}"
        name = f"meschke-{stem}" if provenance is None else f"renamed-{ident}"
        src = make_coco_source(tmp_path, name, 1)
        if provenance:
            value = f"meschke-{stem}" if provenance == "recording_id" else f"/old/path/{stem}.MP4"
            (src / "manifest.json").write_text(json.dumps({provenance: value}))
        sources.append(src)
    # Same numeric suffix alone must not group unrelated Meschke footage.
    sources.append(make_coco_source(tmp_path, "meschke-ss6_id_109", 1))
    for seed in range(4):
        split = _split_of(assemble_dataset(sources, tmp_path / f"ds{seed}", seed=seed))
        assert split[sources[0].name] == split[sources[1].name]
        assert split[sources[0].name] != split[sources[2].name]


def test_explicit_mapping_broadens_known_recording_group(tmp_path):
    names = ["meschke-trick_6btransition_id_103", "meschke-trick_6btransition_id_109",
             "negatives", "crops", "independent"]
    sources = [make_coco_source(tmp_path, name, 1) for name in names]
    split = _split_of(assemble_dataset(sources, tmp_path / "ds", recordings={
        names[0]: "take", "negatives": "take", "crops": "take",
    }))
    assert len({split[n] for n in names[:-1]}) == 1
    assert split[names[0]] != split["independent"]


def test_conflicting_explicit_mappings_cannot_split_known_pair(tmp_path):
    sources = [make_coco_source(tmp_path, f"meschke-trick_6btransition_id_{i}", 1)
               for i in (103, 109)]
    out = tmp_path / "ds"
    with pytest.raises(ValueError, match="conflicting recordings"):
        assemble_dataset(sources, out, recordings={s.name: s.name for s in sources})
    assert not out.exists()


@pytest.mark.parametrize("value", [None, "", " ", 3, []])
def test_invalid_explicit_recording_rejected_before_writing(tmp_path, value):
    src = make_coco_source(tmp_path, "source", 1)
    out = tmp_path / "ds"
    with pytest.raises(ValueError, match="nonempty strings"):
        assemble_dataset([src], out, recordings={src.name: value})
    assert not out.exists()


@pytest.mark.parametrize("reencode", [False, True])
def test_duplicate_decoded_pixels_fail_before_output(tmp_path, reencode):
    import cv2

    a, b = [make_coco_source(tmp_path, n, 1) for n in ("a", "b")]
    original = a / "images" / "frame_000000.jpg"
    coco_path = b / "annotations.json"
    coco = json.loads(coco_path.read_text())
    # A lossless PNG re-encoding of decoded JPEG pixels has different bytes
    # and a different filename but the exact same decoded color image.
    filename = "renamed.png" if reencode else "renamed.jpg"
    target = b / "images" / filename
    if reencode:
        cv2.imwrite(str(target), cv2.imread(str(original)))
    else:
        target.write_bytes(original.read_bytes())
    coco["images"][0]["file_name"] = filename
    coco_path.write_text(json.dumps(coco))
    out = tmp_path / "ds"
    out.mkdir()  # Existing empty destinations also remain empty on failure.
    with pytest.raises(ValueError, match="duplicate decoded image across train/val"):
        assemble_dataset([a, b], out)
    assert list(out.iterdir()) == []
    stats = assemble_dataset([a, b], out, recordings={"a": "one-take", "b": "one-take"})
    assert stats["n_train_images"] == 2
    assert stats["n_val_images"] == 0


def test_unreadable_image_fails_before_any_output(tmp_path):
    src = make_coco_source(tmp_path, "broken", 1)
    (src / "images" / "frame_000000.jpg").write_bytes(b"not an image")
    out = tmp_path / "ds"
    with pytest.raises(ValueError, match="cannot read image"):
        assemble_dataset([src, make_coco_source(tmp_path, "healthy", 1)], out)
    assert not out.exists()


def test_manifest_cannot_override_known_duplicate_provenance(tmp_path):
    src = make_coco_source(tmp_path, "renamed", 1)
    (src / "manifest.json").write_text(json.dumps({
        "source_video": "/archive/trick_6btransition_id_109.MP4",
        "recording_id": "unrelated-take",
    }))
    out = tmp_path / "ds"
    with pytest.raises(ValueError, match="conflicts with verified Meschke"):
        assemble_dataset([src], out)
    assert not out.exists()


def test_conflicting_explicit_mapping_cannot_split_exported_recording(tmp_path):
    sources = [make_coco_source(tmp_path, name, 1) for name in ("positives", "crop")]
    for src in sources:
        (src / "manifest.json").write_text(json.dumps({"recording_id": "same-take"}))
    with pytest.raises(ValueError, match="conflicting recordings"):
        assemble_dataset(sources, tmp_path / "ds", recordings={s.name: s.name for s in sources})
    assert not (tmp_path / "ds").exists()


@pytest.mark.parametrize("value", [None, {}, [], 42])
def test_unrelated_optional_historical_provenance_does_not_break_assembly(tmp_path, value):
    src = make_coco_source(tmp_path, "ordinary", 1)
    (src / "manifest.json").write_text(json.dumps({"source_video": value, "source_csv": value}))
    stats = assemble_dataset([src], tmp_path / "ds")
    assert stats["n_train_images"] == 1


def test_training_only_group_skips_duplicate_decoding(tmp_path, monkeypatch):
    import cv2

    sources = [make_coco_source(tmp_path, name, 1) for name in ("positive", "crop")]

    def unexpected_decode(*args, **kwargs):
        pytest.fail("no cross-split duplicates are possible for a training-only group")

    monkeypatch.setattr(cv2, "imread", unexpected_decode)
    stats = assemble_dataset(sources, tmp_path / "ds",
                             recordings={src.name: "one-take" for src in sources})
    assert stats["n_train_images"] == 2
    assert stats["n_val_images"] == 0

@pytest.mark.parametrize("broader_group", [False, True])
@pytest.mark.parametrize("use_meschke_alias", [False, True])
def test_legacy_crop_mapping_still_identifies_its_parent(tmp_path, broader_group, use_meschke_alias):
    raw_name = "meschke-trick_6btransition_id_109" if use_meschke_alias else "old-directory-name"
    raw = make_coco_source(tmp_path, raw_name, 1)
    if not use_meschke_alias:
        (raw / "manifest.json").write_text(json.dumps({"recording_id": "capture-001"}))
    crop = make_coco_source(tmp_path, "old-crop", 1)
    mapping = {crop.name: raw.name}
    if broader_group:
        mapping[raw.name] = "same-camera-session"
    stats = assemble_dataset([raw, crop], tmp_path / "out", recordings=mapping)
    assert stats["train_sources"] == [raw.name, crop.name]
    assert stats["val_sources"] == []


def test_review_queue_ignores_unexported_frames_after_correction(tmp_path):
    src = make_coco_source(tmp_path, "labels", 2)
    path = src / "review_manifest.json"
    path.write_text(json.dumps({"review_frames": [0, 0, 2]}))
    out = tmp_path / "ds"
    with pytest.raises(ValueError, match="pending review"):
        assemble_dataset([src], out)
    assert not out.exists()
    # Reviewer confirmed the second detection on frame 0 was background.
    path.write_text(json.dumps({"review_frames": [2]}))
    stats = assemble_dataset([src], out)
    assert stats["review_frames"] == {}
    assert stats["n_train_images"] == stats["n_train_boxes"] == 2


@pytest.mark.parametrize("bad", [None, {}, {"review_frames": "0"}, {"review_frames": [False]},
                                  {"review_frames": [-1]}, {"review_frames": [0.5]}])
def test_malformed_review_manifest_cannot_bypass_check(tmp_path, bad):
    src = make_coco_source(tmp_path, "labels", 1)
    (src / "review_manifest.json").write_text(json.dumps(bad))
    out = tmp_path / "ds"
    with pytest.raises(ValueError, match="review_manifest.json"):
        assemble_dataset([src], out, allow_pending_review=True)
    assert not out.exists()


def test_yolo_rounding_keeps_edge_box_inside_image(tmp_path):
    src = make_coco_source(tmp_path, "edge", 1)
    path = src / "annotations.json"
    coco = json.loads(path.read_text())
    coco["annotations"][0]["bbox"] = [0, 10, 64 * 0.1000008, 4]
    path.write_text(json.dumps(coco))
    assemble_dataset([src], tmp_path / "ds")
    label = next((tmp_path / "ds/labels/train").glob("*.txt"))
    _, cx, _, width, _ = map(float, label.read_text().split())
    assert cx - width / 2 == pytest.approx(0, abs=1e-12)
