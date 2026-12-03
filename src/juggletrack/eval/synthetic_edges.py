"""Score source-bound inspections against visible identities in generated edge scenes."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from juggletrack.data.review import _source_frame_pts
from juggletrack.detect.seed_track import _read_source_region
from juggletrack.eval.foreground_reviews import _integer, _number, _read
from juggletrack.eval.seed_inspections import _inspection
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.video.reader import VideoReader

_VISIBILITY = {"visible", "clipped", "partly_occluded", "occluded", "out_of_view", "removed"}
_METRICS = (
    "frames",
    "target",
    "distractor",
    "background",
    "no_observation",
    "visible_target_missed",
    "terminal_abstention",
    "after_stop_no_row",
)


def _counts():
    return Counter(dict.fromkeys(_METRICS, 0))


def _bound_file(root: Path, relative: str, expected: str) -> Path:
    path = root / expected
    if relative != expected or path.is_symlink() or path.resolve() != root / expected:
        raise ValueError("synthetic scene files must retain their local generated paths")
    return path


@dataclass(frozen=True)
class _BoundScene:
    path: Path
    truth: dict
    seed: dict
    source_sha256: str
    truth_sha256: str
    pair_sha256: str
    seed_sha256: str


def _read_scene(scene: Path) -> _BoundScene:
    """Snapshot the generated scene's authoritative pair, truth and seed bindings."""
    outcome = scene.name
    pair_path, truth_path, seed_path = (
        scene.parent / "pair.json",
        scene / "truth.json",
        scene / "seed.json",
    )
    pair_payload, pair = _read(pair_path)
    truth_payload, truth = _read(truth_path)
    seed_payload = seed_path.read_bytes()
    seed = _read_source_region(seed_payload)
    truth_hash = hashlib.sha256(truth_payload).hexdigest()
    pair_hash = hashlib.sha256(pair_payload).hexdigest()
    seed_hash = hashlib.sha256(seed_payload).hexdigest()
    edge = truth.get("edge")
    scenario = pair.get("scenario", "reversal")
    outcomes = {"reversal", "reentry"} if scenario == "reversal" else {"removed", "replacement"}
    scenes = pair.get("scenes")
    if not isinstance(scenes, dict) or not isinstance(scenes.get(outcome), dict):
        raise ValueError("scene is absent from its edge pair")
    entry = scenes[outcome]
    _integer(truth.get("width"), "truth width", 1)
    _integer(truth.get("height"), "truth height", 1)
    fps = _number(truth.get("fps"), "truth fps", 0)
    if not fps:
        raise ValueError("truth fps must be positive")
    if (
        scenario not in {"reversal", "disappearance"}
        or truth.get("scenario", "reversal") != scenario
        or set(scenes) != outcomes
        or outcome not in outcomes
        or pair.get("schema_version") != 1
        or pair.get("synthetic") is not True
        or type(pair.get("seed")) is not int
        or pair["seed"] < 0
        or edge not in {"left", "right", "top", "bottom"}
        or pair.get("edge") != edge
        or truth.get("schema_version") != 1
        or truth.get("synthetic") is not True
        or truth.get("outcome") != outcome
        or entry.get("truth") != f"{outcome}/truth.json"
        or entry.get("truth_sha256") != truth_hash
        or entry.get("seed_sha256") != seed_hash
        or (truth.get("target_id"), truth.get("distractor_id")) != (1, 2)
    ):
        raise ValueError("scene differs from its generated edge-pair truth binding")
    video = _bound_file(scene, "scene.avi", "scene.avi")
    source_hash = sha256_file(video)
    if source_hash != truth.get("video_sha256") or source_hash != entry.get("video_sha256"):
        raise ValueError("synthetic video hash differs from pair or truth")
    marks = truth.get("frames")
    if (
        not isinstance(marks, list)
        or not marks
        or any(
            not isinstance(r, dict)
            or type(r.get("frame_idx")) is not int
            or r["frame_idx"] != i
            or r.get("visibility") not in _VISIBILITY
            for i, r in enumerate(marks)
        )
    ):
        raise ValueError("synthetic truth requires consecutive native frames")
    prefix = _integer(pair.get("shared_prefix_frames"), "shared prefix", 1)
    if prefix > len(marks):
        raise ValueError("shared prefix exceeds scene length")
    if scenario == "disappearance":
        if prefix != 4 or len(marks) != 8 or any(
            (r["visibility"] != "visible" if i < prefix else (
                r["visibility"] != "removed" or r.get("projected_center_px") is not None
            )) for i, r in enumerate(marks)
        ):
            raise ValueError("disappearance requires a visible prefix and physically removed target")
    elif any(r["visibility"] == "removed" for r in marks):
        raise ValueError("removed visibility requires disappearance scenario")
    return _BoundScene(scene, truth, seed, source_hash, truth_hash, pair_hash, seed_hash)


def _read_mask(scene: Path, mark: dict, width: int, height: int):
    """Decode the exact hashed instance-mask bytes and check its visible support."""
    mask_path = _bound_file(scene, mark.get("mask"), f"masks/frame_{mark['frame_idx']:08d}.png")
    mask_payload = mask_path.read_bytes()
    digest = hashlib.sha256(mask_payload).hexdigest()
    if digest != mark.get("mask_sha256"):
        raise ValueError("synthetic instance mask hash differs")
    mask = cv2.imdecode(np.frombuffer(mask_payload, np.uint8), cv2.IMREAD_UNCHANGED)
    if (
        mask is None
        or mask.dtype != np.uint16
        or mask.shape != (height, width)
        or not set(np.unique(mask)) <= {0, 1, 2}
    ):
        raise ValueError("synthetic instance mask geometry or IDs differ")
    ys, xs = np.where(mask == 1)
    centroid = [float(xs.mean()), float(ys.mean())] if len(xs) else None
    if (
        type(mark.get("visible_px")) is not int
        or mark["visible_px"] != len(xs)
        or mark.get("visible_centroid_px") != centroid
        or bool(len(xs)) != (mark["visibility"] not in {"occluded", "out_of_view", "removed"})
    ):
        raise ValueError("synthetic visible support differs from instance mask")
    return mask


def _native_source(bound: _BoundScene):
    """Decode from frame zero against strict native PTS, retaining RGB digests."""
    scene, truth = bound.path, bound.truth
    video = scene / "scene.avi"
    width, height, fps = truth["width"], truth["height"], truth["fps"]
    marks = truth["frames"]
    source_hash = bound.source_sha256
    pts = _source_frame_pts(video)
    if (
        len(pts) != len(marks)
        or pts[0] != 0
        or any(abs(t - i / fps) > 1e-6 for i, t in enumerate(pts))
    ):
        raise ValueError("synthetic video clock or frame count differs")
    frames = []
    rgb_cache = {}
    masks = []
    with VideoReader(video) as reader:
        if (reader.info.width, reader.info.height) != (width, height):
            raise ValueError("synthetic native display dimensions differ")
        for i, _, image in reader.frames():
            if i >= len(marks) or image.shape != (height, width, 3):
                raise ValueError("synthetic decoded source dimensions or length differ")
            mark = marks[i]
            if (
                type(mark.get("source_pts_s")) not in (int, float)
                or abs(mark["source_pts_s"] - pts[i]) > 1e-6
            ):
                raise ValueError("synthetic truth native PTS differs")
            mask = _read_mask(scene, mark, width, height)
            masks.append(mask)
            rgb_cache[i] = hashlib.sha256(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB).tobytes()
            ).hexdigest()
            frames.append(
                dict(frame_idx=i, t=pts[i], source_pts_s=pts[i], image=f"frame_{i:08d}.png")
            )
    if len(frames) != len(marks):
        raise ValueError("synthetic source is truncated")
    manifest = dict(
        source_sha256=source_hash,
        width=width,
        height=height,
        clock="session_seconds_zero_at_first_source_pts",
        timestamp_mode="ffprobe_frame_pts_no_fallback",
        source_pts_offset_s=0.0,
        frames=frames,
    )
    if sha256_file(video) != source_hash:
        raise ValueError("synthetic source changed during decoding")
    return manifest, rgb_cache, masks


def _validated_track(bound: _BoundScene, inspection: Path, manifest: dict, rgb_cache: dict):
    """Reuse normal inspection validation, adding this fixture's exact seed and horizon."""
    snapshot = _read(inspection)
    report = snapshot[1]
    seed = bound.seed
    width, height = bound.truth["width"], bound.truth["height"]
    scene, marks = bound.path, bound.truth["frames"]
    box = seed["box_px"]
    expected_pose = dict(
        frame_idx=seed["frame_idx"],
        t=0.0,
        x=(box[0] + box[2]) / (2 * width),
        y=(box[1] + box[3]) / (2 * height),
        w=(box[2] - box[0]) / width,
        h=(box[3] - box[1]) / height,
    )
    if (
        seed["source_sha256"] != bound.source_sha256
        or seed["frame_idx"] != 0
        or (seed["width"], seed["height"]) != (width, height)
        or seed["source_pts_s"] != 0
        or seed["source_pts_offset_s"] != 0
        or report.get("seed") != expected_pose
        or report.get("seed_origin") != "source_region"
        or report.get("seed_box_px") != box
        or report.get("seed_region_sha256") != bound.seed_sha256
    ):
        raise ValueError("inspection must use this scene's exact generated seed pose")
    raw_rows = report.get("frames")
    limit = report.get("max_frames")
    if (
        type(limit) is not int
        or not 1 <= limit <= 300
        or not isinstance(raw_rows, list)
        or any(
            not isinstance(r, dict)
            or type(r.get("frame_idx")) is not int
            or r.get("status") == "abstained_clock_gap"
            or not 0 <= r["frame_idx"] < min(limit, len(marks))
            for r in raw_rows
        )
    ):
        raise ValueError("inspection rows exceed source or declared horizon")
    meta, rows = _inspection(inspection, manifest, scene, rgb_cache, snapshot=snapshot)
    # The reusable overlay permits omitted RGB only for clock gaps. This exact
    # synthetic clock has no gap; all terminal rows must bind actual source pixels.
    if any(r.get("frame_rgb_sha256") != rgb_cache[r["frame_idx"]] for r in raw_rows):
        raise ValueError("every synthetic inspection row requires native RGB evidence")
    return meta, rows, limit


def _score_frames(marks: list, masks: list, rows: dict, limit: int) -> dict:
    """Account for visibility, terminal abstention, stopped rows and later reentry."""
    height, width = masks[0].shape
    totals = _counts()
    by_visibility = defaultdict(_counts)
    by_phase = defaultdict(_counts)
    exclusions = Counter()
    records = []
    gap_seen = False
    first_reentry = None
    for mark, mask in zip(marks, masks):
        i, visibility = mark["frame_idx"], mark["visibility"]
        phase = "after_reentry" if first_reentry is not None else "initial"
        if gap_seen and mark["visible_px"] and first_reentry is None:
            first_reentry, phase = i, "after_reentry"
        if visibility == "removed":
            phase = "removed"
        elif visibility == "out_of_view":
            gap_seen, phase = True, "out_of_view"
        elif gap_seen and first_reentry is None:
            phase = "before_reentry"
        excluded = "seed" if i == 0 else ("outside_requested_horizon" if i >= limit else None)
        row = rows.get(i)
        center_px = row.get("center_px") if row else None
        observation = "no_observation"
        sampled = None
        if center_px is not None:
            x, y = np.minimum(
                np.floor(np.array(center_px) + 0.5).astype(int), [width - 1, height - 1]
            )
            sampled = int(mask[y, x])
            observation = {0: "background", 1: "target", 2: "distractor"}[sampled]
        terminal = bool(row and row["status"] not in {"seed", "observed"})
        rec = dict(
            frame_idx=i,
            source_pts_s=mark["source_pts_s"],
            visibility=visibility,
            phase=phase,
            visible_px=mark["visible_px"],
            mask_sha256=mark["mask_sha256"],
            excluded=excluded,
            status=row["status"] if row else None,
            terminal_abstention=terminal,
            center_px=center_px,
            mask_id_at_center=sampled,
            observation=observation,
        )
        records.append(rec)
        if excluded:
            exclusions[excluded] += 1
        else:
            for counter in (totals, by_visibility[visibility], by_phase[phase]):
                counter["frames"] += 1
                counter[observation] += 1
                counter["visible_target_missed"] += int(
                    bool(mark["visible_px"]) and observation != "target"
                )
                counter["terminal_abstention"] += int(terminal)
                counter["after_stop_no_row"] += int(row is None)
    return dict(
        first_visible_reentry_frame=first_reentry,
        first_visible_reentry=records[first_reentry] if first_reentry is not None else None,
        totals=dict(totals),
        by_visibility={k: dict(v) for k, v in by_visibility.items()},
        by_phase={k: dict(v) for k, v in by_phase.items()},
        excluded=dict(exclusions),
        frames=records,
    )


def score_edge_inspection(scene: Path, inspection: Path) -> dict:
    """Score every requested successor, excluding the seed and unrequested horizon.

    Identity comes only from the nearest in-image instance-mask pixel (half up),
    never from a projected or hidden center. Terminal abstention is reported
    separately from later frames without an observation.
    """
    bound = _read_scene(Path(scene).resolve())
    manifest, rgb_cache, masks = _native_source(bound)
    meta, rows, limit = _validated_track(bound, Path(inspection), manifest, rgb_cache)
    scores = _score_frames(bound.truth["frames"], masks, rows, limit)
    return dict(
        schema_version=1,
        metric="synthetic_edge_visible_instance_center_agreement",
        synthetic=True,
        scenario=bound.truth.get("scenario", "reversal"),
        outcome=bound.truth["outcome"],
        edge=bound.truth["edge"],
        source_sha256=bound.source_sha256,
        truth_sha256=bound.truth_sha256,
        pair_sha256=bound.pair_sha256,
        seed_region_sha256=bound.seed_sha256,
        inspection=meta,
        seed_frame=0,
        requested_end_exclusive=limit,
        center_sampling="nearest in-image pixel, half up",
        **scores,
    )
