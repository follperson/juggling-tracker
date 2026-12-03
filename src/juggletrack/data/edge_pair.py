"""Paired, lossless recordings for testing identity at the image boundary."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from juggletrack.data.synthetic import SceneConfig, _background, render_frame
from juggletrack.data.verify_pixel_frames import verify_pixel_frames
from juggletrack.pipeline.source_binding import sha256_file

_SIZE = 160
_RADIUS = 10
_FPS = 25
# Signed center distance from the last in-frame row or column.
_APPROACH = (68, 52, 36, 20, 4, -4)


def _point(edge: str, distance: int, lane: int) -> tuple[int, int]:
    last = _SIZE - 1
    if edge == "left":
        return distance, lane
    if edge == "right":
        return last - distance, lane
    if edge == "top":
        return lane, distance
    return lane, last - distance


def _distances(outcome: str):
    if outcome == "reversal":
        departure = []
    else:
        departure = [-12, -20, -28, -20, -12, -4]
    # Once the focal prop returns to the interior it passes behind a fixed screen.
    inward = [min(140, 4 + 8 * i) for i in range(24 - len(departure))]
    return [*_APPROACH, *departure, *inward]


def _render(
    scene: Path, outcome: str, edge: str, background: np.ndarray, scenario: str,
) -> dict:
    masks = scene / "masks"
    masks.mkdir(parents=True)
    video = scene / "scene.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), _FPS, (_SIZE, _SIZE))
    if not writer.isOpened():
        raise OSError("could not open lossless FFV1 video writer")
    # The ordinary pair keeps a distractor and screen fixed across outcomes.
    distractor = _point(edge, 8, 102)
    corners = (_point(edge, 90, 60), _point(edge, 122, 100))
    low = np.minimum(*corners)
    high = np.maximum(*corners) + 1
    occluder = tuple(float(v) / _SIZE for v in (*low, *high))
    if scenario == "disappearance":
        occluder = None
    rows, expected = [], []
    try:
        distances = _distances(outcome) if scenario == "reversal" else [*_APPROACH[:4], *([None] * 4)]
        for idx, distance in enumerate(distances):
            center = _point(edge, distance, 80) if distance is not None else None
            if scenario == "reversal":
                points = {1: center, 2: distractor}
            elif center is not None:
                points = {1: center}
            else:
                points = {2: _point(edge, 4, 80)} if outcome == "replacement" else {}
            positions = {i: (x / _SIZE, y / _SIZE) for i, (x, y) in points.items()}
            image, instances, _ = render_frame(
                background, positions, radius=_RADIUS, occluder=occluder,
                ball_color_bgr=(35, 75, 230),
            )
            writer.write(image)
            expected.append((idx, idx / _FPS, image))
            mask_file = f"masks/frame_{idx:08d}.png"
            if not cv2.imwrite(str(scene / mask_file), instances):
                raise OSError(f"could not write {mask_file}")
            ys, xs = np.nonzero(instances == 1)
            area = len(xs)
            if center is None:
                visibility = "removed"
            elif not area:
                visibility = "out_of_view" if distance < -_RADIUS else "occluded"
            elif distance < _RADIUS:
                visibility = "clipped"
            # Frame zero contains the complete disk. The two lanes do not overlap.
            elif rows and area < rows[0]["visible_px"]:
                visibility = "partly_occluded"
            else:
                visibility = "visible"
            rows.append(dict(
                frame_idx=idx, source_pts_s=idx / _FPS, visibility=visibility,
                projected_center_px=list(center) if center is not None else None, visible_px=area,
                visible_centroid_px=[float(xs.mean()), float(ys.mean())] if area else None,
                mask=mask_file, mask_sha256=sha256_file(scene / mask_file),
            ))
    finally:
        writer.release()

    digest = sha256_file(video)
    verify_pixel_frames(video, source_sha256=digest, frames=expected)
    truth = dict(schema_version=1, synthetic=True, scenario=scenario, outcome=outcome, edge=edge,
                 video_sha256=digest, width=_SIZE, height=_SIZE, fps=_FPS,
                 target_id=1, distractor_id=2, frames=rows)
    (scene / "truth.json").write_text(json.dumps(truth, indent=2) + "\n")
    cx, cy = rows[0]["projected_center_px"]
    seed_region = dict(schema_version=1, kind="source_track_seed_region",
                       source_sha256=digest, width=_SIZE, height=_SIZE, frame_idx=0,
                       source_pts_s=0.0, source_pts_offset_s=0.0,
                       box_px=[cx-_RADIUS, cy-_RADIUS, cx+_RADIUS+1, cy+_RADIUS+1])
    (scene / "seed.json").write_text(json.dumps(seed_region, indent=2) + "\n")
    return dict(truth=f"{outcome}/truth.json", truth_sha256=sha256_file(scene / "truth.json"),
                seed_sha256=sha256_file(scene / "seed.json"), video_sha256=digest)


def generate_edge_pair(
    out: Path, *, edge: str = "left", seed: int = 0, scenario: str = "reversal",
) -> dict:
    """Render a verified matched pair into a new directory.

    ``reversal`` compares a clipped turn with departure and reentry.
    ``disappearance`` removes target ID1 after frame 3 in both scenes and
    introduces same-color ID2 only in ``replacement``. Seed 71 and the left
    edge reproduce the frozen adversarial identity-switch control.
    """
    if scenario not in {"reversal", "disappearance"}:
        raise ValueError("choose reversal or disappearance for scenario")
    if edge not in ("left", "right", "top", "bottom"):
        raise ValueError("choose left, right, top or bottom for edge")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise ValueError("use a new output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    config = SceneConfig(width=_SIZE, height=_SIZE, frames=30, fps=_FPS, radius=_RADIUS)
    background = _background(config, np.random.default_rng(seed))
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "pair"
        outcomes = ("reversal", "reentry") if scenario == "reversal" else ("removed", "replacement")
        cases = {case: _render(stage / case, case, edge, background, scenario)
                 for case in outcomes}
        pair = dict(schema_version=1, synthetic=True, scenario=scenario, edge=edge, seed=seed,
                    shared_prefix_frames=len(_APPROACH) if scenario == "reversal" else 4,
                    scenes=cases)
        (stage / "pair.json").write_text(json.dumps(pair, indent=2) + "\n")
        stage.rename(out)
    return pair
