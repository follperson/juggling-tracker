"""Seeded procedural detector fixtures; visible raster masks are label authority.

Run ``python -m juggletrack.data.synthetic --help``. Synthetic split scores
measure generator coverage, never real-video detector accuracy.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from juggletrack.data.dataset import assemble_dataset
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.sim import CascadeParams, simulate_cascade
from juggletrack.types import Detection


SCENE_MODES = ("cascade", "drop", "drop-continue", "held", "negative")

BALL_COLORS_BGR = ((50, 210, 70), (60, 70, 230), (220, 180, 40))


@dataclass(frozen=True)
class SceneConfig:
    width: int = 320
    height: int = 240
    fps: float = 15.0
    frames: int = 90
    radius: int = 5
    clutter: int = 12
    noise: float = 2.0
    # Normalized xyxy foreground rectangle; None disables occlusion.
    occluder: tuple[float, float, float, float] | None = None
    video: bool = False
    # Normalized xyxy static patch matching the first ball's hue.
    ball_color_backdrop: tuple[float, float, float, float] | None = None
    two_tone: bool = False
    motion_blur: bool = False
    exposure_tracks: bool = False
    ball_rgb: tuple[int, int, int] | None = None

    def validate(self):
        if self.ball_rgb is not None:
            if (not isinstance(self.ball_rgb, (tuple, list)) or len(self.ball_rgb) != 3 or
                    any(type(c) is not int or not 0 <= c <= 255 for c in self.ball_rgb)):
                raise ValueError("ball RGB must contain three integer channels in 0..255")
        if min(self.width, self.height, self.frames, self.radius) < 1:
            raise ValueError("dimensions, frames and radius must be positive")
        if self.video and (self.width % 2 or self.height % 2):
            raise ValueError("MP4 export needs even width and height")
        if self.radius > min(self.width, self.height) / 2:
            raise ValueError("radius exceeds half the shorter dimension")
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("fps must be finite and positive")
        if self.clutter < 0 or not math.isfinite(self.noise) or self.noise < 0:
            raise ValueError("clutter and noise must be nonnegative and finite")
        if self.occluder is not None:
            _validate_box(self.occluder, "occluder")
        if self.ball_color_backdrop is not None:
            _validate_box(self.ball_color_backdrop, "ball-color backdrop")


def _validate_box(box: tuple[float, float, float, float], name: str) -> None:
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"{name} must be normalized xyxy with positive area")


def render_frame(
    background: np.ndarray, positions: dict[int, tuple[float, float]], *,
    radius: int, occluder: tuple[float, float, float, float] | None = None,
    panel_angles: dict[int, float] | None = None,
    ball_color_bgr: tuple[int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Render back-to-front balls, then foreground; label visible pixels only.

    Positions map persistent positive ball IDs to normalized projected centers. Fully hidden objects have no annotation. Boxes describe
    remaining pixels, not the hidden full disk; projected centers stay separate.
    """
    frame = background.copy()
    height, width = frame.shape[:2]
    instances = np.zeros((height, width), dtype=np.uint16)
    regions = {}
    for i, (x, y) in positions.items():
        cx, cy = round(x * width), round(y * height)
        left, right = max(0, cx - radius), min(width, cx + radius + 1)
        top, bottom = max(0, cy - radius), min(height, cy + radius + 1)
        if left >= right or top >= bottom:
            continue
        regions[i] = (left, right, top, bottom)
        yy, xx = np.ogrid[top-cy:bottom-cy, left-cx:right-cx]
        disk = xx**2 + yy**2 <= radius**2
        shade = np.clip(1 - 0.45 * ((xx + yy) / (2 * radius) + 1), .25, 1)
        color = np.asarray(ball_color_bgr if ball_color_bgr is not None
                           else BALL_COLORS_BGR[(i - 1) % len(BALL_COLORS_BGR)])
        if panel_angles is not None:
            angle = panel_angles[i] + i * (2 * math.pi / 3)
            white = xx * math.cos(angle) + yy * math.sin(angle) > 0
            color = np.where(white[..., None], 235, color)
        sphere = color * shade[..., None]
        frame[top:bottom, left:right][disk] = sphere[disk].astype(np.uint8)
        instances[top:bottom, left:right][disk] = i
    if occluder:
        x0, y0, x1, y1 = occluder
        left, top, right, bottom = (round(x0 * width), round(y0 * height),
                                    round(x1 * width), round(y1 * height))
        frame[top:bottom, left:right] = (90, 80, 75)
        instances[top:bottom, left:right] = 0
    labels = []
    for i, (left, right, top, bottom) in regions.items():
        x, y = positions[i]
        ys, xs = np.where(instances[top:bottom, left:right] == i)
        if not len(xs):
            continue
        left, top = left + int(xs.min()), top + int(ys.min())
        bw, bh = int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1
        labels.append({"instance_id": i, "bbox": [left, top, bw, bh],
                       "area": len(xs), "projected_center": [x * width, y * height]})
    return frame, instances, labels


def _integrate_exposure(samples, positions):
    """Average exposed colors and assign visible pixels to their longest-contributing ball."""
    frame = np.rint(np.mean([s[0] for s in samples], axis=0, dtype=np.float32)).astype(np.uint8)
    height, width = frame.shape[:2]
    masks = np.stack([s[1] for s in samples])
    ids = sorted({label["instance_id"] for sample in samples for label in sample[2]})
    mask = np.zeros((height, width), dtype=np.uint16)
    longest = np.zeros((height, width), dtype=np.uint8)
    for ball in ids:
        duration = np.count_nonzero(masks == ball, axis=0)
        wins = (duration > 0) & (duration >= longest)
        mask[wins] = ball
        longest[wins] = duration[wins]
    labels = []
    for ball in ids:
        ys, xs = np.where(mask == ball)
        if len(xs):
            center = positions.get(ball)
            labels.append({"instance_id": ball,
                           "bbox": [int(xs.min()), int(ys.min()), int(np.ptp(xs))+1, int(np.ptp(ys))+1],
                           "area": len(xs),
                           "projected_center": [center[0]*width, center[1]*height] if center else None})
    return frame, mask, labels


def _visible_observation(mask: np.ndarray, ball: int, t: float) -> dict:
    """Describe raster evidence, never extrapolate an occluded center or endpoint."""
    ys, xs = np.where(mask == ball)
    return {"t": t, "visible_area": len(xs),
            "visible_centroid": [float(xs.mean()), float(ys.mean())] if len(xs) else None,
            "visible_bbox": [int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1,
                             int(np.ptp(ys)) + 1] if len(xs) else None}


def _exposure_track(*, samples, steps, boundaries, boundary_steps, positions_at,
                    sample_fps, image_id, assigned_mask):
    ids = sorted({ball for step in (*steps, *boundary_steps) for ball in positions_at(step)})
    instances = []
    for ball in ids:
        observations = [_visible_observation(s[1], ball, step / sample_fps)
                        for s, step in zip(samples, steps, strict=True)]
        endpoints = [_visible_observation(s[1], ball, step / sample_fps)
                     for s, step in zip(boundaries, boundary_steps, strict=True)]
        visible = [o for o in observations if o["visible_area"]]
        union = np.any(np.stack([s[1] == ball for s in samples]), axis=0)
        instances.append({"instance_id": ball, "samples": observations,
                          "start": endpoints[0], "end": endpoints[1],
                          "first_visible_sample": visible[0] if visible else None,
                          "last_visible_sample": visible[-1] if visible else None,
                          "sample_union_visible_area": int(union.sum()),
                          "assigned_mask_area": int((assigned_mask == ball).sum())})
    return {"image_id": image_id, "start_t": boundary_steps[0] / sample_fps,
            "end_t": boundary_steps[1] / sample_fps, "instances": instances}


def _background(config: SceneConfig, rng: np.random.Generator,
                ball_color_bgr: tuple[int, int, int] | None = None) -> np.ndarray:
    image = np.full((config.height, config.width, 3), rng.integers(35, 170, 3), dtype=np.uint8)
    for _ in range(config.clutter):
        x, y = rng.integers(0, config.width), rng.integers(0, config.height)
        dx, dy = rng.integers(2, max(3, config.width // 8), 2)
        color = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.rectangle(image, (x, y), (x + dx, y + dy), color, -1)
    if config.ball_color_backdrop is not None:
        x0, y0, x1, y1 = config.ball_color_backdrop
        left, top, right, bottom = (round(x0 * config.width), round(y0 * config.height),
                                    round(x1 * config.width), round(y1 * config.height))
        color = ball_color_bgr if ball_color_bgr is not None else BALL_COLORS_BGR[0]
        image[top:bottom, left:right] = (np.asarray(color) * .45).astype(np.uint8)
    if config.noise:
        image = np.clip(image.astype(float) + rng.normal(0, config.noise, image.shape),
                        0, 255).astype(np.uint8)
    return image


def _flight_scene(config: SceneConfig, mode: str, seed: int, substeps: int = 1):
    """Vary framing, flight height and cadence while preserving the cascade schedule."""
    rng = np.random.default_rng(seed)
    period = float(rng.uniform(0.36, 0.52))
    dwell = float(period * rng.uniform(0.45, 0.8))
    rise = float(rng.uniform(0.18, 0.33))
    params = CascadeParams(period_s=period, dwell_s=dwell, g=8 * rise / (3 * period - dwell)**2,
                           center_x=float(rng.uniform(0.36, 0.64)),
                           hand_sep=float(rng.uniform(0.16, 0.32)),
                           hand_y=float(rng.uniform(0.60, 0.75)))
    last_t = (config.frames - 1) / config.fps
    n_throws = max(4, math.ceil(last_t / period))
    drop_index = None
    if mode in {"drop", "drop-continue"}:
        drop_index = max(0, math.floor((0.60 * last_t - 0.5 - params.flight_s) / period))
    sim = simulate_cascade(n_throws=n_throws, params=params, fps=config.fps*substeps, include_held=True,
                           drop_at_throw=drop_index, seed=seed, frame_count=(config.frames-1)*substeps+1,
                           continue_after_drop=mode == "drop-continue")
    if sim.drop_t is not None and sim.drop_t > last_t:
        raise ValueError("increase --frames to include a simulated drop through floor contact")
    if mode == "drop-continue" and not any(sim.missed_catch_t < t and t + params.flight_s <= last_t
                                           for t in sim.throw_times):
        raise ValueError("increase --frames to include a surviving prop rethrown and caught after the miss")
    frames: dict[int, dict[int, tuple[float, float]]] = {}
    for d, ball_id in zip(sim.detections, sim.ball_ids, strict=True):
        frames.setdefault(d.frame_idx, {})[ball_id] = (d.x, d.y)
    events = {"throw_times": [t for t in sim.throw_times if t <= last_t],
              "catch_times": [t for t in sim.catch_times if t <= last_t],
              "missed_catch_t": sim.missed_catch_t, "floor_impact_t": sim.drop_t}
    return frames, events, params.model_dump()


def _encode_video(out: Path, config: SceneConfig, images: list[dict]) -> None:
    writer = cv2.VideoWriter(str(out / "scene.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             config.fps, (config.width, config.height))
    if not writer.isOpened():
        raise OSError("could not open the MP4 video writer")
    try:
        for image in images:
            frame = cv2.imread(str(out / "images" / image["file_name"]))
            if frame is None:
                raise OSError(f"could not read {image['file_name']}")
            writer.write(frame)
    finally:
        writer.release()


def generate_scene(out: Path, *, mode: str, seed: int, config: SceneConfig) -> dict:
    """Write a COCO source plus lossless visible instance masks and replay boxes.

    JPEGs match the existing assembler's input contract. Masks refer to the
    raster before JPEG compression; compression artifacts aren't new objects.
    Held scenes move without flights; negative scenes contain zero balls.
    """
    config.validate()
    # Convert the optional user-facing RGB once; all raster paths consume BGR.
    ball_color_bgr = config.ball_rgb[::-1] if config.ball_rgb is not None else None
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    if mode not in SCENE_MODES:
        raise ValueError(f"unknown scene mode {mode!r}; choose from {SCENE_MODES}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"use an empty output directory: {out}")
    positions_by_frame = {}
    physics = None
    events = {"throw_times": [], "catch_times": [], "missed_catch_t": None, "floor_impact_t": None}
    substeps = 8 if config.motion_blur else 1
    sample_fps = config.fps * substeps
    if mode in {"cascade", "drop", "drop-continue"}:
        positions_by_frame, events, physics = _flight_scene(config, mode, seed, substeps)
    for name in ("images", "masks"):
        (out / name).mkdir(parents=True, exist_ok=True)
    background = _background(config, np.random.default_rng(seed), ball_color_bgr)
    images, annotations, detections, tracks = [], [], [], []

    def positions_at(step):
        if mode == "held":
            # Slow carrying motion, never a ballistic launch or reception.
            dx = .08 * math.sin(step / sample_fps)
            return {1: (.38 + dx, .7), 2: (.5 + dx, .7), 3: (.62 + dx, .7)}
        return positions_by_frame.get(step, {})

    # The two hands give opposite spin to crossing throws. Basing phase on
    # horizontal displacement also keeps a held or settled ball stationary.
    spin_per_x = 0.
    if physics and config.two_tone:
        params = CascadeParams(**physics)
        spin_per_x = 2 * math.pi * 1.5 * params.flight_s / params.hand_sep

    def sample(step):
        positions = positions_at(step)
        angles = None
        if config.two_tone:
            angles = {ball: spin_per_x * (x - .5) for ball, (x, _) in positions.items()}
        return render_frame(background, positions, radius=config.radius,
                            occluder=config.occluder, panel_angles=angles,
                            ball_color_bgr=ball_color_bgr)

    for idx in range(config.frames):
        step = idx * substeps
        if config.motion_blur and idx:
            # Four equal midpoint samples of the frame interval ending at the recorded PTS.
            steps = [step - offset for offset in (7, 5, 3, 1)]
            samples = [sample(s) for s in steps]
            frame, mask, labels = _integrate_exposure(samples, positions_at(step))
        else:
            frame, mask, labels = sample(step)
            steps, samples = [step], [(frame, mask, labels)]
        if config.exposure_tracks:
            boundary_steps = [step - substeps, step] if config.motion_blur and idx else [step, step]
            tracks.append(_exposure_track(
                samples=samples, steps=steps, boundaries=[sample(s) for s in boundary_steps],
                boundary_steps=boundary_steps, positions_at=positions_at,
                sample_fps=sample_fps, image_id=idx + 1, assigned_mask=mask))
        name = f"frame_{idx:06d}"
        for path, array in ((out / "images" / f"{name}.jpg", frame),
                            (out / "masks" / f"{name}.png", mask)):
            if not cv2.imwrite(str(path), array):
                raise OSError(f"failed to write {path}")
        images.append({"id": idx + 1, "file_name": f"{name}.jpg", "width": config.width,
                       "height": config.height, "frame_idx": idx, "t": idx / config.fps,
                       "mask_file": f"masks/{name}.png"})
        for label in labels:
            annotations.append({"id": len(annotations) + 1, "image_id": idx + 1,
                                "category_id": 1, "iscrowd": 0, **label})
            x, y, w, h = label["bbox"]
            detections.append(Detection(frame_idx=idx, t=idx / config.fps,
                                        x=(x + w / 2) / config.width,
                                        y=(y + h / 2) / config.height,
                                        w=w / config.width, h=h / config.height))
    coco = {"images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "ball"}]}
    (out / "annotations.json").write_text(json.dumps(coco, indent=2) + "\n")
    save_detections_jsonl(detections, out / "detections.jsonl")
    if config.video:
        _encode_video(out, config, images)
    config_manifest = asdict(config)
    if config.ball_rgb is None:
        config_manifest.pop("ball_rgb")  # Preserve the historical default manifest shape.
    manifest = {"schema_version": 1, "synthetic": True, "seed": seed, "mode": mode,
                "config": config_manifest, "events": events, "physics": physics, "n_images": len(images), "n_boxes": len(annotations),
                "renderer": {"numpy": np.__version__, "opencv": cv2.__version__},
                "label_policy": "visible-mask bbox; persistent ball IDs; fully hidden balls omitted",
                "detection_policy": "visible bbox center, not hidden projected center",
                "limitations": "procedural sprites; scripted events; real catch and warning accuracy unmeasured"}
    if config.video:
        manifest["video_sha256"] = sha256_file(out / "scene.mp4")
    if config.motion_blur:
        manifest["exposure"] = {"duration_s": 1 / config.fps, "samples": 4,
                                "clock": "frame time is exposure end; first frame instantaneous",
                                "sample_offsets_in_frames": [-7/8, -5/8, -3/8, -1/8]}
        manifest["label_policy"] = ("union of exposed visible pixels; overlapping IDs use the most "
                                    "visible samples, higher ID wins ties; projected center at frame time")
    if config.exposure_tracks:
        payload = {"schema_version": 1, "coordinates": "source pixels; visible raster centroids",
                   "policy": "start/end are boundary raster observations; hidden endpoints are null; "
                             "sample union covers midpoint samples, not a continuous trail; "
                             "assigned area follows exposure mask overlap arbitration",
                   "frames": tracks}
        (out / "exposure_tracks.json").write_text(json.dumps(payload, indent=2) + "\n")
        manifest["exposure_tracks"] = {"file": "exposure_tracks.json", "schema_version": 1,
                                       "n_instances": sum(len(t["instances"]) for t in tracks)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new private output directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scenes", type=int, default=6, help="independent scene backgrounds")
    parser.add_argument("--modes", nargs="+", choices=SCENE_MODES,
                        default=["cascade", "held", "negative"])
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--video", action="store_true", help="also export replayable scene.mp4")
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--radius", type=int, default=5, help="ball radius in source pixels")
    parser.add_argument("--clutter", type=int, default=12)
    parser.add_argument("--ball-rgb", type=int, nargs=3, metavar=("R", "G", "B"),
                        help="override every ball base color with RGB channels in 0..255")
    parser.add_argument("--two-tone", action="store_true", help="add rotating white panels to the colored balls")
    parser.add_argument("--motion-blur", action="store_true", help="expose each frame over the preceding frame period")
    parser.add_argument("--exposure-tracks", action="store_true",
                        help="export visible exposure samples and boundary endpoints as separate JSON")
    parser.add_argument("--noise", type=float, default=2)
    parser.add_argument("--occluder", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--ball-color-backdrop", type=float, nargs=4,
                        metavar=("X0", "Y0", "X1", "Y1"),
                        help="static first-ball-color patch in normalized xyxy coordinates")
    parser.add_argument("--val-fraction", type=float, default=.2)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if args.scenes < 2:
        parser.error("at least two scenes are required for independent synthetic splits")
    if args.ball_rgb is not None and any(not 0 <= c <= 255 for c in args.ball_rgb):
        parser.error("ball RGB channels must be in 0..255")
    config = SceneConfig(width=args.width, height=args.height, fps=args.fps,
                         frames=args.frames, radius=args.radius, clutter=args.clutter,
                         noise=args.noise, video=args.video, two_tone=args.two_tone, motion_blur=args.motion_blur,
                         exposure_tracks=args.exposure_tracks,
                         ball_rgb=tuple(args.ball_rgb) if args.ball_rgb is not None else None,
                         occluder=tuple(args.occluder) if args.occluder else None,
                         ball_color_backdrop=tuple(args.ball_color_backdrop) if args.ball_color_backdrop else None)
    config.validate()
    if not 0 < args.val_fraction < 1:
        parser.error("val-fraction must be between zero and one")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("out must be an empty directory")
    sources, scenes = [], []
    for i in range(args.scenes):
        source = args.out / "sources" / f"scene_{i:04d}"
        scenes.append(generate_scene(source, mode=args.modes[i % len(args.modes)],
                                     seed=args.seed + i, config=config))
        sources.append(source)
    stats = assemble_dataset(sources, args.out / "dataset", seed=args.seed,
                             val_fraction=args.val_fraction)
    manifest = {"synthetic": True, "seed": args.seed, "scenes": scenes, "split": stats,
                "split_unit": "scene; no adjacent frames cross splits",
                "warning": "Synthetic validation is not evidence of real-world accuracy."}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
