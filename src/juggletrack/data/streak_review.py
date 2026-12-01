"""Source-only, opt-in visible-streak annotation packages (never center labels)."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

import cv2
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from juggletrack.data.review import _source_frame_pts, export_source_review
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.video.reader import VideoReader


class StreakObservation(BaseModel):
    """Coordinates describe visible support, not shutter-time trajectory endpoints."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    frame_idx: int = Field(ge=0)
    state: Literal["airborne", "held", "distractor", "uncertain"]
    extent_xyxy: tuple[float, float, float, float]
    support_endpoints_xy: tuple[tuple[float, float], tuple[float, float]] | None = None
    uncertainty_px: float = Field(ge=0)
    confidence: Literal["clear", "approximate", "uncertain"]
    note: str = Field(min_length=1)


Sha256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class StreakSource(BaseModel):
    path: str
    sha256: Sha256
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    clock: str


class StreakFrame(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    frame_idx: int = Field(ge=0)
    t: float = Field(ge=0)
    source_pts_s: float | None = None  # Older packages only saved session time.
    image: str
    image_sha256: Sha256


class StreakLabels(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    schema_version: Literal[1] = 1
    annotation_kind: Literal["visible_streak_support"] = "visible_streak_support"
    coordinate_system: Literal["native_pixels_xy_top_left"] = "native_pixels_xy_top_left"
    endpoint_semantics: Literal["unordered_visible_support_not_exposure_or_direction"] = (
        "unordered_visible_support_not_exposure_or_direction")
    source: StreakSource
    frames: list[StreakFrame] = Field(min_length=1)
    review_method: Literal["human", "ai_source_review", "synthetic"]
    reviewer: str = Field(min_length=1)
    reviewed_at: AwareDatetime
    use: Literal["training_candidate", "holdout", "synthetic"]
    observations: list[StreakObservation]

    @model_validator(mode="after")
    def check_pixels(self):
        w, h = self.source.width, self.source.height
        frames = {f.frame_idx for f in self.frames}
        if len(frames) != len(self.frames):
            raise ValueError("duplicate reviewed source frame")
        for item in self.observations:
            x1, y1, x2, y2 = item.extent_xyxy
            if item.frame_idx not in frames or not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                raise ValueError("observation outside selected native frame")
            for x, y in item.support_endpoints_xy or []:
                if not (x1 <= x <= x2 and y1 <= y <= y2):
                    raise ValueError("support endpoint outside visible extent")
        return self


def export_streak_review(video: Path, out: Path, *, frames: tuple[int, int],
                         use: str = "training_candidate", max_frames: int = 120) -> dict:
    """Write lossless original-size decoded images, hashes, and an offline viewer."""
    if use not in {"training_candidate", "holdout"}:
        raise ValueError("use must be training_candidate or holdout")
    if out.exists():
        raise ValueError("output directory must be new")
    native = export_source_review(video, out, frames=frames, max_frames=max_frames)
    try:
        selected = [dict(frame_idx=f["frame_idx"], t=f["t"], source_pts_s=f["source_pts_s"],
                         image=f["image"], image_sha256=sha256_file(out / f["image"]))
                    for f in native["frames"]]
        manifest = dict(schema_version=1, annotation_kind="visible_streak_support",
                        coordinate_system="native_pixels_xy_top_left",
                        endpoint_semantics="unordered_visible_support_not_exposure_or_direction",
                        source=dict(path=str(video.resolve()), sha256=native["source_sha256"],
                                    width=native["width"], height=native["height"],
                                    clock=native["clock"]), frames=selected,
                        review_method="human", reviewer="",
                        reviewed_at=datetime.now(timezone.utc).isoformat(), use=use,
                        observations=[])
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        template = Path(__file__).with_name("streak_review.html").read_text()
        payload = json.dumps(manifest).replace("<", "\\u003c")
        (out / "index.html").write_text(template.replace("__MANIFEST__", payload))
        return manifest
    except BaseException:
        shutil.rmtree(out)
        raise


def export_streak_samples(video: Path, labels_path: Path, out: Path) -> dict:
    """Reproduce reviewer-marked regions directly from the content-bound video."""
    raw = labels_path.read_bytes()
    labels = StreakLabels.model_validate_json(raw)
    if sha256_file(video) != labels.source.sha256:
        raise ValueError("source video does not match reviewed content")
    stamps = _source_frame_pts(video)
    selected = {f.frame_idx: f for f in labels.frames}
    by_frame = defaultdict(list)
    for number, mark in enumerate(labels.observations):
        by_frame[mark.frame_idx].append((number, mark))
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    try:
        samples = []
        with VideoReader(video) as reader:
            if (reader.info.width, reader.info.height) != (labels.source.width, labels.source.height):
                raise ValueError("source dimensions differ from reviewed dimensions")
            for index, _, image in reader.frames():
                reference = selected.pop(index, None)
                if reference is None:
                    continue
                if (index >= len(stamps) or abs(stamps[index] - stamps[0] - reference.t) > 1e-5
                        or (reference.source_pts_s is not None
                            and abs(stamps[index] - reference.source_pts_s) > 1e-5)):
                    raise ValueError(f"source clock differs at frame {index}")
                ok, png = cv2.imencode(".png", image)
                if not ok or hashlib.sha256(png.tobytes()).hexdigest() != reference.image_sha256:
                    raise ValueError(f"original frame pixels differ at frame {index}")
                for number, mark in by_frame[index]:
                    x0, y0, x1, y1 = mark.extent_xyxy
                    bounds = (math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1))
                    left, top, right, bottom = bounds
                    name = f"frame-{index:06d}-object-{number:04d}.png"
                    if not cv2.imwrite(str(out / name), image[top:bottom, left:right]):
                        raise ValueError(f"failed to write sample from frame {index}")
                    samples.append(dict(**mark.model_dump(), image=name, image_sha256=sha256_file(out / name),
                                        crop_xyxy=bounds, source_frame_sha256=reference.image_sha256,
                                        t=reference.t, source_pts_s=stamps[index]))
                if not selected:
                    break
        if selected or sha256_file(video) != labels.source.sha256 or labels_path.read_bytes() != raw:
            raise ValueError("source frames missing or an input changed during extraction")
        report = dict(schema_version=1, kind="reviewed_streak_samples", use=labels.use,
                      source=labels.source.model_dump(), labels_sha256=hashlib.sha256(raw).hexdigest(),
                      review_method=labels.review_method, reviewer=labels.reviewer,
                      reviewed_at=labels.reviewed_at.isoformat(), endpoint_semantics=labels.endpoint_semantics,
                      coordinates="source pixels; crop_xyxy uses exclusive right and bottom edges",
                      samples=samples)
        (out / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return report
    except BaseException:
        shutil.rmtree(out)
        raise
