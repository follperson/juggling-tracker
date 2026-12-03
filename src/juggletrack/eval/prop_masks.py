"""Measure a segmented prop against marked pixels on the same native phone frame."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Annotated, Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from juggletrack.eval.focal_track import _Frame, _Gallery, _read_hashed

_Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
_Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
_LABELS = ("target", "hand", "background", "other_prop")
_PNG = b"\x89PNG\r\n\x1a\n"


class _SourceFrame(_Frame):
    image_sha256: _Digest | None = None


class _SourceGallery(_Gallery):
    frames: list[_SourceFrame] = Field(min_length=1)


class _FrameBinding(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    schema_version: Literal[1]
    source_sha256: _Digest
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    frame_idx: int = Field(ge=0)
    source_pts_s: float
    frame_png_sha256: _Digest
    focal_id: _Name


class _Polygon(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    label: Literal["target", "hand", "background", "other_prop"]
    points: list[tuple[int, int]] = Field(min_length=3)


class _Review(_FrameBinding):
    kind: Literal["prop_pixel_review"]
    review_method: Literal["human", "model_assisted", "synthetic"]
    visibility: Literal["visible", "absent", "uncertain"]
    polygons: list[_Polygon]


class _Prediction(_FrameBinding):
    kind: Literal["prop_mask_prediction"]
    method: _Name
    inputs: _Name
    mask_sha256: _Digest
    mask_png_base64: str


def _native_png(manifest: Path, row: _SourceFrame) -> tuple[bytes, str]:
    # source-review writes direct PNGs; prefix galleries share their parent's frames/.
    filename = f"frame_{row.frame_idx:08d}.png"
    if row.image not in (filename, f"../frames/{filename}"):
        raise ValueError("expected a native source-review PNG for the selected index")
    raw = (manifest.parent / row.image).read_bytes()
    png_digest = hashlib.sha256(raw).hexdigest()
    if row.image_sha256 is not None and row.image_sha256 != png_digest:
        raise ValueError("source PNG differs from the exported gallery digest")
    return raw, png_digest


def _native_frame(manifest: Path, frame_idx: int, focal_id: str):
    gallery, digest = _read_hashed(manifest, _SourceGallery)
    rows = [row for row in gallery.frames if row.frame_idx == frame_idx]
    if len(rows) != 1:
        raise ValueError("need exactly one gallery entry for the selected source frame")
    row = rows[0]
    if (
        abs(row.t - (row.source_pts_s - gallery.source_pts_offset_s)) > 1e-7
        or abs(row.offset_s - (row.t - gallery.target_t)) > 1e-7
    ):
        raise ValueError("gallery timestamp disagrees with native frame PTS")
    raw, png_digest = _native_png(manifest, row)
    image = _decode_png(raw, gallery.width, gallery.height)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected the original native color PNG")
    return (
        _FrameBinding(
            schema_version=1,
            source_sha256=gallery.source_sha256,
            width=gallery.width,
            height=gallery.height,
            frame_idx=frame_idx,
            source_pts_s=row.source_pts_s,
            frame_png_sha256=png_digest,
            focal_id=focal_id,
        ),
        digest,
        image,
    )


def _decode_png(raw: bytes, width: int, height: int):
    if not raw.startswith(_PNG):
        raise ValueError("expected a lossless PNG")
    if (int.from_bytes(raw[16:20]), int.from_bytes(raw[20:24])) != (width, height):
        raise ValueError("PNG dimensions differ from the native gallery frame")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8 or image.shape[:2] != (height, width):
        raise ValueError("invalid native 8-bit PNG")
    return image


def _binary_mask(raw, binding):
    mask = _decode_png(raw, binding.width, binding.height)
    if mask.ndim != 2 or np.any((mask != 0) & (mask != 255)):
        raise ValueError("prediction must be a single-channel PNG with values 0 and 255 only")
    return mask != 0


def bind_prop_mask(
    manifest: Path, mask: Path, *, frame_idx: int, focal_id: str, method: str, inputs: str
) -> dict:
    """Package the producer's declared frame, focal identity and exact binary image."""
    binding, _, _ = _native_frame(manifest, frame_idx, focal_id)
    raw = mask.read_bytes()
    _binary_mask(raw, binding)
    return _Prediction(
        **binding.model_dump(),
        kind="prop_mask_prediction",
        method=method,
        inputs=inputs,
        mask_sha256=hashlib.sha256(raw).hexdigest(),
        mask_png_base64=base64.b64encode(raw).decode(),
    ).model_dump()


def _reviewed_pixels(review):
    labels = np.zeros((review.height, review.width), np.uint8)
    for polygon in review.polygons:
        if any(not (0 <= x < review.width and 0 <= y < review.height) for x, y in polygon.points):
            raise ValueError("polygon vertex outside native frame")
        points = np.array(polygon.points, np.int32)
        if len(set(polygon.points)) != len(points) or cv2.contourArea(points) == 0:
            raise ValueError("a polygon needs distinct vertices and positive area")
        # Rasterize only its bounding rectangle. Boundaries count as marked pixels.
        x, y, width, height = cv2.boundingRect(points)
        covered = np.zeros((height, width), np.uint8)
        cv2.fillPoly(covered, [points], 1, offset=(-x, -y))
        selection = covered.astype(bool)
        region = labels[y : y + height, x : x + width]
        value = _LABELS.index(polygon.label) + 1
        if np.any(selection & (region != 0) & (region != value)):
            raise ValueError("conflicting reviewed labels overlap on native pixels")
        region[selection] = value
    if (review.visibility == "visible") != bool(np.any(labels == 1)):
        raise ValueError("only a visible target may have target marks and it needs at least one")
    return labels


def _read_pixel_review(manifest, review_path):
    review, review_digest = _read_hashed(review_path, _Review)
    binding, manifest_digest, image = _native_frame(manifest, review.frame_idx, review.focal_id)
    if review.model_dump(include=set(_FrameBinding.model_fields)) != binding.model_dump():
        raise ValueError("review source, frame, geometry or PNG digest differs from gallery")
    return review, review_digest, binding, manifest_digest, image, _reviewed_pixels(review)


def score_prop_masks(
    manifest: Path,
    review_path: Path,
    prediction: Path,
    *,
    compare: Path | None = None,
    video: Path | None = None,
):
    """Score only explicitly marked pixels, with a whole-frame negative for reviewed absence."""
    review, review_digest, binding, manifest_digest, image, labels = _read_pixel_review(
        manifest, review_path
    )
    keys = set(_FrameBinding.model_fields)
    sizes = np.bincount(labels.ravel(), minlength=5)
    report = dict(
        **binding.model_dump(),
        kind="prop_pixel_agreement",
        visibility=review.visibility,
        review_method=review.review_method,
        manifest_sha256=manifest_digest,
        review_sha256=review_digest,
        marked_px={name: int(sizes[i]) for i, name in enumerate(_LABELS, 1)},
        predictions={},
    )
    if video is not None:
        from juggletrack.data.verify_pixel_frames import verify_pixel_frames

        verify_pixel_frames(
            video,
            source_sha256=binding.source_sha256,
            frames=[(binding.frame_idx, binding.source_pts_s, image)],
        )
        report["original_video_verified"] = True
    paths = {"primary": prediction}
    if compare is not None:
        paths["comparison"] = compare
    for name, path in paths.items():
        pred, pred_digest = _read_hashed(path, _Prediction)
        if pred.model_dump(include=keys) != binding.model_dump():
            raise ValueError("prediction differs from the reviewed source frame or focal identity")
        raw = base64.b64decode(pred.mask_png_base64, validate=True)
        if hashlib.sha256(raw).hexdigest() != pred.mask_sha256:
            raise ValueError("prediction PNG digest differs")
        selected = _binary_mask(raw, binding)
        covered = np.bincount(labels[selected], minlength=5)
        emitted = int(covered.sum())
        report["predictions"][name] = dict(
            method=pred.method,
            inputs=pred.inputs,
            prediction_sha256=pred_digest,
            mask_sha256=pred.mask_sha256,
            predicted_px=emitted,
            unmarked_predicted_px=int(covered[0]),
            covered_px={label: int(covered[i]) for i, label in enumerate(_LABELS, 1)},
            fraction_of_marked={
                label: float(covered[i] / sizes[i]) if sizes[i] else None
                for i, label in enumerate(_LABELS, 1)
            },
            false_pixels_on_absent_frame=emitted if review.visibility == "absent" else None,
        )
    return report
