"""Validate and compare human edits to saved detection streams."""
from __future__ import annotations

import math
from collections import Counter

from juggletrack.data.warning_review import strict_json_object
from juggletrack.types import Detection

_FIELDS = {"frame_idx", "t", "x", "y", "w", "h", "confidence"}
_NUMERIC = ("t", "x", "y", "w", "h", "confidence")


def _read(data: bytes, label: str, pts: list[float]) -> dict[int, list[dict[str, int | float]]]:
    by_frame: dict[int, list[dict[str, int | float]]] = {}
    for lineno, line in enumerate(data.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = strict_json_object(line, label="detection")
            unknown = row.keys() - _FIELDS
            if unknown:
                raise ValueError(f"unknown fields: {', '.join(sorted(unknown))}")
            if "frame_idx" not in row or type(row["frame_idx"]) is not int:
                raise ValueError("frame_idx must be an integer")
            idx = row["frame_idx"]
            if idx < 0 or idx >= len(pts):
                raise ValueError(f"frame_idx {idx} is outside the source")
            for field in _NUMERIC:
                value = row.get(field, {"w": 0.0, "h": 0.0, "confidence": 1.0}.get(field))
                try:
                    valid_number = type(value) in (int, float) and math.isfinite(value)
                except OverflowError:
                    valid_number = False
                if not valid_number:
                    raise ValueError(f"{field} must be finite numeric")
                row[field] = float(value)
            if abs(row["t"] - (pts[idx] - pts[0])) > 0.001:
                raise ValueError("t does not match native relative PTS within 1 ms")
            if any(not 0 <= row[field] <= 1 for field in ("x", "y", "w", "h")):
                raise ValueError("invalid normalized detection position or size")
            if not 0 <= row["confidence"] <= 1:
                raise ValueError("confidence must be in [0, 1]")
            # Normalize missing default-valued Detection fields for stable comparison.
            normalized = Detection.model_validate(row).model_dump()
            by_frame.setdefault(idx, []).append(normalized)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"{label}:{lineno}: {exc}") from exc
    return by_frame


def detection_edits(parent: bytes, edited: bytes, pts: list[float]) -> list[dict]:
    """Return changed frames as ordered full Detection rows; reject no-op edits."""
    if (not pts or any(type(t) not in (int, float) or not math.isfinite(t) for t in pts)
            or any(b <= a for a, b in zip(pts, pts[1:]))):
        raise ValueError("pts must be a nonempty, finite, strictly increasing timeline")
    before = _read(parent, "parent", pts)
    after = _read(edited, "edited", pts)
    changes = []
    for idx in sorted(before.keys() | after.keys()):
        old, new = before.get(idx, []), after.get(idx, [])
        if old != new:
            # Detection.model_dump gives each row the same field order.
            order_only = Counter(tuple(r.values()) for r in old) == Counter(
                tuple(r.values()) for r in new)
            changes.append(dict(frame_idx=idx, before=old, after=new, order_only=order_only))
    if not changes:
        raise ValueError("edited detections contain no changes")
    return changes
