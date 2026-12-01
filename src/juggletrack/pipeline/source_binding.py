"""Content binding for named saved raw detector streams.

This is local provenance evidence, not authentication of untrusted metadata.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from juggletrack.types import Detection


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_bound_stream(detections: Iterable[Detection], path: Path) -> str:
    """Publish complete JSONL and return the digest of this writer's exact bytes.

    Hash the temporary stream while serializing: rereading the destination could
    instead hash a concurrent writer's replacement and associate it to our source.
    """
    digest = hashlib.sha256()
    fd, name = tempfile.mkstemp(prefix=".detections-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            for detection in detections:
                payload = (detection.model_dump_json() + "\n").encode("utf-8")
                stream.write(payload)
                digest.update(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return digest.hexdigest()


def write_report_atomically(path: Path, text: str) -> None:
    """Replace a report with complete JSON, never a partly written report."""
    fd, name = tempfile.mkstemp(prefix=".analysis-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def check_detector_source(
    detections: Path, video: str | Path, *, detections_sha256: str,
) -> str:
    """Check an exact stream's detector provenance when its sibling report has it.

    A missing/stale/unrelated report leaves a legacy stream unbound. File names,
    video_path, matching dimensions and timestamps alone never certify origin.
    Moving a stream with its matching report preserves the content binding.
    """
    try:
        report = json.loads(detections.with_name("analysis.json").read_bytes())
    except (FileNotFoundError, ValueError):
        return "unbound"
    meta = report.get("meta", {}) if isinstance(report, dict) else {}
    if not isinstance(meta, dict):
        return "unbound"
    expected = meta.get("detector_source_sha256")
    if (meta.get("detector_binding_version") != 1
            or meta.get("detector_detections_filename") != detections.name
            or meta.get("detector_detections_sha256") != detections_sha256
            or not isinstance(expected, str) or len(expected) != 64
            or any(c not in "0123456789abcdef" for c in expected)):
        return "unbound"
    if sha256_file(video) != expected:
        raise ValueError("saved detector stream source SHA-256 disagrees with supplied video")
    return "verified_detector_source"
