"""Private, consent-scoped intake of an original practice video."""
from __future__ import annotations

import enum
import json
import os
import shutil
import stat
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from juggletrack.pipeline.source_binding import sha256_file

class PracticeSourceKind(str, enum.Enum):
    camera_original = "camera-original"
    published_copy = "published-copy"
    unknown = "unknown"


class PracticeContinuity(str, enum.Enum):
    continuous = "continuous"
    edited = "edited"
    unknown = "unknown"


class PracticeAllowedUse(str, enum.Enum):
    private_review = "private-review"
    private_evaluation = "private-evaluation"
    training = "training"


def _signature(path: Path) -> tuple[int, int, int, int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def intake_practice_video(
    video: Path,
    out: Path,
    *,
    creator_group: str,
    session_group: str,
    source_kind: str,
    continuity: str,
    allowed_use: list[str],
    permission_note: str | None = None,
) -> dict:
    """Copy original bytes and write a minimal private provenance manifest."""
    from juggletrack.data.review import _source_frame_pts
    from juggletrack.video.reader import VideoReader

    if not video.is_file():
        raise ValueError("input must be a regular video file")
    creator_group, session_group = creator_group.strip(), session_group.strip()
    if not creator_group or not session_group:
        raise ValueError("creator and session groups must be nonblank")
    if source_kind not in PracticeSourceKind:
        raise ValueError(f"source kind must be one of {', '.join(PracticeSourceKind)}")
    if continuity not in PracticeContinuity:
        raise ValueError(f"continuity must be one of {', '.join(PracticeContinuity)}")
    if out.exists() or out.is_symlink():
        raise ValueError("output directory must be new")
    if not allowed_use:
        raise ValueError("at least one explicit allowed use is required")
    if any(use not in PracticeAllowedUse for use in allowed_use):
        raise ValueError(f"allowed use must be one of {', '.join(PracticeAllowedUse)}")
    if len(set(allowed_use)) != len(allowed_use):
        raise ValueError("allowed uses must not contain duplicates")
    if permission_note is not None and not permission_note.strip():
        raise ValueError("permission note must contain text when supplied")

    out.parent.mkdir(parents=True, exist_ok=True)
    source_sig = _signature(video)
    out.mkdir(mode=0o700)
    try:
        os.chmod(out, stat.S_IRWXU)
        suffix = video.suffix
        stored = out / ("original" + suffix)
        shutil.copyfile(video, stored)
        os.chmod(stored, stat.S_IRUSR | stat.S_IWUSR)
        copied_hash = sha256_file(stored)
        copied_sig = _signature(stored)

        # Decode all native frames and collect post-rotation dimensions. This is
        # independent of the stricter native PTS probe below.
        with VideoReader(stored) as reader:
            width, height = reader.info.width, reader.info.height
            decoded = sum(1 for _ in reader.frames())
        if decoded == 0:
            raise ValueError("video contains no decodable frames")

        clock: dict
        try:
            pts = _source_frame_pts(stored)
        except (ValueError, OSError):
            clock = {"available": False, "basis": "unavailable", "reason": "native_pts_unavailable"}
        else:
            if len(pts) != decoded:
                clock = {"available": False, "basis": "unavailable",
                         "reason": "native_pts_decoded_frame_count_mismatch"}
            else:
                clock = {
                    "available": True,
                    "basis": "ffprobe stream time_base multiplied by native frame pts",
                    "first_pts_seconds": pts[0],
                    "last_pts_seconds": pts[-1],
                    "span_seconds": pts[-1] - pts[0],
                }

        if _signature(video) != source_sig or sha256_file(video) != copied_hash:
            raise ValueError("source changed during intake or copy differs from source")
        if _signature(stored) != copied_sig:
            raise ValueError("copied video changed during intake")
        manifest = {
            "schema_version": 1,
            "creator_group": creator_group,
            "session_group": session_group,
            "classification": {"source_kind": source_kind, "continuity": continuity},
            "allowed_uses": allowed_use,
            "intake_time_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "video": {
                "filename": stored.name,
                "sha256": copied_hash,
                "decoded_frame_count": decoded,
                "displayed_dimensions_px": {"width": width, "height": height},
                "native_pts_clock": clock,
            },
        }
        if permission_note is not None:
            manifest["permission_note"] = permission_note.strip()
        fd, tmp_name = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=out)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(json.dumps(manifest, indent=2) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp_name, out / "manifest.json")
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        return manifest
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
