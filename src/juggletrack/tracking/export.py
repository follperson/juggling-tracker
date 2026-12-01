"""Write reproducible offline track identity exports."""
from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

from juggletrack.eval.benchmark import _implementation_sha256, _sha256
from juggletrack.eval.reviewed_centers import same_frame_time
from juggletrack.pipeline.offline import parse_detections_jsonl
from juggletrack.pipeline.source_binding import check_detector_source
from juggletrack.tracking.offline import associate_detections
from juggletrack.types import Detection
from juggletrack.video.reader import VideoReader


def _checked_video(video: Path, rows: list[Detection]) -> dict:
    """Bind an explicitly supplied recording to the export on its decoded frame clock."""
    digest = _sha256(video)
    per_frame = {}
    for row in rows:
        # Store the range so every detection on this frame passes the clock check.
        earliest, latest = per_frame.get(row.frame_idx, (row.t, row.t))
        per_frame[row.frame_idx] = min(earliest, row.t), max(latest, row.t)
    with VideoReader(video) as reader:
        if per_frame:
            for idx, t, _ in reader.frames():
                times = per_frame.pop(idx, None)
                if times and not all(same_frame_time(t, value) for value in times):
                    raise ValueError(f'detection timestamp disagrees with source video at frame {idx}')
                if not per_frame:
                    break
            if per_frame:
                raise ValueError(f'detection frame {min(per_frame)} is outside decoded source')
        info = reader.info
    if _sha256(video) != digest:
        raise ValueError('source changed during track export')
    return {'source_sha256': digest, 'width': info.width, 'height': info.height,
            'clock': 'session_seconds_zero_at_first_source_pts'}


def export_tracks(
    detections: Path, out: Path, *, method: str = "motion",
    max_gap_s: float = .2, max_distance: float = .08, video: Path | None = None,
) -> int:
    """Export observed detections, refusing existing output paths atomically."""
    detections, out = Path(detections), Path(out)
    if out.exists() or out.is_symlink():
        raise ValueError("output must be a new file")
    if out.resolve() == detections.resolve():
        raise ValueError("output must not overwrite the detection input")
    try:
        source_bytes = detections.read_bytes()
        binding = (check_detector_source(detections, video,
                   detections_sha256=hashlib.sha256(source_bytes).hexdigest())
                   if video is not None else "not_checked")
        rows = parse_detections_jsonl(io.BytesIO(source_bytes), detections)
        if any(d.t < 0 for d in rows):
            raise ValueError("detection timestamps must be nonnegative")
        points = associate_detections(rows, method=method, max_gap_s=max_gap_s,
                                      max_distance=max_distance)
        report = {
            "schema_version": 1, "purpose": "review_identities_not_catch_events",
            "meta": {
                "detections_sha256": hashlib.sha256(source_bytes).hexdigest(),
                "implementation_sha256": _implementation_sha256(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "method": method, "max_gap_s": max_gap_s, "max_distance": max_distance,
                "no_interpolation": True, "ids_never_reused": True,
                "detector_source_binding": binding,
            },
            "points": [{"source_row": p.detection_index, "track_id": p.track_id,
                        **p.detection.model_dump(mode="json")} for p in points],
        }
        if video is not None:
            report["meta"]["source_video"] = _checked_video(video, rows)
        payload = (json.dumps(report, indent=1) + "\n").encode()
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".tracks-", dir=out.parent)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            # link is atomic and fails if another writer created the destination.
            os.link(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
    except FileExistsError as exc:
        raise ValueError("output must be a new file") from exc
    return len(points)
