"""Compare an edited live replay with a source-bound detector stream."""
import hashlib
from pathlib import Path

from juggletrack.data.drop_interval_timeline import validate_replay_timeline
from juggletrack.eval.assisted_edits import detection_edits
from juggletrack.eval.drop_warning import _score_replay
from juggletrack.pipeline.source_binding import check_detector_source, sha256_file


def score_assisted_warning(
    video: Path, parent: Path, edited: Path, timeline: dict, pts: list[float], trials: list,
    *, source_hash: str, stream_hash: str, source_size: tuple[int, int] | None,
) -> dict:
    validate_replay_timeline(timeline, source_hash, stream_hash)
    if timeline.get("detector_source_binding") != "unbound":
        raise ValueError("assisted comparison requires an unbound edited replay")
    parent_bytes = parent.read_bytes()
    parent_hash = hashlib.sha256(parent_bytes).hexdigest()
    binding = check_detector_source(parent, video, detections_sha256=parent_hash)
    if binding != "verified_detector_source":
        raise ValueError("parent detections require a matching source-bound analysis.json")
    edited_bytes = edited.read_bytes()
    if hashlib.sha256(edited_bytes).hexdigest() != stream_hash:
        raise ValueError("edited detections changed before comparison")
    edits = detection_edits(parent_bytes, edited_bytes, pts)
    processed = timeline.get("frames_processed")
    if type(processed) is not int or not edits[-1]["frame_idx"] < processed <= len(pts):
        raise ValueError("replay must cover all changed frames")
    if sha256_file(parent) != parent_hash or sha256_file(edited) != stream_hash:
        raise ValueError("detections changed while comparing the streams")
    report = _score_replay(timeline, pts, trials, source_size=source_size)
    report.update(
        purpose="reviewer_assisted_warning_comparison",
        assisted_comparison={
            "parent_detections_sha256": parent_hash,
            "parent_binding": binding,
            "edited_binding": "unbound",
            "changed_frames": edits,
            "qualification": (
                "Reviewer-selected comparison with raw detector output. Differences describe "
                "the supplied streams. They do not prove edit history or automatic accuracy."
            ),
        },
    )
    return report
