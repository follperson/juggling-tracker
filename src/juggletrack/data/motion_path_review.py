"""Export competing five-frame paths and the native source frames needed to review them."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from juggletrack.data.review import export_source_review
from juggletrack.detect import motion_paths, temporal
from juggletrack.pipeline.source_binding import sha256_file


def _window(stage, gallery, first, fixed_camera, through):
    history = -min(temporal.RECIPE["background_offsets_frames"])
    lookahead = temporal.RECIPE["lookahead_frames"]
    frames = gallery["frames"]
    grays = []

    def pixels():
        for i, frame in enumerate(frames):
            image = cv2.imread(str(stage/"source"/frame["image"]), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (gallery["height"], gallery["width"]):
                raise ValueError("could not read the native source frame")
            if not fixed_camera and first <= frame["frame_idx"] < first + 5:
                grays.append(temporal.working_gray(image))
            yield i, frame["t"], image

    rows = []
    for row in temporal.temporal_frames(pixels(), occupancy_context=True):
        if row["status"] == "REVIEW_ONLY":
            frame = frames[row["frame"]]
            rows.append(dict(row, frame=frame["frame_idx"], source_pts_s=frame["source_pts_s"],
                             image="source/"+frame["image"], image_sha256=frame["image_sha256"]))
    if ([row["frame"] for row in rows] != list(range(first, first+5)) or
            any(row["available_t"] != frames[history+i+lookahead]["t"] for i, row in enumerate(rows))):
        raise ValueError("the five component rows disagree with the native source window")
    steps = None if fixed_camera else [motion_paths.camera_step(a, b) for a, b in zip(grays, grays[1:])]
    if through is not None and through[1] >= len(rows[through[0]-first]["candidates"]):
        raise ValueError("selected component index does not exist on the requested source frame")
    anchor = (through[0]-first, through[1]) if through is not None else None
    search = motion_paths.rank_paths(rows, steps, through=anchor)
    comparison = {} if fixed_camera else {"fixed_camera_search": motion_paths.rank_paths(rows, through=anchor)}
    recipe = dict(temporal.OCCUPANCY_RECIPE)
    return dict(schema_version=1, kind="offline_motion_path_review", source_sha256=gallery["source_sha256"],
                width=gallery["width"], height=gallery["height"], clock=gallery["clock"],
                timestamp_mode=gallery["timestamp_mode"], source_pts_offset_s=gallery["source_pts_offset_s"],
                source_manifest="source/manifest.json", frames=rows, first_frame=first, last_frame=first+4,
                available_frame=first+4+lookahead, available_t=rows[-1]["available_t"],
                delay_from_start_s=rows[-1]["available_t"]-rows[0]["observed_t"],
                delay_from_end_s=rows[-1]["available_t"]-rows[-1]["observed_t"],
                camera_mode="fixed" if fixed_camera else "estimated_translation",
                through_source_component=list(through) if through is not None else None,
                occupancy_recipe=recipe,
                occupancy_recipe_sha256=hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest(),
                temporal_implementation_sha256=sha256_file(Path(temporal.__file__)),
                path_recipe=motion_paths.RECIPE,
                path_implementation_sha256=sha256_file(Path(motion_paths.__file__)), search=search, **comparison)


def export_motion_paths(video: Path, out: Path, *, first: int, fixed_camera: bool = False,
                        through: tuple[int, int] | None = None) -> dict:
    history = -min(temporal.RECIPE["background_offsets_frames"])
    if first < history:
        raise ValueError(f"first source frame must be at least {history} to supply the background")
    if through is not None and (not first <= through[0] < first+5 or through[1] < 0):
        raise ValueError("--through requires a frame inside the five-frame window and a nonnegative component index")
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    try:
        with TemporaryDirectory(dir=out.parent, prefix=".motion-paths-") as temp:
            stage = Path(temp)/"review"
            stage.mkdir(mode=0o700)
            last_input = first+4+temporal.RECIPE["lookahead_frames"]
            gallery = export_source_review(video, stage/"source", frames=(first-history, last_input),
                                           max_frames=last_input-first+history+1)
            report = _window(stage, gallery, first, fixed_camera, through)
            raw = json.dumps(report, indent=2, allow_nan=False)+"\n"
            (stage/"report.json").write_text(raw, encoding="utf-8")
            template = Path(__file__).with_name("motion_paths.html").read_text(encoding="utf-8")
            (stage/"index.html").write_text(template.replace("<!--PATH-REPORT-->", raw.replace("<", r"\u003c")),
                                            encoding="utf-8")
            if sha256_file(video) != gallery["source_sha256"]:
                raise ValueError("source changed during motion-path review")
            stage.replace(out)
    except BaseException:
        try:
            out.rmdir()
        except OSError:
            pass
        raise
    return report
