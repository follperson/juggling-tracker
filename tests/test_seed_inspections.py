"""Seeded tracks must be compared on the same independently placed native centers."""

import hashlib
import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.eval.seed_inspections import score_seed_inspections


def inputs(tmp_path):
    base = dict(
        schema_version=1,
        source_sha256="a" * 64,
        width=120,
        height=80,
        source_pts_offset_s=3.0,
        clock="session_seconds_zero_at_first_source_pts",
        timestamp_mode="ffprobe_frame_pts_no_fallback",
    )
    pixels = np.zeros((80, 120, 3), np.uint8)
    rgb = hashlib.sha256(pixels.tobytes()).hexdigest()
    paths = [
        tmp_path / name for name in ("manifest.json", "review.json", "primary.json", "alt.json")
    ]
    times = [0, 0.039, 0.084, 0.129, 0.170, 0.211, 0.251, 0.291]
    frames = []
    for i, t in enumerate(times):
        filename = f"frame_{i:08d}.png"
        assert cv2.imwrite(str(tmp_path / filename), pixels)
        frames.append(dict(frame_idx=i, t=t, source_pts_s=t + 3, image=filename, offset_s=t))
    gallery = dict(**base, target_t=0.0, frames=frames)
    marks = [
        dict(**f, state=s, center={"x": 0.5, "y": 0.5} if s in ("held", "falling") else None)
        for f, s in zip(
            frames, ["held", "held", "falling", "held", "occluded", "uncertain", None, "held"]
        )
    ]
    review = dict(
        gallery, frames=marks, kind="focal_flight_review", focal_id="bag", review_method="synthetic"
    )

    def track(xs, limit):
        rows = []
        for i, x in enumerate(xs, start=1):
            row = dict(frame_idx=i, t=times[i], frame_rgb_sha256=rgb)
            if x is None:
                row["status"] = "abstained_no_pixel_component"
            else:
                row.update(status="seed" if i == 1 else "observed", center_px=[x, 40])
            rows.append(row)
        return dict(
            **base,
            purpose="experimental_pixel_track_not_catch_events",
            method="fixed",
            seed=dict(frame_idx=1, t=times[1], x=0.5, y=0.5, w=0.2, h=0.2),
            frames=rows,
            max_frames=limit,
        )

    objects = [gallery, review, track([60, 64, None], 6), track([60, 72, 60, 61, 60, 60, 60], 7)]
    for p, obj in zip(paths, objects):
        p.write_text(json.dumps(obj))
    return paths


def test_cli_compares_same_window_and_retains_per_frame_errors(tmp_path, monkeypatch):
    read = cv2.imread
    reads = []

    def record_read(path, mode):
        reads.append(path)
        return read(path, mode)

    monkeypatch.setattr(cv2, "imread", record_read)
    manifest, review, primary, alt = inputs(tmp_path)
    out = tmp_path / "score.json"
    args = [
        "seed-track-eval",
        *map(str, (manifest, review, primary)),
        "--radius-px",
        "4",
        "--compare",
        str(alt),
        "--out",
        str(out),
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert len(reads) == len(set(reads)) == 7
    report = json.loads(out.read_text())
    assert report["totals"] == {
        "primary": dict(matched=1, outside_radius=0, missing=1),
        "comparison": dict(matched=1, outside_radius=1, missing=0),
    }
    assert report["transitions"] == [
        dict(primary="matched", comparison="outside_radius", frames=1),
        dict(primary="missing", comparison="matched", frames=1),
    ]
    assert report["excluded"] == dict(
        outside_requested_window=2, seed=1, occluded=1, uncertain=1, unreviewed=1
    )
    assert report["frames"][2]["primary"]["distance_px"] == 4.0
    assert report["frames"][4]["comparison"]["center_px"] == [61, 40]
    assert report["frames"][4]["comparison"]["score"] is None
    assert (
        report["inspections"]["comparison"]["tracker_report_sha256"]
        == hashlib.sha256(alt.read_bytes()).hexdigest()
    )
    assert CliRunner().invoke(app, args).exit_code != 0
    assert json.loads(out.read_text()) == report


def test_copied_reference_excluded_and_exposure_is_reported(tmp_path):
    manifest, review, primary, _ = inputs(tmp_path)
    labels = json.loads(review.read_bytes())
    digest = hashlib.sha256(primary.read_bytes()).hexdigest()
    row = labels["frames"][2]
    row.update(center_origin="confirmed_tracker", center={"x": 64 / 120, "y": 0.5})
    labels["model_evidence"] = {
        k: labels[k]
        for k in (
            "source_sha256",
            "width",
            "height",
            "clock",
            "timestamp_mode",
            "source_pts_offset_s",
        )
    }
    labels["model_evidence"].update(
        kind="experimental_pixel_track_overlay",
        tracker_report_sha256=digest,
        frames=[dict(frame_idx=2, status="observed", center=row["center"])],
    )
    review.write_text(json.dumps(labels))
    score = score_seed_inspections(manifest, review, primary, radius_px=4.0)
    assert score["excluded"]["confirmed_tracker"] == 1
    assert score["totals"]["primary"] == dict(matched=0, outside_radius=0, missing=1)
    assert score["inspections"]["primary"]["overlay_in_reference_review"]


@pytest.mark.parametrize(
    "fault", ["rgb", "time", "source", "past_stop", "truncated", "size", "path", "seed", "nan"]
)
def test_inconsistent_or_unverified_inputs_fail(tmp_path, fault):
    manifest, review, primary, alt = inputs(tmp_path)
    data = json.loads(primary.read_bytes())
    row = data["frames"][1]
    if fault == "rgb":
        row["frame_rgb_sha256"] = "0" * 64
    if fault == "time":
        row["t"] += 0.01
    if fault == "source":
        data["source_sha256"] = "0" * 64
    if fault == "past_stop":
        data["frames"][1]["status"] = "abstained_ambiguous_components"
    if fault == "truncated":
        data["frames"].pop()
    if fault == "size":
        cv2.imwrite(str(tmp_path / "frame_00000002.png"), np.zeros((120, 80, 3), np.uint8))
    if fault == "path":
        for path in [manifest, review]:
            obj = json.loads(path.read_bytes())
            obj["frames"][1]["image"] = "../external.png"
            path.write_text(json.dumps(obj))
    if fault == "seed":
        for r in data["frames"]:
            r["frame_idx"] += 1
            r["t"] = json.loads(manifest.read_bytes())["frames"][r["frame_idx"]]["t"]
        data["seed"]["frame_idx"] += 1
        data["seed"]["t"] = data["frames"][0]["t"]
    if fault == "nan":
        row["t"] = float("nan")
    primary.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        score_seed_inspections(manifest, review, primary, radius_px=4.0, compare=alt)
