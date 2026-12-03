"""A correction can replace a wrong center, but cannot erase it from the full-window audit."""

import hashlib
import json

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.eval.seed_chain import score_seed_chain
from tests.test_seed_inspections import inputs


def read(path):
    return json.loads(path.read_bytes())


def dump(path, obj):
    path.write_text(json.dumps(obj))
    return path


def scene(tmp_path):
    manifest, labels, first, restart = inputs(tmp_path)
    gallery = read(manifest)
    marks = read(labels)
    for m in marks["frames"]:
        m.update(state="falling", center={"x": 0.5, "y": 0.5})
    marks["frames"][3].update(state="occluded", center=None)
    dump(labels, marks)

    a = read(restart)  # seven native rows starting at frame 1
    a["frames"][1]["center_px"] = [90, 40]  # wrong before later restart
    a["frames"][3]["center_px"] = [90, 40]  # wrong at the actual correction
    a.update(seed_origin="source_region", seed_box_px=[48, 32, 72, 48], seed_region_sha256="a" * 64)
    dump(first, a)
    b = read(restart)
    b["frames"] = b["frames"][3:6]
    b["frames"][0].update(status="seed", center_px=[60, 40])
    b["frames"][-1].update(status="abstained_no_pixel_component")
    b["frames"][-1].pop("center_px")
    b.update(seed_origin="source_region", seed_box_px=[48, 32, 72, 48], seed_region_sha256="b" * 64)
    b["seed"].update(frame_idx=4, t=b["frames"][0]["t"])
    dump(restart, b)
    # Reviewer declined the candidates for frame2, based on a fresh guide at0 and the seed at1.
    motion = {
        k: gallery[k]
        for k in (
            "schema_version",
            "source_sha256",
            "width",
            "height",
            "clock",
            "timestamp_mode",
            "source_pts_offset_s",
        )
    }
    motion.update(
        kind="seed_motion_candidate_review",
        previous_region_sha256="c" * 64,
        seed_region_sha256="a" * 64,
        tracker_status="abstained_no_pixel_component",
        candidates=[],
        frames=[],
    )
    for i in range(3):
        f = dict(gallery["frames"][i], frame_rgb_sha256=a["frames"][0]["frame_rgb_sha256"])
        if i < 2:
            f["box_px"] = [48, 32, 72, 48]
        motion["frames"].append(f)
    declined = dump(tmp_path / "declined.json", motion)
    return manifest, labels, first, restart, declined


def test_cli_fixed_window_counts_prior_wrong_and_missing_after_last_stop(tmp_path):
    manifest, labels, first, restart, declined = scene(tmp_path)
    result = tmp_path / "audit.json"
    args = [
        "seed-chain-eval",
        *map(str, (manifest, labels, first, restart)),
        "--radius-px",
        "4",
        "--declined-review",
        str(declined),
        "--out",
        str(result),
    ]
    run = CliRunner().invoke(app, args)
    assert run.exit_code == 0, run.output
    report = read(result)
    assert [r["frame_idx"] for r in report["frames"]] == list(range(1, 8))
    assert [r["segment"] for r in report["frames"]] == [0, 0, 0, 1, 1, 1, 1]
    assert report["excluded"] == dict(initial_seed=1, restart_seed=1, occluded=1)
    assert report["unscored_observations"]["with_restarts"] == {"occluded": 1}
    correction = report["frames"][3]
    assert correction["replaced"]["score"] == "outside_radius"
    assert correction["with_restarts"]["center_px"] is None
    assert report["all_visible_before_correction"]["with_restarts"] == dict(
        matched=1, outside_radius=2, missing=2
    )
    assert report["totals"]["with_restarts"] == dict(matched=1, outside_radius=1, missing=2)
    assert report["all_visible_before_correction"]["initial_only"] == dict(
        matched=3, outside_radius=2, missing=0
    )
    assert report["before_correction_by_state"] == {
        "falling": report["all_visible_before_correction"]
    }
    assert report["frames"][-1]["with_restarts"]["score"] == "missing"
    assert report["distinct_region_artifacts"] == 3 and report["restarts"] == 1
    assert (
        report["declined_reviews"][0]["review_sha256"]
        == hashlib.sha256(declined.read_bytes()).hexdigest()
    )
    assert [r["role"] for r in report["regions"][0]["uses"]] == ["seed", "guide"]
    assert CliRunner().invoke(app, args).exit_code != 0


@pytest.mark.parametrize(
    "case",
    ["order", "repeat", "early", "late", "unrelated", "identity", "duplicate_decline", "unused"],
)
def test_invalid_windows_and_cross_ball_evidence_fail(tmp_path, case):
    manifest, label_path, initial, restart, declined = scene(tmp_path)
    paths = [initial, restart]
    kwargs = {}
    if case == "order":
        paths.reverse()
    if case == "repeat":
        paths.append(restart)
    if case == "early":
        kwargs["through_frame"] = 3
    if case == "late":
        kwargs["through_frame"] = 8
    if case in ("unrelated", "identity", "duplicate_decline"):
        v = read(declined)
        if case == "unrelated":
            v["seed_region_sha256"] = "d" * 64
        if case == "identity":
            v["frames"][1]["box_px"] = [45, 32, 69, 48]
        dump(declined, v)
        kwargs["declined_reviews"] = (
            [declined, declined] if case == "duplicate_decline" else [declined]
        )
    if case == "unused":
        kwargs["motion_reviews"] = [declined]
    with pytest.raises(ValueError):
        score_seed_chain(manifest, label_path, paths, radius_px=4, **kwargs)


def test_common_horizon_and_single_track(tmp_path):
    manifest, label_path, initial, restart, _ = scene(tmp_path)
    report = score_seed_chain(manifest, label_path, [initial], radius_px=4, through_frame=2)
    assert len(report["frames"]) == 2
    assert report["totals"]["initial_only"] == report["totals"]["with_restarts"]
    assert report["all_visible_before_correction"] == report["totals"]
    assert report["restarts"] == 0


def test_copied_tracker_labels_excluded_in_all_denominators(tmp_path):
    manifest, label_path, initial, restart, _ = scene(tmp_path)
    labels = read(label_path)
    row = labels["frames"][2]
    row["center_origin"] = "confirmed_tracker"
    evidence = read(manifest)
    evidence.update(
        kind="experimental_pixel_track_overlay",
        tracker_report_sha256="d" * 64,
        frames=[dict(frame_idx=2, status="observed", center=row["center"])],
    )
    labels["model_evidence"] = evidence
    dump(label_path, labels)
    report = score_seed_chain(manifest, label_path, [initial, restart], radius_px=4)
    assert report["frames"][1]["excluded"] == "confirmed_tracker"
    assert report["all_visible_before_correction"]["with_restarts"]["outside_radius"] == 1
    assert report["totals"]["with_restarts"]["outside_radius"] == 0
