import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from juggletrack.eval.flight_reference import Flight, FlightReference
from juggletrack.types import CatchEvent, Detection
from tests.helpers import cascade_throws, juggle_tracks, write_test_video

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "flight_score.py"
_SIZE = (320, 240)
_FPS = 30.0


def _flight_score(out, data, *args, cwd=None):
    return subprocess.run(
        [sys.executable, str(_SCRIPT), str(out), "--root", str(data / "outputs"),
         "--csv-dir", str(data / "csv"), "--video-dir", str(data / "videos"), *map(str, args)],
        capture_output=True, text=True, cwd=cwd,
    )


def _save_clip(data, clip, *, labelled=True, clock_offset=0.0):
    """One clip in the Meschke layout: 24 clean cascade flights, labelled in whole pixels."""
    width, height = _SIZE
    tracks = juggle_tracks(cascade_throws(n_balls=3, per_ball=8))
    # One entry per frame, holding each ball's pixel position in that frame.
    frames = [[(round(d.x * width), round(d.y * height)) for d in balls] for balls in zip(*tracks)]

    detections = data / "outputs" / clip / "detections.jsonl"
    detections.parent.mkdir(parents=True)
    detections.write_text("".join(
        Detection(frame_idx=idx, t=idx / _FPS + clock_offset, x=px / width, y=py / height)
        .model_dump_json() + "\n"
        for idx, balls in enumerate(frames) for px, py in balls
    ))
    if labelled:
        (data / "csv").mkdir(exist_ok=True)
        (data / "videos").mkdir(exist_ok=True)
        rows = [",".join(f"{px},{py}" for px, py in balls) for balls in frames]
        (data / "csv" / f"{clip}.csv").write_text("\n".join(["0,1,2,3,4,5", *rows]) + "\n")
        write_test_video(data / "videos" / f"{clip}.MP4", n_frames=5, fps=_FPS, size=_SIZE)
    return detections


def _inputs(data):
    return {p: p.read_bytes() for p in data.rglob("*") if p.is_file()}


def test_scores_a_clean_cascade_and_repeats_byte_for_byte(tmp_path):
    data = tmp_path / "data"
    _save_clip(data, "cascade")
    before = _inputs(data)
    first, second = tmp_path / "first.json", tmp_path / "second.json"

    # Run outside any checkout: nothing may depend on the working directory.
    procs = [_flight_score(out, data, cwd=tmp_path) for out in (first, second)]

    assert [p.returncode for p in procs] == [0, 0], procs[0].stdout + procs[0].stderr
    assert first.read_bytes() == second.read_bytes()
    assert _inputs(data) == before
    report = json.loads(first.read_text())
    assert set(report["clips"]) == {"cascade"}
    clip = report["clips"]["cascade"]
    # The reference and the pipeline are separate code, and on clean footage
    # they agree on every one of the 24 throws.
    assert clip["trusted"] is True
    assert (clip["flights"], clip["catches"], clip["matched"]) == (24, 24, 24)
    assert (clip["duplicates"], clip["unmatched"], clip["missed"], clip["count_error"]) == (
        0, 0, 0, 0)
    assert (clip["explained"], clip["repeated"]) == (24, 0)
    # The pipeline's hand line is below the reference hand level here, so its
    # catches come a few frames after the reference landings.
    assert 0 < clip["offset_s"] < 0.1
    assert f"{clip['offset_s']:+.3f}" in procs[0].stdout
    assert (clip["fps"], clip["width"], clip["height"]) == (_FPS, *_SIZE)
    assert clip["frame_count"] == 5
    assert clip["video_sha256"] == hashlib.sha256(
        (data / "videos" / "cascade.MP4").read_bytes()).hexdigest()
    assert report["totals"]["all"] == report["totals"]["trusted"]
    assert report["totals"]["all"]["flights"] == 24
    for digest in (clip["detections_sha256"], clip["labels_sha256"],
                   report["meta"]["implementation_sha256"], report["meta"]["script_sha256"]):
        assert len(digest) == 64
    assert "cascade" in procs[0].stdout and "TRUSTED (1 clips)" in procs[0].stdout


@pytest.mark.parametrize("alias", ["same-path", "hardlink", "symlink", "named-detections"])
def test_refuses_to_overwrite_an_input(alias, tmp_path):
    data = tmp_path / "data"
    detections = _save_clip(data, "a")
    _save_clip(data, "b")
    before = _inputs(data)
    out = {
        "same-path": detections,
        "hardlink": tmp_path / "report.json",
        "symlink": tmp_path / "report.json",
        "named-detections": tmp_path / "elsewhere" / "detections.jsonl",
    }[alias]
    if alias == "hardlink":
        os.link(data / "csv" / "a.csv", out)
    elif alias == "symlink":
        out.symlink_to(data / "videos" / "a.MP4")

    # --only selects b, so a is outside the scored set but still protected.
    proc = _flight_score(out, data, "--only", "b")

    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "overwrite an input" in proc.stderr
    assert _inputs(data) == before
    assert not (tmp_path / "elsewhere").exists()


def test_exits_nonzero_when_no_clip_matches(tmp_path):
    data = tmp_path / "data"
    _save_clip(data, "labelled")
    _save_clip(data, "unlabelled", labelled=False)

    for only, message in (("nothing", "no clip"), ("unlabelled", "no Meschke labels")):
        out = tmp_path / f"{only}.json"
        proc = _flight_score(out, data, "--only", only)

        assert proc.returncode == 2, proc.stdout + proc.stderr
        assert message in proc.stderr
        assert not out.exists()


def test_skips_a_clip_without_labels_and_scores_the_rest(tmp_path):
    data = tmp_path / "data"
    _save_clip(data, "labelled")
    _save_clip(data, "unlabelled", labelled=False)
    out = tmp_path / "report.json"

    proc = _flight_score(out, data)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "skip  unlabelled" in proc.stderr
    assert set(json.loads(out.read_text())["clips"]) == {"labelled"}


def test_refuses_detections_recorded_on_another_clock(tmp_path):
    data = tmp_path / "data"
    _save_clip(data, "late", clock_offset=0.5)
    out = tmp_path / "report.json"

    proc = _flight_score(out, data)

    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "clock" in proc.stderr
    assert not out.exists()


def test_controls_show_each_seeded_fault_in_its_own_column(tmp_path):
    data = tmp_path / "data"
    _save_clip(data, "cascade")
    out = tmp_path / "report.json"

    proc = _flight_score(out, data, "--controls")

    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(out.read_text())
    controls = report["clips"]["cascade"]["controls"]
    # 24 catches, so every tenth is three of them.
    deleted, doubled, shifted = (
        controls[k] for k in ("delete_10pct", "duplicate_10pct", "shift_2s"))
    assert (deleted["catches"], deleted["matched"], deleted["missed"]) == (21, 21, 3)
    assert (deleted["duplicates"], deleted["unmatched"]) == (0, 0)
    assert (doubled["catches"], doubled["matched"], doubled["duplicates"]) == (27, 24, 3)
    assert (doubled["unmatched"], doubled["missed"]) == (0, 0)
    # Two seconds is a third of a beat away from the next landing in the
    # same hand. The last catches move past the end of the labels.
    assert shifted["matched"] == 0 and shifted["missed"] == 24
    assert shifted["unmatched"] + shifted["ignored"] == 24 and shifted["unmatched"] >= 18
    assert report["totals"]["controls"]["shift_2s"]["matched"] == 0
    displacement = controls["shift_2s"]["displacement"]
    assert displacement["baseline_matched"] == 24
    assert (displacement["same_reference"], displacement["different_reference"],
            displacement["lost"], displacement["newly_matched"]) == (0, 0, 24, 0)
    assert report["totals"]["controls"]["shift_2s"]["displacement"] == {
        "baseline_matched": 24, "same_reference": 0, "different_reference": 0,
        "lost": 24, "newly_matched": 0,
    }
    assert "identity: baseline_matched=24 same_reference=0 different_reference=0 lost=24" in proc.stdout


def test_shift_control_reports_periodic_identity_reassignment_with_equal_counts():
    reference = FlightReference(
        flights=[Flight(
            ball=i % 2, launch_t=t - 1, apex_t=t - 0.5, apex_x=0.5, apex_y=0.2,
            landing_t=t, landing_x=0.5, hand_y=0.7, whole=True, caught=True,
        ) for i, t in enumerate((2.0, 4.0, 6.0, 8.0))],
        pattern_height=0.5, pattern_width=0.4, sweep=[], trusted=True, span=(0.0, 9.0),
    )
    catches = [CatchEvent(t=t, x=0.5, arc_id=999) for t in (2.0, 4.0, 6.0)]
    shifted = [c.model_copy(update={"t": c.t + 2.0}) for c in catches]
    score_script = runpy.run_path(str(_SCRIPT))

    before = score_script["score_catches_with_reference_indices"](reference, catches)
    after = score_script["score_catches_with_reference_indices"](reference, shifted)
    displacement = score_script["_shift_displacement"](
        reference, catches, shifted, before[0], before[1], after[0], after[1],
    )

    assert displacement["baseline_matched"] == 3
    assert (displacement["same_reference"], displacement["different_reference"],
            displacement["lost"], displacement["newly_matched"]) == (0, 3, 0, 0)
    assert [p["original_reference_index"] for p in displacement["pairs"]] == [0, 1, 2]
    assert [p["shifted_reference_index"] for p in displacement["pairs"]] == [1, 2, 3]
    assert [p["shifted_reference_landing_t"] for p in displacement["pairs"]] == [4, 6, 8]
    assert displacement["pairs"][0]["original_t"] == 2
    assert displacement["pairs"][0]["shifted_t"] == 4
    assert displacement["assignment_basis"].startswith("selected one-to-one")


def test_shift_displacement_keeps_unmatched_and_ignored_identity_unknown():
    reference = FlightReference(
        flights=[Flight(
            ball=0, launch_t=1.0, apex_t=1.5, apex_x=0.5, apex_y=0.2,
            landing_t=2.0, landing_x=0.5, hand_y=0.7, whole=True, caught=True,
        )],
        pattern_height=0.5, pattern_width=0.4, sweep=[], trusted=True, span=(0.0, 3.0),
    )
    catches = [
        CatchEvent(t=0.0, x=0.5, arc_id=0),
        CatchEvent(t=3.5, x=0.5, arc_id=1),
        CatchEvent(t=2.0, x=0.5, arc_id=2),
    ]
    shifted = [c.model_copy(update={"t": c.t + 2.0}) for c in catches]
    score_script = runpy.run_path(str(_SCRIPT))

    before = score_script["score_catches_with_reference_indices"](reference, catches)
    after = score_script["score_catches_with_reference_indices"](reference, shifted)
    displacement = score_script["_shift_displacement"](
        reference, catches, shifted, before[0], before[1], after[0], after[1],
    )

    assert displacement["newly_matched"] == displacement["lost"] == 1
    assert displacement["pairs"][0]["outcome"] == "newly_matched"
    assert displacement["pairs"][0]["original_reference_index"] is None
    assert displacement["pairs"][0]["shifted_reference_index"] == 0
    assert displacement["pairs"][1]["baseline_verdict"] == "ignored"
    assert displacement["pairs"][1]["shifted_verdict"] == "ignored"
    assert displacement["pairs"][1]["original_reference_index"] is None
    assert displacement["pairs"][1]["shifted_reference_index"] is None
    assert displacement["pairs"][2]["outcome"] == "lost"
    assert displacement["pairs"][2]["original_reference_index"] == 0
    assert displacement["pairs"][2]["shifted_reference_index"] is None
