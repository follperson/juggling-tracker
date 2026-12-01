import json
import subprocess
import sys
from pathlib import Path

import pytest

from juggletrack.eval.track_identity import score_track_identity
from juggletrack.tracking.offline import TrackPoint, associate_detections
from juggletrack.types import Detection


def detection(i, x, y=.3, t=None):
    return Detection(frame_idx=i, t=i / 30 if t is None else t, x=x, y=y)


def crossing():
    return [[detection(i, .2 + .03 * i, .2 + .4 * (i / 30 - .3)**2) for i in range(21)],
            [detection(i, .81 - .03 * i, .21 + .4 * (i / 30 - .3)**2) for i in range(21)]]


def score(labels, detections, method):
    return score_track_identity(associate_detections(detections, method=method), labels,
                                width=1000, height=1000, tolerance_px=1)


def test_crossing_improves_identity_without_hiding_coverage_or_segments():
    labels = crossing()
    detections = [d for track in labels for d in track]
    baseline, motion = (score(labels, detections, method) for method in ("nearest", "motion"))
    assert baseline["track_ball_switches"] == 2
    assert motion["track_ball_switches"] == motion["gt_id_changes"] == 0
    assert baseline["coverage"] == motion["coverage"] == 1
    assert motion["matched_segments"] == 2
    assert baseline["matched_segments"] > motion["matched_segments"]
    assert motion["idf1"] == 1 > baseline["idf1"]


def test_short_occlusion_preserves_identity_with_explicit_unmatched_coverage():
    labels = crossing()
    detections = [d for ball, track in enumerate(labels) for d in track
                  if not (ball == 0 and 8 <= d.frame_idx <= 10)]
    result = score(labels, detections, "motion")
    assert result["matched_targets"] == 39
    assert result["visible_targets"] == 42
    assert result["gt_id_changes"] == 0
    assert result["matched_segments"] == 3  # Occluded interval is exposed, not fabricated.
    assert result["output_tracks"] == 2


def test_long_gap_retires_id_in_both_arms():
    points = [detection(0, .3), detection(1, .3), detection(20, .3)]
    for method in ("nearest", "motion"):
        tracks = associate_detections(points, method=method)
        assert [p.track_id for p in tracks] == [0, 0, 1]
        result = score_track_identity(tracks, [points], width=100, height=100)
        assert result["gt_id_changes"] == 0
        assert result["reacquisitions_after_dead_gap"] == 1
        assert result["matched_segments"] == 2


def test_noisy_stationary_control_and_irregular_source_clock():
    points = [detection(i, .4 + .002 * (i % 2), t=i * .04 + .003 * (i % 3))
              for i in range(20)]
    for method in ("nearest", "motion"):
        tracks = associate_detections(points, method=method)
        assert {p.track_id for p in tracks} == {0}
        assert [p.detection for p in tracks] == points


def test_frame_assignment_is_one_to_one_and_input_order_is_preserved():
    points = [detection(0, .3), detection(0, .31), detection(1, .305)]
    tracks = associate_detections(points)
    assert len(tracks) == len(points)
    assert tracks[0].track_id != tracks[1].track_id
    assert [p.detection_index for p in tracks] == [0, 1, 2]
    assert associate_detections([]) == []


@pytest.mark.parametrize("points", [
    [detection(0, .3, t=1), detection(1, .3, t=.5)],
    [detection(0, .3, t=0), detection(0, .4, t=.1)],
    [detection(-1, .3)], [detection(0, float("nan"))],
])
def test_refuses_invalid_detections(points):
    with pytest.raises(ValueError):
        associate_detections(points)


def test_export_script_repeats_and_protects_existing_files(tmp_path):
    root = Path(__file__).resolve().parents[1]
    points = crossing()[0]
    source = tmp_path / "detections.jsonl"
    source.write_text("".join(d.model_dump_json() + "\n" for d in points))
    before = source.read_bytes()
    outputs = [tmp_path / "a.json", tmp_path / "b.json"]
    for out in outputs:
        proc = subprocess.run([sys.executable, str(root / "scripts/export_tracks.py"),
                               str(source), str(out)], capture_output=True, text=True, cwd=tmp_path)
        assert proc.returncode == 0, proc.stderr
    assert outputs[0].read_bytes() == outputs[1].read_bytes()
    result = json.loads(outputs[0].read_text())
    assert result["meta"]["no_interpolation"] is True
    assert len(result["points"]) == len(points)
    assert {p["track_id"] for p in result["points"]} == {0}
    proc = subprocess.run([sys.executable, str(root / "scripts/export_tracks.py"),
                           str(source), str(source)], capture_output=True, text=True)
    assert proc.returncode == 2 and source.read_bytes() == before


def test_installed_tracks_command_exports_and_refuses_negative_source_clock(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "detections.jsonl"
    output = tmp_path / "tracks.json"
    source.write_text(detection(0, .3).model_dump_json() + "\n")
    proc = subprocess.run(["uv", "run", "juggletrack", "tracks", str(source),
                          "--out", str(output)], capture_output=True, text=True, cwd=root)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(output.read_text())
    assert result["schema_version"] == 1
    assert len(result["points"]) == 1
    assert len(result["meta"]["detections_sha256"]) == 64
    assert len(result["meta"]["implementation_sha256"]) == 64

    proc = subprocess.run(["uv", "run", "juggletrack", "tracks", str(source),
                           "--out", str(output)], capture_output=True, text=True, cwd=root)
    assert proc.returncode != 0
    assert output.exists()

    source.write_text(detection(0, .3, t=-.01).model_dump_json() + "\n")
    rejected = tmp_path / "rejected.json"
    proc = subprocess.run(["uv", "run", "juggletrack", "tracks", str(source),
                           "--out", str(rejected)], capture_output=True, text=True, cwd=root)
    assert proc.returncode != 0
    assert "nonnegative" in proc.stderr
    assert not rejected.exists()


def test_scorer_controls_expose_swaps_and_fragmentation_at_identical_coverage():
    labels = crossing()
    perfect = [TrackPoint(ball * 21 + i, ball, d)
               for ball, track in enumerate(labels) for i, d in enumerate(track)]
    swapped = [TrackPoint(p.detection_index, 1 - p.track_id if p.detection.frame_idx > 10
                          else p.track_id, p.detection) for p in perfect]
    fragmented = [TrackPoint(p.detection_index, p.detection_index, p.detection) for p in perfect]
    scores = [score_track_identity(ps, labels, width=1000, height=1000, tolerance_px=1)
              for ps in (perfect, swapped, fragmented)]
    good, swap, fragments = scores
    assert [s["coverage"] for s in scores] == [1, 1, 1]
    assert good["idf1"] == 1 and good["gt_id_changes"] == 0
    assert swap["track_ball_switches"] == swap["gt_id_changes"] == 2
    assert fragments["track_ball_switches"] == 0
    assert fragments["gt_id_changes"] == 40 and fragments["matched_segments"] == 42
    assert fragments["idf1"] < swap["idf1"] < good["idf1"]


def test_scorer_refuses_a_predicted_id_used_twice_in_one_frame():
    tracks = [TrackPoint(0, 0, detection(0, .3)), TrackPoint(1, 0, detection(0, .4))]
    with pytest.raises(ValueError, match="two observations"):
        score_track_identity(tracks, [[detection(0, .3)]], width=100, height=100)


def test_benchmark_script_compares_aligned_recording_and_records_rejections(tmp_path):
    from tests.helpers import write_test_video

    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "inputs"
    saved, csv, videos = (source / name for name in ("outputs", "csv", "videos"))
    for directory in (saved / "crossing", csv, videos):
        directory.mkdir(parents=True)
    labels = crossing()
    dets = [d for track in labels for d in track]
    (saved / "crossing/detections.jsonl").write_text(
        "".join(d.model_dump_json() + "\n" for d in dets))
    # Write the same whole-pixel centers to both sources so the independent
    # CSV reader sees exactly the generated detection positions.
    rows = [",".join(f"{round(track[i].x * 1000)},{round(track[i].y * 1000)}"
                     for track in labels) for i in range(21)]
    (csv / "crossing.csv").write_text("x,y,x,y\n" + "\n".join(rows) + "\n")
    write_test_video(videos / "crossing.MP4", n_frames=21, fps=30, size=(1000, 1000))
    out = tmp_path / "report.json"
    proc = subprocess.run([
        sys.executable, str(root / "scripts/track_identity_score.py"), str(out),
        "--root", str(saved), "--csv-dir", str(csv), "--video-dir", str(videos),
    ], capture_output=True, text=True, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    arms = json.loads(out.read_text())["clips"]["crossing"]["arms"]
    assert arms["motion"]["coverage"] == arms["nearest"]["coverage"] == 1
    assert arms["motion"]["gt_id_changes"] == 0 < arms["nearest"]["gt_id_changes"]
    assert arms["motion"]["idf1"] > arms["nearest"]["idf1"]
