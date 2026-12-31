import itertools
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


def test_reviewed_span_includes_empty_tails_without_inventing_unreviewed_negatives():
    labels = [[detection(2, .3)]]
    tracks = [TrackPoint(i, i, detection(i, .3)) for i in range(5)]
    historical = score_track_identity(tracks, labels, width=100, height=100)
    reviewed = score_track_identity(tracks, labels, width=100, height=100,
                                    reviewed_frame_span=(0, 5))
    bounded = score_track_identity(tracks, labels, width=100, height=100,
                                   reviewed_frame_span=(1, 4))
    assert historical['predictions'] == 1 and historical['idf1'] == 1
    assert reviewed['predictions'] == 5 and reviewed['unmatched_predictions'] == 4
    assert reviewed['idf1'] == pytest.approx(1 / 3)
    assert bounded['predictions'] == 3
    assert bounded['output_tracks'] == 3
    assert historical['matched_targets'] == reviewed['matched_targets'] == 1


def test_reviewed_all_idle_span_counts_predictions_and_empty_control():
    tracks = [TrackPoint(0, 0, detection(0, .3))]
    historical = score_track_identity(tracks, [[]], width=100, height=100)
    reviewed = score_track_identity(tracks, [[]], width=100, height=100,
                                    reviewed_frame_span=(0, 3))
    empty = score_track_identity([], [[]], width=100, height=100,
                                 reviewed_frame_span=(0, 3))
    assert historical['predictions'] == 0 and historical['idf1'] is None
    assert reviewed['predictions'] == reviewed['unmatched_predictions'] == 1
    assert reviewed['idf1'] == 0 and reviewed['coverage'] is None
    assert empty['predictions'] == 0 and empty['idf1'] is None


@pytest.mark.parametrize('span', [(0, 0), (-1, 2), (3, 2), (0., 2), (False, 2),
                                  (0,), [0, 2]])
def test_refuses_ambiguous_reviewed_spans(span):
    with pytest.raises(ValueError, match='reviewed_frame_span'):
        score_track_identity([], [], width=100, height=100, reviewed_frame_span=span)


def test_refuses_labels_outside_declared_reviewed_span():
    with pytest.raises(ValueError, match='label outside'):
        score_track_identity([], [[detection(2, .3)]], width=100, height=100,
                             reviewed_frame_span=(0, 2))


def test_benchmark_script_retains_explicit_empty_csv_frames_and_rejects_ambiguous_rows(tmp_path):
    root = Path(__file__).resolve().parents[1]
    saved, csv_dir, videos = (tmp_path / name for name in ('saved', 'csv', 'videos'))
    csv_dir.mkdir()
    videos.mkdir()
    cases = {
        'idle': ['0,0'] * 5,
        'empty': ['0,0'] * 5,
        'tails': ['0,0', '0,0', '30,30', '0,0', '0,0'],
        'blank': ['0,0', '', '30,30', '0,0', '0,0'],
        'shortrow': ['0,0', '0', '30,30', '0,0', '0,0'],
        'longrow': ['0,0', '0,0,30,30', '30,30', '0,0', '0,0'],
        'mismatch': ['0,0'] * 8,
        'trim': ['0,0'] * 6,
        'nan': ['0,0', 'nan,30', '30,30', '0,0', '0,0'],
        'partialblank': ['0,0', ',30', '30,30', '0,0', '0,0'],
    }
    for clip, rows in cases.items():
        directory = saved / clip
        directory.mkdir(parents=True)
        (directory / 'detections.jsonl').write_text(''.join(
            detection(i, .3).model_dump_json() + '\n' for i in range(5) if clip != 'empty'))
        (csv_dir / f'{clip}.csv').write_text('x,y\n' + '\n'.join(rows) + '\n')
        # Original pixels agree with exhaustive labels: only tails frame 2
        # contains a visible disk. Idle and empty controls are truly black.
        import cv2
        import numpy as np

        writer = cv2.VideoWriter(str(videos / f'{clip}.MP4'),
                                 cv2.VideoWriter_fourcc(*'mp4v'), 30, (100, 100))
        assert writer.isOpened()
        for i in range(5):
            pixels = np.zeros((100, 100, 3), dtype=np.uint8)
            if clip == 'tails' and i == 2:
                cv2.circle(pixels, (30, 30), 5, (255, 255, 255), -1)
            writer.write(pixels)
        writer.release()
    out = tmp_path / 'report.json'
    proc = subprocess.run([
        sys.executable, str(root / 'scripts/track_identity_score.py'), str(out),
        '--root', str(saved), '--csv-dir', str(csv_dir), '--video-dir', str(videos),
        '--exhaustive-labels',
    ], capture_output=True, text=True, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out.read_text())
    assert set(report['rejected']) == {'blank', 'shortrow', 'longrow', 'mismatch',
                                      'nan', 'partialblank'}
    for method in ('motion', 'nearest'):
        idle = report['clips']['idle']['arms'][method]
        tails = report['clips']['tails']['arms'][method]
        assert idle['predictions'] == idle['unmatched_predictions'] == 5
        assert idle['idf1'] == 0 and idle['coverage'] is None
        assert tails['predictions'] == 5 and tails['unmatched_predictions'] == 4
        assert tails['idf1'] == pytest.approx(1 / 3)
        assert tails['prediction_frame_span'] == [0, 5]
        assert tails['prediction_frame_span_basis'] == 'exhaustive_review'
        empty = report['clips']['empty']['arms'][method]
        assert empty['predictions'] == 0 and empty['idf1'] is None
        trimmed = report['clips']['trim']
        assert (trimmed['csv_frames'], trimmed['video_frames']) == (6, 5)
        assert trimmed['arms'][method]['prediction_frame_span'] == [0, 5]
    historical_out = tmp_path / 'historical.json'
    historical_proc = subprocess.run([
        sys.executable, str(root / 'scripts/track_identity_score.py'), str(historical_out),
        '--root', str(saved), '--csv-dir', str(csv_dir), '--video-dir', str(videos),
    ], capture_output=True, text=True, cwd=tmp_path)
    assert historical_proc.returncode == 0, historical_proc.stderr
    historical = json.loads(historical_out.read_text())
    assert historical['meta']['exhaustive_labels_attested'] is False
    assert historical['rejected'] == report['rejected']
    assert historical['clips']['tails']['arms']['motion']['idf1'] == 1
    assert historical['clips']['idle']['arms']['motion']['predictions'] == 0


@pytest.mark.parametrize("reverse_labels", [False, True])
@pytest.mark.parametrize("reverse_predictions", [False, True])
def test_tied_crossing_preserves_real_endpoint_swaps(reverse_labels, reverse_predictions):
    labels = [[detection(0, .2), detection(1, .5), detection(2, .8)],
              [detection(0, .8), detection(1, .5), detection(2, .2)]]
    tracks = [TrackPoint(ball * 3 + i, 1 - ball if i == 2 else ball, d)
              for ball, trajectory in enumerate(labels) for i, d in enumerate(trajectory)]
    result = score_track_identity(tracks[::-1] if reverse_predictions else tracks,
                                  labels[::-1] if reverse_labels else labels,
                                  width=100, height=100, tolerance_px=1)
    assert result["coverage"] == 1
    assert result["identity_resolved_matches"] == 4
    assert result["identity_ambiguous_matches"] == 2
    assert result["ambiguous_frames"] == [{"frame_idx": 1, "ambiguous_matches": 2}]
    assert result["gt_id_changes"] == result["track_ball_switches"] == 2
    assert result["gt_id_comparisons"] == result["track_ball_comparisons"] == 2
    assert result["matched_segments"] == 4
    assert result["idf1"] is None
    assert result["id_true_positive"] is None
    assert result["id_true_positive_bounds"] == [2, 4]
    assert result["idf1_bounds"] == pytest.approx([1 / 3, 2 / 3])
    assert result["visible_targets"] == result["predictions"] == 6


def test_partial_miss_ambiguity_keeps_false_positive_and_target_denominators():
    labels = [[detection(0, .4)], [detection(0, .6)]]
    tracks = [TrackPoint(0, 0, detection(0, .5)), TrackPoint(1, 1, detection(0, .9))]
    for ordered_labels in (labels, labels[::-1]):
        for ordered_tracks in (tracks, tracks[::-1]):
            result = score_track_identity(ordered_tracks, ordered_labels,
                                          width=10, height=10, tolerance_px=1)
            assert result["matched_targets"] == result["identity_ambiguous_matches"] == 1
            assert result["identity_resolved_matches"] == 0
            assert result["coverage"] == .5
            assert result["unmatched_predictions"] == 1
            assert result["visible_targets"] == result["predictions"] == 2
            assert result["id_true_positive_bounds"] == [0, 1]
            assert result["idf1_bounds"] == [0, .5]
            assert result["idf1"] is None
            assert result["gt_id_comparisons"] == result["track_ball_comparisons"] == 0


def test_forced_third_ball_still_contributes_identity_during_tie():
    labels = [[detection(0, .2)], [detection(0, .2)], [detection(0, .8)]]
    tracks = [TrackPoint(i, i, trajectory[0]) for i, trajectory in enumerate(labels)]
    result = score_track_identity(tracks, labels, width=100, height=100, tolerance_px=1)
    assert result["matched_targets"] == 3
    assert result["identity_ambiguous_matches"] == 2
    assert result["identity_resolved_matches"] == 1
    assert result["matched_segments"] == 1
    assert result["id_true_positive_bounds"] == [1, 3]
    assert result["idf1_bounds"] == pytest.approx([1 / 3, 1])
    assert result["visible_targets"] == result["predictions"] == 3


@pytest.mark.parametrize(("predictions", "targets", "expected_count", "expected_forced"), [
    # Distinct centers with an exact geometric tie; no coincident-point shortcut.
    ([(4, 5), (6, 5)], [(5, 4), (5, 6)], 2, set()),
    # A gated partial match can be ambiguous about which target was missed.
    ([(5, 5)], [(4, 5), (6, 5)], 1, set()),
    # Cardinality must win over the cheaper one-edge assignment.
    ([(0, 0), (2, 0)], [(1, 0), (-2, 0)], 2, {(0, 1), (1, 0)}),
])
def test_identity_matches_spatial_ties_and_cardinality(
        predictions, targets, expected_count, expected_forced):
    from juggletrack.eval.track_identity import _identity_matches

    for rows in itertools.permutations(range(len(predictions))):
        for cols in itertools.permutations(range(len(targets))):
            count, forced = _identity_matches([predictions[i] for i in rows],
                                              [targets[i] for i in cols], 2)
            assert count == expected_count
            assert {(rows[i], cols[j]) for i, j in forced} == expected_forced


@pytest.mark.parametrize(("predictions", "targets", "expected_forced"), [
    ([(-1e-14, 0), (1.99999999999999, 0)],
     [(5.00000000000001, 0), (3.99999999999999, 0)], {(0, 0), (1, 1)}),
    ([(1.00000000000001, 0), (1, 0), (.99999999999999, 0)],
     [(3.99999999999999, 0), (4.00000000000001, 0), (1.99999999999999, 0)],
     {(0, 0), (1, 2), (2, 1)}),
])
def test_identity_matches_preserve_exact_near_ulp_optimum_under_permutation(
        predictions, targets, expected_forced):
    from juggletrack.eval.track_identity import _identity_matches

    # These strict optima were independently enumerated using exact rational sums
    # of the computed float distances. Floating assignment loses their cost gap.
    for rows in itertools.permutations(range(len(predictions))):
        for cols in itertools.permutations(range(len(targets))):
            count, forced = _identity_matches([predictions[i] for i in rows],
                                              [targets[i] for i in cols], 10)
            assert count == len(predictions)
            assert {(rows[i], cols[j]) for i, j in forced} == expected_forced


def test_three_point_turn_requires_an_explicit_gap():
    points = [detection(i, .4, y=.3 + (i / 30 - .35) ** 2) for i in (0, 3, 6, 15)]

    def ids(**opts):
        return [p.track_id for p in associate_detections(
            points, max_gap_s=.4, max_distance=.08, **opts,
        )]

    assert ids() == ids(turn_gap_s=.35) == [0, 0, 0, 1]
    assert ids(turn_gap_s=.18) == [0, 0, 0, 0]
    for gap in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="turn_gap_s"):
            ids(turn_gap_s=gap)
