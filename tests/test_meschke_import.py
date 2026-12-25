import json
from pathlib import Path

import pytest

from juggletrack.data.meschke_import import (
    CITATION,
    DEFAULT_BOX,
    export_meschke_source,
    load_meschke_trajectories,
    oracle_events,
)
from juggletrack.sim import CascadeParams
from tests.helpers import write_test_video


def _write_csv(path: Path, rows: list[tuple[int, ...]], header: str = "0,1,2,3") -> None:
    """Synthesize a Meschke-style CSV: junk/inconsistent header line (skipped
    unconditionally) + integer-pixel interleaved x,y columns per ball.
    """
    lines = [header] + [",".join(str(v) for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n")


def test_load_meschke_trajectories_normalizes_and_skips_sentinels(tmp_path):
    csv_path = tmp_path / "sample.csv"
    rows = []
    for i in range(20):
        b1 = (0, 0) if i == 5 else (100 + i, 200 + i)  # (0,0) sentinel at frame 5
        b2 = (-1, -1) if i == 10 else (300 + i, 50 + i)  # negative sentinel at frame 10
        rows.append((*b1, *b2))
    _write_csv(csv_path, rows)

    trajectories = load_meschke_trajectories(csv_path, fps=30.0, width=200, height=400)

    assert len(trajectories) == 2
    ball1, ball2 = trajectories
    assert len(ball1) == 19  # 20 frames minus the one sentinel
    assert len(ball2) == 19
    assert all(d.frame_idx != 5 for d in ball1)
    assert all(d.frame_idx != 10 for d in ball2)

    d0 = ball1[0]
    assert d0.frame_idx == 0
    assert d0.t == pytest.approx(0.0)
    assert d0.x == pytest.approx(100 / 200)
    assert d0.y == pytest.approx(200 / 400)
    assert d0.w == 0.0 and d0.h == 0.0
    assert d0.confidence == 1.0

    # frame_idx tracks the CSV row position, not the post-filter list index
    d_after_gap = next(d for d in ball1 if d.frame_idx == 6)
    assert d_after_gap.x == pytest.approx(106 / 200)

    d_ball2 = next(d for d in ball2 if d.frame_idx == 3)
    assert d_ball2.t == pytest.approx(3 / 30.0)
    assert d_ball2.x == pytest.approx(303 / 200)
    assert d_ball2.y == pytest.approx(53 / 400)


def test_export_meschke_source_writes_canonical_coco(tmp_path):
    csv_path = tmp_path / "sample.csv"
    n_frames = 20
    rows = [(100 + i, 200 + i, 300 + i, 50 + i) for i in range(n_frames)]
    _write_csv(csv_path, rows)
    video_path = tmp_path / "v.mp4"
    write_test_video(video_path, n_frames=n_frames, fps=30.0, size=(200, 400))

    out = tmp_path / "out"
    stats = export_meschke_source(
        csv_path, video_path, out, frame_stride=5, max_frames=10, box=0.1, seed=0
    )

    assert stats["fps"] == pytest.approx(30.0)
    assert stats["width"] == 200
    assert stats["height"] == 400
    assert stats["box_px"] == pytest.approx(0.1 * 200)
    # stride=5 over 20 frames -> candidates [0, 5, 10, 15]; all under max_frames=10
    assert stats["n_images"] == 4
    assert stats["n_boxes"] == 4 * 2  # 2 balls visible every chosen frame

    coco = json.loads((out / "annotations.json").read_text())
    assert coco["categories"] == [{"id": 1, "name": "ball"}]
    assert [im["id"] for im in coco["images"]] == list(range(1, len(coco["images"]) + 1))
    assert [a["id"] for a in coco["annotations"]] == list(range(1, len(coco["annotations"]) + 1))
    for im in coco["images"]:
        assert (out / "images" / im["file_name"]).exists()
        assert im["width"] == 200 and im["height"] == 400
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        assert w == pytest.approx(20.0) and h == pytest.approx(20.0)  # box=0.1 * width=200
        assert -1e-6 <= x <= 200 - w + 1e-6
        assert -1e-6 <= y <= 400 - h + 1e-6
        assert ann["area"] == pytest.approx(w * h)
        assert ann["category_id"] == 1 and ann["iscrowd"] == 0

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["citation"] == CITATION
    assert "training_source" not in manifest  # the audit read repaired labels, not these


def test_export_meschke_source_respects_stride_max_frames_and_is_deterministic(tmp_path):
    csv_path = tmp_path / "sample.csv"
    n_frames = 60
    rows = [(100 + i, 200 + i, 300 + i, 50 + i) for i in range(n_frames)]
    _write_csv(csv_path, rows)
    video_path = tmp_path / "v.mp4"
    write_test_video(video_path, n_frames=n_frames, fps=30.0, size=(200, 400))

    # stride=2 over 60 frames -> 30 candidates, capped down to max_frames=5
    stats_a1 = export_meschke_source(
        csv_path, video_path, tmp_path / "a1", frame_stride=2, max_frames=5, seed=7
    )
    export_meschke_source(
        csv_path, video_path, tmp_path / "a2", frame_stride=2, max_frames=5, seed=7
    )
    assert stats_a1["n_images"] == 5
    coco_a1 = json.loads((tmp_path / "a1" / "annotations.json").read_text())
    coco_a2 = json.loads((tmp_path / "a2" / "annotations.json").read_text())
    assert [im["file_name"] for im in coco_a1["images"]] == [
        im["file_name"] for im in coco_a2["images"]
    ]

    export_meschke_source(
        csv_path, video_path, tmp_path / "b", frame_stride=2, max_frames=5, seed=99
    )
    coco_b = json.loads((tmp_path / "b" / "annotations.json").read_text())
    assert [im["file_name"] for im in coco_a1["images"]] != [
        im["file_name"] for im in coco_b["images"]
    ]


def test_export_meschke_source_default_box_is_module_constant(tmp_path):
    csv_path = tmp_path / "sample.csv"
    n_frames = 10
    rows = [(100 + i, 200 + i, 300 + i, 50 + i) for i in range(n_frames)]
    _write_csv(csv_path, rows)
    video_path = tmp_path / "v.mp4"
    write_test_video(video_path, n_frames=n_frames, fps=30.0, size=(200, 400))

    stats = export_meschke_source(csv_path, video_path, tmp_path / "out", frame_stride=5, max_frames=10)
    assert stats["box_px"] == pytest.approx(DEFAULT_BOX * 200)


def test_export_meschke_source_tolerates_small_row_frame_mismatch(tmp_path):
    n_frames = 20
    # 2 extra CSV rows beyond the video's frame count: within the +/-2 tolerance
    rows = [(100 + i, 200 + i, 300 + i, 50 + i) for i in range(n_frames + 2)]
    csv_path = tmp_path / "sample.csv"
    _write_csv(csv_path, rows)
    video_path = tmp_path / "v.mp4"
    write_test_video(video_path, n_frames=n_frames, fps=30.0, size=(200, 400))

    stats = export_meschke_source(csv_path, video_path, tmp_path / "out", frame_stride=5, max_frames=10)
    assert stats["n_images"] == 4  # truncated to the video's 20 frames, same as the exact-match case


def test_export_meschke_source_raises_on_large_row_frame_mismatch(tmp_path):
    n_frames = 20
    # 5 extra CSV rows: outside the +/-2 tolerance
    rows = [(100 + i, 200 + i, 300 + i, 50 + i) for i in range(n_frames + 5)]
    csv_path = tmp_path / "sample.csv"
    _write_csv(csv_path, rows)
    video_path = tmp_path / "v.mp4"
    write_test_video(video_path, n_frames=n_frames, fps=30.0, size=(200, 400))

    with pytest.raises(ValueError, match="row count"):
        export_meschke_source(csv_path, video_path, tmp_path / "out", frame_stride=5, max_frames=10)


def _write_per_ball_cascade_csv(csv_path: Path, *, n_throws: int, fps: float, width: int, height: int) -> CascadeParams:
    """Synthesize a Meschke-style per-ball CSV directly from simulate_cascade's
    flight equations (module docstring: ``y(dt) = hand_y - v0*dt + g*dt^2/2``),
    with balls assigned round-robin to flights (ball i%n_balls owns flight i,
    the standard cascade assignment). Each ball's column only ever contains
    that ball's own points -- exactly how the real Meschke corpus is shaped,
    and why oracle_events (per-ball extraction) has no cross-ball interference
    to skip: there is none to skip, by construction.
    """
    p = CascadeParams()
    t_first = 0.5
    flights = []  # (ball, t0, x0, x1, dur)
    for i in range(n_throws):
        t0 = t_first + i * p.period_s
        hand = i % 2
        flights.append((i % p.n_balls, t0, p.hand_x(hand), p.hand_x(1 - hand), p.flight_s))

    t_max = flights[-1][1] + flights[-1][4] + 0.5
    n_frames = int(t_max * fps) + 1

    rows = []
    for f in range(n_frames):
        t = f / fps
        row = []
        for b in range(p.n_balls):
            hit = next(((t0, x0, x1, dur) for (ball, t0, x0, x1, dur) in flights
                       if ball == b and t0 <= t <= t0 + dur), None)
            if hit is None:
                row.extend([0, 0])  # sentinel: ball not visible (in-hand / not yet thrown)
            else:
                t0, x0, x1, dur = hit
                dt = t - t0
                y = p.hand_y - p.v0 * dt + 0.5 * p.g * dt * dt
                x = x0 + (x1 - x0) * dt / dur
                row.extend([round(x * width), round(y * height)])
        rows.append(row)

    _write_csv(csv_path, rows, header="skip,this,junk,header,line,here")
    return p


def test_oracle_events_recovers_catches_from_per_ball_trajectories(tmp_path):
    """oracle_events must recover every throw's catch exactly when each ball's
    trajectory is clean and self-contained -- the per-ball extraction (one
    extract_arcs call per column, no merged cloud) has no cross-ball linker
    ambiguity to introduce error.
    """
    csv_path = tmp_path / "synthetic_cascade.csv"
    n_throws = 12
    fps = 30.0
    width, height = 200, 400
    _write_per_ball_cascade_csv(csv_path, n_throws=n_throws, fps=fps, width=width, height=height)

    sr = oracle_events(csv_path, fps=fps, width=width, height=height)

    assert sum(r.catches for r in sr.runs) == n_throws
    assert sum(r.throws for r in sr.runs) == n_throws


def test_oracle_events_empty_csv_returns_empty_session(tmp_path):
    csv_path = tmp_path / "empty.csv"
    _write_csv(csv_path, [(0, 0, 0, 0) for _ in range(5)])

    sr = oracle_events(csv_path, fps=30.0, width=200, height=400)

    assert sr.runs == [] and sr.arcs == [] and sr.drops == []


def test_float_coordinate_rows_parse(tmp_path):
    """Float coordinate strings in CSV should parse and round to nearest int."""
    csv_path = tmp_path / "float_coords.csv"
    # Use _write_csv helper pattern but with float string values
    # to test the parser fix: float strings should round to nearest int
    header = "0,1,2,3"  # junk header (skipped)
    # rows have interleaved x,y pairs: (x1, y1, x2, y2, ...)
    # Write raw CSV text with float strings
    lines = [
        header,
        "200.8888888888889,101.2,300.5555555555556,50.4",
        "203.1111111111111,98.7,303.3333333333333,52.1",
    ]
    csv_path.write_text("\n".join(lines) + "\n")

    trajs = load_meschke_trajectories(csv_path, fps=30.0, width=480, height=848)

    assert len(trajs) == 2
    ball1, ball2 = trajs
    assert len(ball1) == 2
    assert len(ball2) == 2

    # Verify coordinates are rounded to nearest int
    # 200.8888... rounds to 201, 101.2 rounds to 101
    d0 = ball1[0]
    assert d0.frame_idx == 0
    assert d0.x == pytest.approx(201 / 480)
    assert d0.y == pytest.approx(101 / 848)

    # 203.1111... rounds to 203, 98.7 rounds to 99
    d1 = ball1[1]
    assert d1.frame_idx == 1
    assert d1.x == pytest.approx(203 / 480)
    assert d1.y == pytest.approx(99 / 848)

    # ball2: 300.5555... rounds to 301, 50.4 rounds to 50
    d2_0 = ball2[0]
    assert d2_0.x == pytest.approx(301 / 480)
    assert d2_0.y == pytest.approx(50 / 848)


@pytest.mark.parametrize("ident", [103, 109])
def test_export_records_verified_meschke_recording_identity(tmp_path, ident):
    csv_path = tmp_path / f"trick_6btransition_id_{ident}.csv"
    video_path = csv_path.with_suffix(".MP4")
    _write_csv(csv_path, [(20, 20)] * 4)
    write_test_video(video_path, n_frames=4, fps=30.0, size=(64, 48))
    out = tmp_path / "renamed-source"
    export_meschke_source(csv_path, video_path, out)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["recording_id"] == "meschke-trick_6btransition_id_103"
