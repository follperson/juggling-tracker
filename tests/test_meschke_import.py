import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from juggletrack.data.dataset import assemble_dataset
from juggletrack.data.meschke_import import (
    CITATION,
    export_meschke_source,
    load_meschke_trajectories,
    oracle_events,
)
from juggletrack.data.meschke_repair import MarkFit, frames_to_label, repaired_boxes
from juggletrack.sim import CascadeParams

N_FRAMES = 120
WIDTH, HEIGHT = 240, 320
DIAMETER = 14
EXPOSURE = 0.6  # share of a frame in which the drawn balls blur
REST = (1.5, -2.0)  # from the marks to the drawn balls, pixels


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


def _ball_centers(frame: float) -> np.ndarray:
    """Where the two drawn balls are, also between two frames."""
    phase = 2 * math.pi * frame / 40
    return np.array([
        (70 + 10 * math.sin(phase), 160 + 90 * math.cos(phase)),
        (170 + 10 * math.cos(phase), 160 - 90 * math.sin(phase)),
    ])


@pytest.fixture(scope="module")
def drawn_video(tmp_path_factory) -> Path:
    """Two bright discs with motion blur in front of a still, uneven background."""
    path = tmp_path_factory.mktemp("drawn") / "drawn.mp4"
    noise = np.random.default_rng(0).integers(20, 90, (HEIGHT // 20, WIDTH // 20, 3), np.uint8)
    background = cv2.resize(noise, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (WIDTH, HEIGHT))
    for i in range(N_FRAMES):
        moments = []
        for shift in np.linspace(-EXPOSURE / 2, EXPOSURE / 2, 7):
            picture = background.copy()
            for x, y in _ball_centers(i + shift):
                # OpenCV puts (0, 0) at the middle of the first pixel, labels put it at its corner.
                center = (round((x - 0.5) * 16), round((y - 0.5) * 16))
                cv2.circle(picture, center, DIAMETER * 8, (240, 240, 240), -1, cv2.LINE_AA, shift=4)
            moments.append(picture)
        writer.write(np.mean(moments, axis=0).astype(np.uint8))
    writer.release()
    return path


def _marks(*, lag: float = 0.0, rows: int = N_FRAMES) -> np.ndarray:
    """Marks that show the drawn balls `lag` frames late and `REST` beside them."""
    return np.array([_ball_centers(i - lag) - REST for i in range(rows)])


def _write_marks(path: Path, marks: np.ndarray) -> Path:
    _write_csv(path, np.rint(marks).astype(int).reshape(len(marks), -1).tolist())
    return path


def _exported_frames(out: Path) -> dict[int, list[list[float]]]:
    coco = json.loads((out / "annotations.json").read_text())
    return {
        int(im["file_name"][6:12]): [
            a["bbox"] for a in coco["annotations"] if a["image_id"] == im["id"]]
        for im in coco["images"]
    }


@pytest.mark.parametrize("lag", [-0.5, 0.0, 1.0])
def test_export_measures_the_marks_and_boxes_the_balls(tmp_path, drawn_video, lag):
    csv_path = _write_marks(tmp_path / "sample.csv", _marks(lag=lag))
    out = tmp_path / "out"

    export_meschke_source(csv_path, drawn_video, out, frame_stride=1)

    fit = json.loads((out / "manifest.json").read_text())["mark_fit"]
    assert fit["lag"] == pytest.approx(lag, abs=0.1)
    assert (fit["offset_x"], fit["offset_y"]) == pytest.approx(REST, abs=0.5)
    # Finding a bright ball by a small change of brightness adds a soft pixel on each side.
    assert fit["diameter"] == pytest.approx(DIAMETER, abs=3)

    frames = _exported_frames(out)
    assert len(frames) > 100
    for index, boxes in frames.items():
        centers = _ball_centers(index)
        blur = EXPOSURE * np.abs(_ball_centers(index + 0.5) - _ball_centers(index - 0.5))
        for box, center, half in zip(boxes, centers, (DIAMETER + blur) / 2, strict=True):
            near, far = np.array(box[:2]), np.array(box[:2]) + box[2:]
            assert (near <= center - half + 1).all() and (far >= center + half - 1).all()
            assert (np.array(box[2:]) <= 2 * half + 6).all()


def test_export_meschke_source_writes_canonical_coco(tmp_path, drawn_video):
    csv_path = _write_marks(tmp_path / "sample.csv", _marks())
    out = tmp_path / "out"
    stats = export_meschke_source(csv_path, drawn_video, out, frame_stride=20)

    assert stats["fps"] == pytest.approx(30.0)
    assert (stats["width"], stats["height"]) == (WIDTH, HEIGHT)
    # Frame 0 has no frame before it, so nothing says how fast its balls are.
    assert sorted(_exported_frames(out)) == [20, 40, 60, 80, 100]
    assert (stats["n_images"], stats["n_boxes"]) == (5, 10)

    coco = json.loads((out / "annotations.json").read_text())
    assert coco["categories"] == [{"id": 1, "name": "ball"}]
    assert [im["id"] for im in coco["images"]] == list(range(1, 6))
    assert [a["id"] for a in coco["annotations"]] == list(range(1, 11))
    for im in coco["images"]:
        assert cv2.imread(str(out / "images" / im["file_name"])).shape == (HEIGHT, WIDTH, 3)
        assert (im["width"], im["height"]) == (WIDTH, HEIGHT)
    for ann in coco["annotations"]:
        assert ann["area"] == pytest.approx(ann["bbox"][2] * ann["bbox"][3])
        assert ann["category_id"] == 1 and ann["iscrowd"] == 0

    assert json.loads((out / "manifest.json").read_text())["citation"] == CITATION


def test_export_meschke_source_respects_max_frames_and_is_deterministic(tmp_path, drawn_video):
    csv_path = _write_marks(tmp_path / "sample.csv", _marks())

    def frames(name: str, seed: int) -> list[int]:
        out = tmp_path / name
        export_meschke_source(
            csv_path, drawn_video, out, frame_stride=2, max_frames=5, seed=seed)
        return list(_exported_frames(out))

    first = frames("a1", seed=7)
    assert len(first) == 5 and all(i % 2 == 0 for i in first)
    assert frames("a2", seed=7) == first
    assert frames("b", seed=99) != first


def test_export_leaves_out_frames_with_an_unmarked_ball(tmp_path, drawn_video):
    marks = _marks()
    marks[50, 1] = 0
    marks[80, 0] = -1
    csv_path = _write_marks(tmp_path / "sample.csv", marks)

    export_meschke_source(
        csv_path, drawn_video, tmp_path / "out", frame_stride=1, max_frames=N_FRAMES)

    # The speed of a ball comes from the marks before and after, so those frames go too.
    missing = set(range(N_FRAMES)) - set(_exported_frames(tmp_path / "out"))
    assert missing == {0, 49, 50, 51, 79, 80, 81, N_FRAMES - 1}


def test_export_leaves_out_frames_with_two_marks_on_one_flying_ball(tmp_path, drawn_video):
    marks = _marks()
    marks[68:72, 1] = marks[68:72, 0]  # nothing marks the second ball here
    csv_path = _write_marks(tmp_path / "sample.csv", marks)

    export_meschke_source(
        csv_path, drawn_video, tmp_path / "out", frame_stride=1, max_frames=N_FRAMES)

    # Marks drift onto the wrong ball and back, so 12 frames on each side go too.
    missing = set(range(N_FRAMES)) - set(_exported_frames(tmp_path / "out"))
    assert missing == {0, *range(56, 84), N_FRAMES - 1}


def test_two_marks_on_the_last_of_three_balls_at_the_start_of_a_recording():
    height = np.arange(60) * 8.0
    marks = np.stack([np.stack([np.full(60, x), height], axis=1) for x in (50.0, 100.0, 150.0)], axis=1)
    marks[5:9, 2] = marks[5:9, 1]

    usable = np.flatnonzero(frames_to_label(marks, diameter=14.0))
    assert usable.tolist() == list(range(21, 59))


def test_balls_resting_together_do_not_make_a_frame_doubtful():
    flying = np.stack([np.full(40, 50.0), np.arange(40) * 8.0], axis=1)
    in_one_hand = np.tile([(150.0, 200.0), (152.0, 201.0)], (40, 1, 1))
    marks = np.concatenate([flying[:, None], in_one_hand], axis=1)

    assert frames_to_label(marks, diameter=14.0)[1:-1].all()
    assert not frames_to_label(in_one_hand, diameter=14.0).any()  # nobody juggles


def test_balls_in_one_hand_get_one_box():
    marks = np.tile([(50.0, 50.0), (53.0, 50.0), (80.0, 50.0)], (3, 1, 1))
    fit = MarkFit(
        balls=100, lag=0.0, offset_x=0.0, offset_y=0.0, diameter=18.0, growth=0.0, error=1.0)

    assert repaired_boxes(marks, fit, 1, width=200, height=100) == [
        (40.0, 40.0, 20.0, 20.0), (70.0, 40.0, 20.0, 20.0)]


def test_export_refuses_a_recording_known_to_show_unmarked_balls(tmp_path, drawn_video):
    csv_path = _write_marks(tmp_path / "ss645_id_092.csv", _marks())

    with pytest.raises(ValueError, match="balls that its marks leave out"):
        export_meschke_source(csv_path, drawn_video, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_export_refuses_marks_that_do_not_follow_the_balls(tmp_path, drawn_video):
    marks = _marks() + np.random.default_rng(0).uniform(-12, 12, (N_FRAMES, 2, 2))
    csv_path = _write_marks(tmp_path / "scattered.csv", marks)

    with pytest.raises(ValueError, match=r"scattered\.csv: .*pixels away from the balls"):
        export_meschke_source(csv_path, drawn_video, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_export_refuses_a_clip_with_too_few_balls_in_flight(tmp_path, drawn_video):
    marks = _marks()
    marks[25:] = 0
    csv_path = _write_marks(tmp_path / "sparse.csv", marks)

    with pytest.raises(ValueError, match=r"sparse\.csv: .*only \d+ balls could be measured"):
        export_meschke_source(csv_path, drawn_video, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("edge_x, kept", [
    (100.0, [(90.0, 40.0, 20.0, 20.0), (40.0, 40.0, 20.0, 20.0)]),
    (199.0, [(189.0, 40.0, 11.0, 20.0), (40.0, 40.0, 20.0, 20.0)]),  # 55% in sight: clipped
    (204.0, None),  # 30% in sight: neither in the picture nor out of it
    (209.0, [(40.0, 40.0, 20.0, 20.0)]),  # 5% in sight: out of the picture
])
def test_a_ball_at_the_picture_edge(edge_x, kept):
    marks = np.tile([(edge_x, 50.0), (50.0, 50.0)], (3, 1, 1))
    fit = MarkFit(
        balls=100, lag=0.0, offset_x=0.0, offset_y=0.0, diameter=18.0, growth=0.0, error=1.0)

    assert repaired_boxes(marks, fit, 1, width=200, height=100) == kept


def test_exported_source_counts_as_audited_in_a_training_list(tmp_path, drawn_video):
    csv_path = _write_marks(tmp_path / "sample.csv", _marks())
    out = tmp_path / "meschke-sample"
    export_meschke_source(csv_path, drawn_video, out)

    stats = assemble_dataset([out], tmp_path / "list")

    assert stats["n_train_boxes"] == 2 * stats["n_train_images"] > 0
    assert json.loads((tmp_path / "list" / "recordings.json").read_text()) == {
        "meschke-sample_": {"recording": "meschke-drawn", "source": "meschke"},
    }


def test_export_meschke_source_tolerates_small_row_frame_mismatch(tmp_path, drawn_video):
    # 2 extra CSV rows beyond the video's frame count: within the +/-2 tolerance
    csv_path = _write_marks(tmp_path / "sample.csv", _marks(rows=N_FRAMES + 2))

    stats = export_meschke_source(csv_path, drawn_video, tmp_path / "out", frame_stride=20)
    assert stats["n_images"] == 5  # the same frames as without the extra rows


def test_export_meschke_source_raises_on_large_row_frame_mismatch(tmp_path, drawn_video):
    # 5 extra CSV rows: outside the +/-2 tolerance
    csv_path = _write_marks(tmp_path / "sample.csv", _marks(rows=N_FRAMES + 5))

    with pytest.raises(ValueError, match="row count"):
        export_meschke_source(csv_path, drawn_video, tmp_path / "out")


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
def test_export_records_verified_meschke_recording_identity(tmp_path, drawn_video, ident):
    csv_path = _write_marks(tmp_path / f"trick_6btransition_id_{ident}.csv", _marks())
    video_path = shutil.copy(drawn_video, csv_path.with_suffix(".MP4"))
    out = tmp_path / "renamed-source"
    export_meschke_source(csv_path, video_path, out)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["recording_id"] == "meschke-trick_6btransition_id_103"
