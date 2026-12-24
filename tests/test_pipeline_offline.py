import json

import pytest

from juggletrack.analyze import analyze_detections
from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline.offline import (
    analyze_video,
    detect_video,
    load_detections_jsonl,
    run_offline,
    save_detections_jsonl,
)
from juggletrack.sim import simulate_cascade
from juggletrack.types import SessionResult
from juggletrack.video.reader import VideoReader
from tests.helpers import write_test_video


@pytest.fixture()
def sim():
    return simulate_cascade(n_throws=12, fps=30.0, noise=0.003, dropout=0.1, seed=1)


@pytest.fixture()
def video_path(tmp_path, sim):
    n_frames = max(d.frame_idx for d in sim.detections) + 1
    path = tmp_path / "cascade.mp4"
    write_test_video(path, n_frames=n_frames, fps=30.0)
    return path


def test_jsonl_roundtrip(tmp_path, sim):
    path = tmp_path / "dets.jsonl"
    save_detections_jsonl(sim.detections, path)
    assert load_detections_jsonl(path) == sim.detections


def test_detect_video_replays_fake_detections(video_path, sim):
    with VideoReader(video_path) as reader:
        dets = detect_video(reader, FakeDetector(sim.detections))
    assert dets == sorted(sim.detections, key=lambda d: (d.frame_idx,))


def test_detect_video_stride_skips_frames(video_path, sim):
    with VideoReader(video_path) as reader:
        dets = detect_video(reader, FakeDetector(sim.detections), stride=2)
    assert dets and all(d.frame_idx % 2 == 0 for d in dets)


class BatchedFake(FakeDetector):
    batch_size = 16

    def __init__(self, detections):
        super().__init__(detections)
        self.batches = []

    def detect_batch(self, frames):
        self.batches.append([idx for idx, _, _ in frames])
        return [d for idx, t, image in frames for d in self.detect(image, idx, t)]


@pytest.mark.parametrize("stride", [1, 3])
def test_detect_video_batches_every_sampled_frame_in_order(video_path, sim, stride):
    detector = BatchedFake(sim.detections)
    with VideoReader(video_path) as reader:
        one_by_one = detect_video(reader, FakeDetector(sim.detections), stride=stride)
        assert detect_video(reader, detector, stride=stride) == one_by_one
        sampled = list(range(0, reader.info.frame_count, stride))
    assert detector.batches == [sampled[i:i + 16] for i in range(0, len(sampled), 16)]
    assert len(detector.batches[-1]) < 16


@pytest.mark.parametrize("size", [1, 16])
@pytest.mark.parametrize(("start", "stop"), [(1.61, 3.12), (0., 1.23), (4.8, None)])
def test_selected_yolo_run_skips_whole_batches_only(video_path, sim, size, start, stop):
    from juggletrack.detect.yolo import YOLODetector

    # Stand in for model inference and record every group sent to it.
    detector = object.__new__(YOLODetector)
    detector.batch_size = size
    observed = BatchedFake(sim.detections)
    detector.detect_batch = observed.detect_batch
    reference = BatchedFake(sim.detections)
    reference.batch_size = size
    options = dict(stride=3, from_s=start, to_s=stop)
    expected = run_offline(video_path, reference, **options)
    selected = run_offline(video_path, detector, **options)

    assert selected == expected
    with VideoReader(video_path) as reader:
        times = {k: t for k, t, _ in reader.frames()}
    batches = [
        batch for batch in reference.batches
        if (size > 1 and batch[0] == 0)
        or any(times[i] >= start and (stop is None or times[i] < stop) for i in batch)
    ]
    assert 0 < len(batches) < len(reference.batches)
    assert observed.batches == batches
    assert selected.session.meta["frames_decoded"] == len(times)


def test_selected_run_keeps_stateful_history_and_saved_stream(tmp_path, video_path, sim):
    history = BatchedFake(sim.detections)
    selected = run_offline(video_path, history, from_s=2., to_s=3., stride=2)
    detector = BatchedFake(sim.detections)
    detector.can_skip_batch = lambda first_idx: True
    saved = run_offline(video_path, detector, from_s=2., to_s=3., stride=2,
                        out_dir=tmp_path, save_intermediates=True)
    assert saved.detections == selected.detections
    assert detector.batches == history.batches
    assert [i for batch in history.batches for i in batch] == list(
        range(0, selected.info.frame_count, 2)
    )
    stream = load_detections_jsonl(tmp_path / "detections.jsonl")
    assert stream == [d for d in sorted(sim.detections, key=lambda d: d.frame_idx)
                      if d.frame_idx % 2 == 0]


def test_window_uses_decoded_time_even_without_an_in_window_sample():
    from juggletrack.pipeline.offline import detect_frames

    class IrregularReader:
        def frames(self, *, ahead):
            for k, t in enumerate([0., .01, .03, .24, .29, .30, .32]):
                yield k, t, None

    detector = BatchedFake([])
    detector.can_skip_batch = lambda first_idx: True
    detector.batch_size = 2
    # The skipped odd frames include .24. No even sample falls in this interval.
    assert detect_frames(IrregularReader(), detector, 2, required_window=(.24, .29)) == ([], 7)
    assert detector.batches == []
    detect_frames(IrregularReader(), detector, 2, required_window=(.29, .30))
    assert detector.batches == [[4, 6]]


def test_detect_video_rejects_bad_stride(video_path, sim):
    with VideoReader(video_path) as reader:
        with pytest.raises(ValueError, match="stride"):
            detect_video(reader, FakeDetector(sim.detections), stride=0)


def test_analyze_video_end_to_end(tmp_path, video_path, sim):
    out = tmp_path / "out"
    sr = analyze_video(
        video_path, FakeDetector(sim.detections),
        out_dir=out, save_intermediates=True,
    )
    # same event results as feeding detections straight to the core
    direct = analyze_detections(sim.detections)
    assert [r.catches for r in sr.runs] == [r.catches for r in direct.runs]
    assert sr.runs[0].catches == 12
    assert sr.drops == direct.drops
    # meta enrichment
    assert sr.meta["fps"] == pytest.approx(30.0, rel=0.01)
    assert sr.meta["video_path"] == str(video_path)
    assert sr.meta["stride"] == 1
    # artifacts on disk
    written = SessionResult.model_validate(
        json.loads((out / "analysis.json").read_text())
    )
    assert written == sr
    assert load_detections_jsonl(out / "detections.jsonl") == sorted(
        sim.detections, key=lambda d: (d.frame_idx,)
    )


def decode_only_first(monkeypatch, n):
    frames = VideoReader.frames

    def first_n(self, **kwargs):
        for item in frames(self, **kwargs):
            if item[0] >= n:
                return
            yield item

    monkeypatch.setattr(VideoReader, "frames", first_n)


def test_analyze_video_records_frames_decoded_beside_header_count(
    video_path, sim, monkeypatch,
):
    full = analyze_video(video_path, FakeDetector(sim.detections))
    assert full.meta["frames_decoded"] == full.meta["frame_count"]

    decode_only_first(monkeypatch, 50)
    cut = analyze_video(video_path, FakeDetector(sim.detections))
    assert cut.meta["frames_decoded"] == 50
    assert cut.meta["frame_count"] == full.meta["frame_count"]


GOOD_ROW = '{"frame_idx": 0, "t": 0.0, "x": 0.5, "y": 0.5}\n'


@pytest.mark.parametrize(("bad_row", "named"), [
    ('{"frame_idx": 2, "t": 0.07, "x": 0.5, "y', "Invalid JSON"),
    ('{"frame_idx": 2, "t": 0.07, "x": 0.5}', "y: Field required"),
    ('{"frame_idx": 2, "t": 0.07, "x": NaN, "y": 0.5}', "x is not finite"),
    ('{"frame_idx": 2, "t": Infinity, "x": 0.5, "y": 0.5}', "t is not finite"),
    ('{"frame_idx": 2, "t": 0.07, "x": 0.5, "y": 0.5, "w": -Infinity}', "w is not finite"),
    ('{"frame_idx": 2, "t": 0.07, "x": 0.5, "y": 0.5, "confidence": NaN}',
     "confidence is not finite"),
])
def test_load_detections_names_the_file_line_and_field(tmp_path, bad_row, named):
    path = tmp_path / "dets.jsonl"
    path.write_text(GOOD_ROW + "\n" + GOOD_ROW + bad_row + "\n")
    with pytest.raises(ValueError) as caught:
        load_detections_jsonl(path)
    message = str(caught.value)
    assert message.startswith(f"{path}:4: "), message
    assert named in message


@pytest.mark.parametrize(("saved", "stride", "enabled", "expected"), [
    (False, 1, None, True), (False, 2, None, False), (True, 1, None, False),
    (True, 1, True, True), (False, 1, False, False),
])
def test_source_pixel_recovery_defaults(video_path, sim, monkeypatch, saved, stride, enabled, expected):
    from juggletrack.pipeline import color_recovery

    calls = []

    def recover(video, info, dets, session, cfg):
        calls.append(video)
        return session

    monkeypatch.setattr(color_recovery, "supplement_color_runs", recover)
    source = sim.detections if saved else FakeDetector(sim.detections)
    run_offline(video_path, source, stride=stride, recover_color_runs=enabled)
    assert bool(calls) == expected
