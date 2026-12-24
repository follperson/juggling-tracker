import sys
import types

import numpy as np
import pytest

from juggletrack.detect import BallDetector
from juggletrack.detect.fake import FakeDetector
from juggletrack.sim import simulate_cascade


def install_fake_yolo_model(monkeypatch, names, cuda=False, mps=False):
    """Install a fake `ultralytics.YOLO` whose instance exposes `names` (as a
    real model would) and records the `classes=` and `device=` kwargs passed to
    `predict`, returning a minimal boxes-less result so `YOLODetector.detect`
    short-circuits. Also installs a fake `torch` reporting the given CUDA and
    MPS availability.
    """
    calls = {}
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class FakeYOLO:
        def __init__(self, model_path):
            calls["model_path"] = model_path
            self.names = names

        def predict(self, frame, **kwargs):
            calls["classes"] = kwargs.get("classes")
            calls["device"] = kwargs.get("device")
            return [types.SimpleNamespace(boxes=None)]

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    return calls


def test_fake_detector_returns_per_frame_detections():
    r = simulate_cascade(n_throws=5, fps=30.0, seed=1)
    det = FakeDetector(r.detections)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    expected_frames = {d.frame_idx for d in r.detections}
    some_frame = min(expected_frames)
    got = det.detect(frame, some_frame, some_frame / 30.0)
    assert got == [d for d in r.detections if d.frame_idx == some_frame]


def test_fake_detector_empty_for_unknown_frame():
    det = FakeDetector([])
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    assert det.detect(frame, 999, 33.3) == []


def test_fake_detector_satisfies_protocol():
    det: BallDetector = FakeDetector([])
    assert callable(det.detect)


def test_detections_from_xywhn_maps_fields():
    import numpy as np

    from juggletrack.detect.yolo import detections_from_xywhn

    xywhn = np.array([[0.5, 0.6, 0.05, 0.08], [0.2, 0.3, 0.04, 0.04]])
    confs = np.array([0.9, 0.15])
    dets = detections_from_xywhn(xywhn, confs, frame_idx=7, t=7 / 30.0)
    assert len(dets) == 2
    d = dets[0]
    assert (d.frame_idx, d.t) == (7, 7 / 30.0)
    assert (d.x, d.y, d.w, d.h) == (0.5, 0.6, 0.05, 0.08)
    assert d.confidence == 0.9


def test_detections_from_xywhn_empty():
    import numpy as np

    from juggletrack.detect.yolo import detections_from_xywhn

    assert detections_from_xywhn(np.zeros((0, 4)), np.zeros(0), 0, 0.0) == []


def test_resolve_ball_classes_coco():
    from juggletrack.detect.yolo import resolve_ball_classes

    coco_like = {0: "person", 32: "sports ball", 33: "kite"}
    assert resolve_ball_classes(coco_like) == (32,)


def test_resolve_ball_classes_finetuned_single_class():
    from juggletrack.detect.yolo import resolve_ball_classes

    assert resolve_ball_classes({0: "ball"}) == (0,)


def test_resolve_ball_classes_unknown_names_means_no_filter():
    from juggletrack.detect.yolo import resolve_ball_classes

    assert resolve_ball_classes({0: "beanbag"}) is None
    assert resolve_ball_classes({}) is None


def test_yolodetector_resolves_classes_from_model_names(monkeypatch):
    """Constructor wiring: classes should come from the loaded model's own
    `names`, not a hardcoded COCO id — a regression guard for the class-id
    bug fixed alongside resolve_ball_classes.
    """
    from juggletrack.detect.yolo import YOLODetector

    calls = install_fake_yolo_model(monkeypatch, {0: "ball"})
    det = YOLODetector(model_path="fake.pt")
    assert det.classes == (0,)

    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    det.detect(frame, 0, 0.0)
    assert calls["classes"] == [0]


def test_yolodetector_passes_none_when_unresolvable(monkeypatch):
    from juggletrack.detect.yolo import YOLODetector

    calls = install_fake_yolo_model(monkeypatch, {0: "cat", 1: "dog"})
    det = YOLODetector(model_path="fake.pt")
    assert det.classes is None

    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    det.detect(frame, 0, 0.0)
    assert calls["classes"] is None


def predicted_device(monkeypatch, device=None, cuda=False, mps=False):
    from juggletrack.detect.yolo import YOLODetector

    calls = install_fake_yolo_model(monkeypatch, {0: "ball"}, cuda=cuda, mps=mps)
    det = YOLODetector(model_path="fake.pt", device=device)
    det.detect(np.zeros((64, 64, 3), dtype=np.uint8), 0, 0.0)
    return calls["device"]


def test_yolodetector_defaults_to_mps_when_only_mps_is_available(monkeypatch):
    assert predicted_device(monkeypatch, mps=True) == "mps"


def test_yolodetector_leaves_device_to_ultralytics_when_cuda_is_available(monkeypatch):
    assert predicted_device(monkeypatch, cuda=True, mps=True) is None


def test_yolodetector_leaves_device_unset_without_a_gpu(monkeypatch):
    assert predicted_device(monkeypatch) is None


def test_yolodetector_explicit_device_wins_over_mps(monkeypatch):
    assert predicted_device(monkeypatch, device="cpu", mps=True) == "cpu"


@pytest.mark.parametrize(("weights", "device", "available", "batched"), [
    ("fake.pt", None, {}, False),
    ("fake.pt", None, {"mps": True}, True),
    ("fake.pt", None, {"cuda": True}, True),
    ("fake.pt", "cpu", {"mps": True}, False),
    ("fake.pt", "mps", {"mps": True}, True),
    ("fake.pt", "0", {"cuda": True}, True),
    ("fake.mlpackage", None, {"mps": True}, False),
    ("fake.onnx", "0", {"cuda": True}, False),
])
def test_yolodetector_batches_only_pytorch_weights_on_a_gpu(
    monkeypatch, weights, device, available, batched,
):
    from juggletrack.detect.yolo import YOLODetector

    install_fake_yolo_model(monkeypatch, {0: "ball"}, **available)
    det = YOLODetector(model_path=weights, device=device)
    assert (det.batch_size > 1) == batched


class _Boxes:
    def __init__(self, value):
        rows = np.array([[value, value, 0.1, 0.1]]) if value else np.zeros((0, 4))
        self.xywhn = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: rows))
        confs = np.full(len(rows), 0.5)
        self.conf = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: confs))
        self._n = len(rows)

    def __len__(self):
        return self._n


def _detector_reading_pixels(monkeypatch, predict_seconds):
    """A YOLODetector whose model boxes each image at its first pixel / 100. Like
    ultralytics, a call past the time limit returns only its first image's boxes."""
    from juggletrack.detect import yolo

    install_fake_yolo_model(monkeypatch, {0: "ball"}, mps=True)
    now = [1000.0]
    monkeypatch.setattr(yolo.time, "time", lambda: now[0])
    det = yolo.YOLODetector(model_path="fake.pt")
    calls = []

    def predict(images, **kwargs):
        calls.append(len(images))
        now[0] += predict_seconds
        late = predict_seconds > 2.0 + 0.05 * len(images)
        return [types.SimpleNamespace(boxes=_Boxes(0 if late and i else image[0, 0, 0] / 100))
                for i, image in enumerate(images)]

    det._model.predict = predict
    return det, calls


@pytest.mark.parametrize(("predict_seconds", "expected_calls"), [
    (0.1, [3]),
    (2.1, [3]),
    (5.0, [3, 1, 1]),
])
def test_batch_keeps_each_frames_boxes_even_past_the_filter_time_limit(
    monkeypatch, predict_seconds, expected_calls,
):
    det, calls = _detector_reading_pixels(monkeypatch, predict_seconds)
    frames = [(7, 0.7, np.full((8, 8, 3), 20, np.uint8)),
              (8, 0.8, np.zeros((8, 8, 3), np.uint8)),
              (9, 0.9, np.full((8, 8, 3), 60, np.uint8))]
    dets = det.detect_batch(frames)
    assert [(d.frame_idx, d.t, d.x) for d in dets] == [(7, 0.7, 0.2), (9, 0.9, 0.6)]
    assert calls == expected_calls


def test_window_keeps_gpu_startup_retries_on_the_original_batch(monkeypatch):
    from juggletrack.detect import yolo
    from juggletrack.pipeline.offline import detect_frames

    class Reader:
        def frames(self, *, ahead):
            for i in range(12):
                yield i, i / 10, np.zeros((8, 8, 3), np.uint8)

    detector, calls = _detector_reading_pixels(monkeypatch, 0.)
    detector.batch_size = 4
    now = [1000.]
    monkeypatch.setattr(yolo.time, "time", lambda: now[0])

    def predict(images, **kwargs):
        # The first call pays model startup. A borderline box appears only
        # if the slow-batch fallback retries that frame on its own.
        if not calls:
            now[0] += 3.
        calls.append(len(images))
        return [types.SimpleNamespace(boxes=_Boxes(.5 if len(images) == 1 else 0))
                for _ in images]

    detector._model.predict = predict
    dets, decoded = detect_frames(Reader(), detector, 1, required_window=(.8, 1.2))
    assert decoded == 12
    assert not [d for d in dets if d.t >= .8]
    assert calls == [4, 1, 1, 1, 1, 4]
