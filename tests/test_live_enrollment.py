"""Single-pass calibration releases images, preserves cutoff and stops fitting."""
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.pipeline.live_enrollment import StreamingColorEnrollment
from juggletrack.pipeline.realtime import RealtimeConfig
from juggletrack.types import Detection
from tests.helpers import cli_words
from tests.test_registered import enrollment, image


def box(index, t):
    return Detection(frame_idx=index, t=t, x=.3, y=.4, w=.08, h=.1, confidence=.8)


def test_current_frame_sampling_exact_selection_cutoff_and_release(monkeypatch):
    import juggletrack.pipeline.live_enrollment as module

    calls = []
    selected_detections = []

    def sample(frame, detection):
        calls.append(detection.frame_idx)
        return enrollment(), dict(detection=detection.model_dump(), circle=[80, 100, 12],
                                  component_radius_px=12.)

    def seeds(detections):
        selected_detections.extend(detections)
        return [], {d.frame_idx: [(0, d)] for d in reversed(detections)}

    monkeypatch.setattr(module, 'sample_flight_appearance', sample)
    monkeypatch.setattr(module, 'flight_enrollment_seeds', seeds)
    learner = StreamingColorEnrollment(.31, RealtimeConfig())
    for index, t in enumerate([0., .11, .31, .9, 1.2]):
        learner.observe(image(), index, t, [box(index, t)])
    assert calls == [0, 1, 2]
    assert [d.t for d in selected_detections] == [0., .11, .31]
    assert learner.status == 'active' and learner.fit_calls == 1
    assert learner.receipt['activation_t'] == .9
    assert [r['frame_idx'] for r in learner.receipt['samples']] == [0, 1, 2]
    assert not learner.detections and not learner.appearances and not learner.primary_events
    assert not any(isinstance(v, np.ndarray) for v in learner.__dict__.values())
    assert learner.recovery.previous is None  # Prefix pixels never initialize motion.
    learner.finalize(1.2)
    assert learner.fit_calls == 1


def test_incomplete_calibration_abstains_without_fitting_and_releases(monkeypatch):
    import juggletrack.pipeline.live_enrollment as module

    monkeypatch.setattr(module, 'sample_flight_appearance', lambda *args: None)
    learner = StreamingColorEnrollment(12., RealtimeConfig())
    learner.observe(image(), 0, 0., [box(0, 0.)])
    learner.finalize(0.)
    assert learner.status == 'incomplete' and learner.fit_calls == 0
    assert learner.receipt['abstained'] and learner.receipt['activation_t'] is None
    assert not learner.detections and not learner.appearances


def test_completed_empty_enrollment_is_explicit_abstention():
    learner = StreamingColorEnrollment(.1, RealtimeConfig())
    learner.observe(image(), 0, 0., [])
    learner.observe(image(), 1, .2, [])
    assert learner.status == 'abstained' and learner.fit_calls == 1
    assert learner.receipt['profiles'] == [] and learner.receipt['abstention_reason']
    for index in range(2, 200):
        learner.observe(image(), index, index/10, [])
    assert learner.fit_calls == 1
    assert not learner.detections and not learner.appearances


@pytest.mark.parametrize('camera,cutoff,expected', [(True, .1, 2), (False, .1, 2), (False, .13, 3)])
def test_live_webcam_zero_and_irregular_source_clock_cutoff(monkeypatch, camera, cutoff, expected):
    import juggletrack.pipeline.live as module

    class Capture:
        index = -1

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == module.cv2.CAP_PROP_FPS:
                return 100.  # Wrong integer cadence cannot determine enrollment.
            if prop == module.cv2.CAP_PROP_FRAME_COUNT:
                return 4
            return [1000., 1040., 1130., 1250.][max(0, self.index)]

        def read(self):
            self.index += 1
            return (True, image()) if self.index < 4 else (False, None)

        def release(self):
            pass

    class Detector:
        seen = []

        def detect(self, frame, index, t):
            self.seen.append((index, t))
            return []

    detector = Detector()
    capture = Capture()
    monkeypatch.setattr(module.cv2, 'VideoCapture', lambda source: capture)
    wall = iter([50., 50.04, 50.13, 50.25])
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: next(wall)))
    states, receipt = [], {}
    final, _ = module.run_live(0 if camera else 'irregular.mp4', detector, display=False,
                               learn_colors_for=cutoff, color_enrollment=receipt,
                               on_state=lambda state, frame: states.append(state))
    assert detector.seen[0] == (0, 0.)
    assert receipt['decoded_prefix_frames'] == expected
    assert receipt['activation_t'] == pytest.approx(.13 if expected == 2 else .25)
    assert final.color_enrollment_status == 'abstained'
    assert len(states) == 4
    assert receipt['retained_prefix_detections'] == 0


@pytest.mark.parametrize('value', ['0', '-1', 'nan', 'inf'])
def test_cli_rejects_bad_learning_duration_before_detector(value):
    result = CliRunner().invoke(app, ['live', '--learn-colors-for', value, '--no-display'])
    assert result.exit_code != 0 and 'finite and positive' in result.output


def test_cli_rejects_ambiguous_learning_activation():
    result = CliRunner().invoke(app, ['live', '--learn-colors-for', '12',
                                     '--live-recovery-after', '0', '--no-display'])
    assert result.exit_code != 0 and 'cannot combine' in result.output


def test_cli_learning_receipt_without_catch_events(tmp_path):
    import json
    from tests.helpers import write_test_video
    from juggletrack.pipeline.offline import save_detections_jsonl

    video, detections, output = tmp_path/'source.mp4', tmp_path/'detections.jsonl', tmp_path/'result'
    write_test_video(video, n_frames=12, fps=30.)
    save_detections_jsonl([], detections)
    result = CliRunner().invoke(app, ['live', str(video), '--detections', str(detections),
                                     '--learn-colors-for', '.1', '--out', str(output), '--no-display'])
    assert result.exit_code == 0, result.output
    report = json.loads((output/'live_session.json').read_text())
    assert report['color_enrollment']['status'] == 'abstained'
    assert len(report['color_enrollment']['source_sha256']) == 64
    assert len(report['color_enrollment']['detections_sha256']) == 64
    assert 'catch_events' not in report


def test_separate_calibration_is_prefix_only_and_keeps_primary_overlap_stream(monkeypatch):
    import juggletrack.pipeline.live as module
    import juggletrack.pipeline.live_enrollment as enrollment_module

    class Capture:
        index = -1

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == module.cv2.CAP_PROP_FPS:
                return 10.
            if prop == module.cv2.CAP_PROP_FRAME_COUNT:
                return 4
            return [1000., 1100., 1200., 1300.][max(0, self.index)]

        def read(self):
            self.index += 1
            return (True, image()) if self.index < 4 else (False, None)

        def release(self):
            pass

    class Detector:
        def __init__(self, x):
            self.x, self.seen = x, []

        def detect(self, frame, index, t):
            self.seen.append(index)
            return [box(index, t).model_copy(update={'x': self.x})]

    original = enrollment_module.StreamingColorEnrollment
    learners = []

    def learner(*args):
        result = original(*args)
        learners.append(result)
        return result

    monkeypatch.setattr(enrollment_module, 'StreamingColorEnrollment', learner)
    monkeypatch.setattr(enrollment_module, 'sample_flight_appearance',
                        lambda frame, d: (enrollment(), dict(detection=d.model_dump())))
    monkeypatch.setattr(enrollment_module, 'flight_enrollment_seeds',
                        lambda ds: ([], {d.frame_idx: [(0, d)] for d in ds}))
    monkeypatch.setattr(module.cv2, 'VideoCapture', lambda source: Capture())
    primary, calibration = Detector(.3), Detector(.6)
    receipt = {}
    module.run_live('irregular.mp4', primary, display=False, learn_colors_for=.2,
                    calibration_detector=calibration, color_enrollment=receipt)
    assert primary.seen == [0, 1, 2, 3]
    assert calibration.seen == [0, 1, 2]  # Inclusive cutoff; no later inference.
    assert receipt['status'] == 'active'
    assert receipt['prefix_detections'] == receipt['primary_prefix_detections'] == 3
    assert all(row['detection']['x'] == .6 for row in receipt['samples'])
    assert all(d.x == .3 for d in learners[0].recovery.primary)
    assert not learners[0].primary_detections


@pytest.mark.parametrize('args,expected', [
    (['--color-calibration-imgsz', '320'], 'requires --learn-colors-for'),
    (['--learn-colors-for', '12', '--color-calibration-imgsz', '640'], 'must differ'),
])
def test_cli_rejects_ambiguous_calibration_detector(args, expected):
    result = CliRunner().invoke(app, ['live', *args, '--no-display'])
    assert result.exit_code != 0 and expected in cli_words(result.output)


def test_cli_separate_calibration_requires_verified_source_receipt(tmp_path):
    from tests.helpers import write_test_video
    from juggletrack.pipeline.offline import save_detections_jsonl

    video = tmp_path/'source.mp4'
    write_test_video(video, n_frames=12, fps=30.)
    primary, calibration = tmp_path/'primary.jsonl', tmp_path/'calibration.jsonl'
    save_detections_jsonl([], primary)
    save_detections_jsonl([], calibration)
    result = CliRunner().invoke(app, ['live', str(video), '--detections', str(primary),
                                     '--color-calibration-detections', str(calibration),
                                     '--learn-colors-for', '.1', '--no-display'])
    assert result.exit_code != 0 and 'requires verified detector source provenance' in result.output
