"""Confirmation timing comes from run_live, including clocks and finalization."""
import json

import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline.drop_timeline import DropTimeline
from juggletrack.pipeline.live import run_live
from juggletrack.pipeline.realtime import RealtimeState
from tests.helpers import cli_words


class Capture:
    def __init__(self, pts=(1000, 1040, 1080)):
        self.pts = pts
        self.idx = -1

    def isOpened(self):
        return True

    def read(self):
        self.idx += 1
        return (True, np.zeros((100, 100, 3), dtype=np.uint8)) if self.idx < len(self.pts) else (False, None)

    def get(self, prop):
        import cv2
        return {cv2.CAP_PROP_FPS: 30, cv2.CAP_PROP_FRAME_COUNT: len(self.pts),
                cv2.CAP_PROP_POS_MSEC: self.pts[min(self.idx, len(self.pts) - 1)] if self.pts else 0}.get(prop, 0)

    def release(self):
        pass


class Engine:
    """Emit one event during feed and a different pending event during finalize."""
    def __init__(self, config):
        self.times = ()
        self.t = 0

    @property
    def confirmed_drop_times(self):
        return self.times

    def feed(self, dets, t):
        self.t = t
        self.times = (0.005,)
        return RealtimeState(t=t, drops_total=1)

    def finalize(self):
        self.times += (0.02,)
        return RealtimeState(t=self.t, drops_total=2)


def setup_capture(monkeypatch, pts=(1000, 1040, 1080)):
    monkeypatch.setattr('juggletrack.pipeline.live.cv2.VideoCapture', lambda source: Capture(pts))
    monkeypatch.setattr('juggletrack.pipeline.live.RealtimeAnalyzer', Engine)


@pytest.mark.parametrize('stop', ['source_end', 'max_frames', 'quit_key', 'keyboard_interrupt'])
def test_actual_loop_separates_feed_hud_from_finalize(monkeypatch, stop):
    setup_capture(monkeypatch)
    timeline = DropTimeline(source='file.mp4')
    states = []

    def on_state(s, f):
        states.append(s.drops_total)
        if stop == 'keyboard_interrupt':
            raise KeyboardInterrupt

    kwargs = {'max_frames': 1} if stop == 'max_frames' else {}
    if stop == 'quit_key':
        monkeypatch.setattr('juggletrack.pipeline.live.cv2.imshow', lambda *args: None)
        monkeypatch.setattr('juggletrack.pipeline.live.cv2.waitKeyEx', lambda delay: ord('q'))
        monkeypatch.setattr('juggletrack.pipeline.live.cv2.destroyAllWindows', lambda: None)
    final, _ = run_live('file.mp4', FakeDetector([]), display=stop == 'quit_key',
                        on_state=on_state, drop_timeline=timeline, **kwargs)
    report = timeline.report
    assert final.drops_total == 2
    assert states and set(states) == {1}
    assert report['stop_reason'] == stop
    assert len(report['confirmations']) == 2  # repeated feed snapshots do not duplicate
    feed, finalized = report['confirmations']
    assert feed['estimated_event_t'] == 0.005
    assert feed['frame_idx'] == 0 and feed['state_t'] == 0
    assert feed['source_pts_s'] == 1
    assert feed['hud_updated'] and not feed['finalized_only']
    assert finalized['phase'] == 'finalize' and finalized['finalized_only']
    assert not finalized['hud_updated']
    assert report['last_hud_drops_total'] == 1 and report['final_drops_total'] == 2
    assert len(report['hud_drop_changes']) == 1
    assert finalized['frame_idx'] == len(states) - 1


def test_fallback_segment_is_rebased_and_not_claimed_as_pts(monkeypatch):
    setup_capture(monkeypatch, (1000, 1040, 0))
    timeline = DropTimeline(source='file.mp4')
    run_live('file.mp4', FakeDetector([]), display=False, drop_timeline=timeline)
    first, fallback = timeline.report['clock_segments']
    assert first['clock_mode'] == 'file_pts'
    assert fallback['clock_mode'] == 'file_fps_fallback_rebased'
    assert fallback['frame_idx'] == 2
    assert fallback['state_t'] == pytest.approx(0.04 + 1 / 30)
    assert fallback['source_pts_s'] is None
    assert timeline.report['confirmations'][-1]['source_pts_s'] is None


def test_webcam_uses_relative_monotonic_clock(monkeypatch):
    setup_capture(monkeypatch)
    timeline = DropTimeline(source=0)
    states = []
    run_live(0, FakeDetector([]), display=False, max_frames=2, drop_timeline=timeline,
             on_state=lambda s, f: states.append(s))
    assert states[0].t == 0 and states[1].t > states[0].t
    assert timeline.report['clock_segments'][0]['clock_mode'] == 'webcam_relative_monotonic'
    assert all(e['source_pts_s'] is None for e in timeline.report['confirmations'])


@pytest.mark.parametrize("provisional", [False, True])
def test_opt_in_does_not_change_real_engine_counts_or_hud(tmp_path, provisional):
    from juggletrack.sim import simulate_cascade
    from tests.helpers import write_test_video

    sim = simulate_cascade(n_throws=10, drop_at_throw=7, fps=30, seed=2)
    video = tmp_path / 'source.mp4'
    write_test_video(video, n_frames=max(d.frame_idx for d in sim.detections) + 1, fps=30)
    a, b = [], []
    plain, _ = run_live(str(video), FakeDetector(sim.detections), display=False,
                        on_state=lambda s, f: a.append(s.model_dump(exclude={'last_analysis_ms'})))
    timeline = DropTimeline(source=str(video), provisional=provisional)
    observed, _ = run_live(str(video), FakeDetector(sim.detections), display=False,
                           drop_timeline=timeline,
                           on_state=lambda s, f: b.append(s.model_dump(exclude={'last_analysis_ms'})))
    assert a == b
    assert plain.model_dump(exclude={'last_analysis_ms'}) == observed.model_dump(exclude={'last_analysis_ms'})
    assert observed.drops_total > 0
    assert len(timeline.report['confirmations']) == observed.drops_total


@pytest.mark.parametrize('target', ['source', 'detections', 'sidecar', 'live_session', 'earlier_session'])
@pytest.mark.parametrize('alias', ['same', 'symlink', 'hardlink'])
def test_cli_protects_timeline_input_and_output_aliases(tmp_path, target, alias):
    video = tmp_path / 'video.mp4'
    dets = tmp_path / 'detections.jsonl'
    sidecar = tmp_path / 'analysis.json'
    out = tmp_path / 'live'
    out.mkdir()
    session, earlier = out / 'live_session.json', out / 'live_session-1.json'
    for p in [video, dets, sidecar, session, earlier]:
        p.write_text('sentinel')
    protected = dict(source=video, detections=dets, sidecar=sidecar, live_session=session,
                     earlier_session=earlier)[target]
    path = protected
    if alias != 'same':
        path = tmp_path / 'alias.json'
        if alias == 'symlink':
            path.symlink_to(protected)
        else:
            path.hardlink_to(protected)
    result = CliRunner().invoke(app, ['live', str(video), '--detections', str(dets),
                                     '--out', str(out), '--drop-timeline', str(path)])
    assert result.exit_code == 2
    assert 'must not overwrite' in result.output
    assert all(p.read_text() == 'sentinel' for p in [video, dets, sidecar, session, earlier])


def test_cli_protects_live_session_aliasing_input_with_timeline(tmp_path):
    video = tmp_path / 'video.mp4'
    video.write_text('sentinel')
    out = tmp_path / 'live'
    out.mkdir()
    (out / 'live_session.json').symlink_to(video)
    timeline = tmp_path / 'timeline.json'
    result = CliRunner().invoke(app, ['live', str(video), '--model', 'x.pt', '--out', str(out),
                                     '--drop-timeline', str(timeline)])
    assert result.exit_code == 2 and 'must not overwrite' in cli_words(result.output)
    assert not timeline.exists() and video.read_text() == 'sentinel'


def test_cli_writes_empty_timeline_and_source_binding(tmp_path, monkeypatch):
    from tests.helpers import write_test_video
    video = tmp_path / 'empty.mp4'
    write_test_video(video, n_frames=3, fps=30)
    detections = tmp_path / 'detections.jsonl'
    detections.write_text('')
    output = tmp_path / 'new' / 'timeline.json'
    result = CliRunner().invoke(app, ['live', str(video), '--detections', str(detections),
                                     '--no-display', '--drop-timeline', str(output)])
    assert result.exit_code == 0, result.output
    report = json.loads(output.read_text())
    assert report['confirmations'] == [] and report['final_drops_total'] == 0
    assert report['detector_source_binding'] == 'unbound'
    assert len(report['source_sha256']) == len(report['detections_sha256']) == 64


def test_short_read_is_distinguished_from_early_user_stop(monkeypatch):
    import cv2

    class ShortCapture(Capture):
        def get(self, prop):
            return 100 if prop == cv2.CAP_PROP_FRAME_COUNT else super().get(prop)

    monkeypatch.setattr('juggletrack.pipeline.live.cv2.VideoCapture', lambda source: ShortCapture())
    monkeypatch.setattr('juggletrack.pipeline.live.RealtimeAnalyzer', Engine)
    timeline = DropTimeline(source='file.mp4')
    run_live('file.mp4', FakeDetector([]), display=False, drop_timeline=timeline)
    assert timeline.report['stop_reason'] == 'short_read'
    assert timeline.report['frames_processed'] == 3


def test_empty_source_has_no_surfaced_frame(monkeypatch):
    setup_capture(monkeypatch)
    monkeypatch.setattr('juggletrack.pipeline.live.cv2.VideoCapture', lambda source: Capture(()))
    # Real engine: an empty source must not invent a confirmation at finalize.
    from juggletrack.pipeline.realtime import RealtimeAnalyzer
    monkeypatch.setattr('juggletrack.pipeline.live.RealtimeAnalyzer', RealtimeAnalyzer)
    timeline = DropTimeline(source='file.mp4')
    run_live('file.mp4', FakeDetector([]), display=False, drop_timeline=timeline)
    assert timeline.report['confirmations'] == []
    assert timeline.report['frames_processed'] == 0
    assert timeline.report['clock_segments'][0]['frame_idx'] is None
    assert timeline.report['clock_segments'][0]['source_pts_s'] is None


def test_timeline_cannot_overwrite_local_model(tmp_path):
    from typer.testing import CliRunner

    from juggletrack.cli import app

    weights = tmp_path / 'practice.pt'
    weights.write_bytes(b'original weights')
    result = CliRunner().invoke(app, ['live', '0', '--model', str(weights),
                                      '--drop-timeline', str(weights)])
    assert result.exit_code == 2
    assert 'must not overwrite' in result.output
    assert weights.read_bytes() == b'original weights'
