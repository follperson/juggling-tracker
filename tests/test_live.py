import numpy as np
import pytest

from juggletrack.analyze import analyze_detections
from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline.live import _hud_lines, run_live
from juggletrack.pipeline.realtime import RealtimeState
from juggletrack.sim import simulate_cascade
from tests.helpers import write_test_video


@pytest.fixture()
def sim_video(tmp_path):
    sim = simulate_cascade(n_throws=12, fps=30.0, seed=1)
    n_frames = max(d.frame_idx for d in sim.detections) + 1
    video = tmp_path / "live.mp4"
    write_test_video(video, n_frames=n_frames, fps=30.0)
    return sim, video


def test_run_live_file_source_headless_parity(sim_video):
    sim, video = sim_video
    final, fps = run_live(str(video), FakeDetector(sim.detections), display=False)
    offline = analyze_detections(sim.detections)
    assert final.catches_total == sum(r.catches for r in offline.runs)
    assert final.runs_completed == len(offline.runs)
    assert fps > 0


def test_run_live_max_frames_stops_early(sim_video):
    sim, video = sim_video
    states = []
    final, _ = run_live(
        str(video), FakeDetector(sim.detections), display=False,
        max_frames=30, on_state=lambda s, f: states.append(s),
    )
    assert len(states) == 30
    assert final.t <= 30 / 30.0 + 0.05


def test_run_live_on_state_receives_annotated_frames(sim_video):
    """T5: the original `f[:30].sum() > 0` check was satisfiable by
    draw_hand_line alone -- hand_line_y defaults to 0.0 before any arcs are
    recognized, which draws a full-width line at row 0 (inside the checked
    band) regardless of whether draw_hud does anything at all. Only check
    frames where hand_line_y is comfortably below the HUD's own row band
    (0.2 * 240 = 48, far above the checked rows 0-29), so a nonzero top
    band can only be attributed to the HUD text."""
    sim, video = sim_video
    captured = []
    run_live(str(video), FakeDetector(sim.detections), display=False,
             max_frames=40,
             on_state=lambda s, f: captured.append((s.hand_line_y, f.copy())))
    assert captured and all(isinstance(f, np.ndarray) for _, f in captured)
    hud_candidates = [f for hl, f in captured if hl > 0.2]
    assert hud_candidates, "no captured frame had a recognized (non-zero-row) hand line"
    assert any(f[:30].sum() > 0 for f in hud_candidates)


def test_run_live_bad_source_raises():
    from juggletrack.detect.fake import FakeDetector

    with pytest.raises(ValueError):
        run_live("/nonexistent/video.mp4", FakeDetector([]), display=False)


def test_hud_lines_idle_shows_totals_not_stale_current_run():
    """S2: idle (no run active) must branch like overlay.py's idle HUD
    ('runs N  catches TOTAL  drops D'), not show a stale 'run N+1 catches 0'
    -- the old single-branch HUD always displayed the "run N" form, so a
    just-closed run momentarily showed catches_current_run=0 (already
    reset) attached to a run label, misleadingly implying zero catches for
    a run that just had some."""
    idle = RealtimeState(t=1.0, catches_total=12, throws_total=12, drops_total=1,
                          runs_completed=2, run_active=False, catches_current_run=0)
    lines = _hud_lines(idle, run_history=[], fps=30.0)
    assert lines == ["runs 2  catches 12  drops seen 1  fps 30"]


def test_hud_lines_active_shows_current_run_progress():
    active = RealtimeState(t=1.0, catches_total=17, throws_total=18, drops_total=1,
                            runs_completed=2, run_active=True, catches_current_run=5)
    lines = _hud_lines(active, run_history=[], fps=30.0)
    assert lines == ["run 3  catches 5  drops seen 1  fps 30"]


def test_hud_lines_includes_run_history_when_present():
    """S2: spec §8's 'run history' overlay element -- a compact second line
    of the last few completed runs' catch counts, capped at 5 so a long
    session doesn't grow the line unboundedly."""
    idle = RealtimeState(t=1.0, runs_completed=7, run_active=False)
    lines = _hud_lines(idle, run_history=[3, 12, 8, 9, 15, 4, 10], fps=30.0)
    assert len(lines) == 2
    assert lines[1] == "history: 8, 9, 15, 4, 10"


def test_run_live_hud_run_history_tracks_completed_runs(tmp_path, monkeypatch):
    """The first streak reaches the HUD before the second closes at finalize."""
    import juggletrack.pipeline.live as live_module
    from juggletrack.types import Detection

    def shift(dets, dt_s, dframes):
        return [
            Detection(frame_idx=d.frame_idx + dframes, t=d.t + dt_s, x=d.x, y=d.y,
                      w=d.w, h=d.h, confidence=d.confidence)
            for d in dets
        ]

    a = simulate_cascade(n_throws=10, fps=30.0, noise=0.003, dropout=0.1, seed=29)
    b = simulate_cascade(n_throws=10, fps=30.0, noise=0.003, dropout=0.1, seed=30)
    gap_s = 3.0
    dt_s = gap_s + a.run_end - b.run_start
    dframes = round(dt_s * 30.0)
    dets = a.detections + shift(b.detections, dt_s, dframes)

    offline = analyze_detections(dets)
    assert len(offline.runs) == 2, "fixture must offline-segment into 2 runs"
    off_catches = [r.catches for r in offline.runs]

    n_frames = max(d.frame_idx for d in dets) + 1
    video = tmp_path / "two_run_live.mp4"
    write_test_video(video, n_frames=n_frames, fps=30.0)

    recorded: list[tuple[int, list[int]]] = []
    real_hud_lines = live_module._hud_lines

    def spy(state, run_history, fps):
        recorded.append((state.runs_completed, list(run_history)))
        return real_hud_lines(state, run_history, fps)

    monkeypatch.setattr(live_module, "_hud_lines", spy)
    labels = []
    monkeypatch.setattr(live_module, "draw_live_text", lambda frame, large, lines: labels.extend(lines))

    final, _ = run_live(str(video), FakeDetector(dets), display=False)

    assert final.runs_completed == 2

    # The mid-loop bookkeeping this test exists to exercise: run_history
    # must have picked up run 1's catch count WHILE the loop was still
    # running -- before run 2 even starts, let alone before finalize().
    mid_loop_with_history = [(rc, hist) for rc, hist in recorded if hist]
    assert mid_loop_with_history, (
        "run_history stayed empty for the whole loop -- the "
        "completed run bookkeeping in run_live's "
        "loop was never exercised"
    )
    first_rc, first_hist = mid_loop_with_history[0]
    assert f"Best primary run: {off_catches[0]} catches" in labels
    assert first_rc == 1, f"run_history first appeared at runs_completed={first_rc}, want 1"
    assert first_hist == [off_catches[0]], (
        f"run_history={first_hist} right after run 1 closed; want "
        f"[{off_catches[0]}] (offline run 1's own catch count)"
    )


def test_run_live_file_source_pts_seam_rebases_like_videoreader(sim_video, monkeypatch):
    """S1: file-source timestamps in run_live must apply the SAME PTS
    health rule as VideoReader.frames() (video/reader.py) -- healthy PTS
    for a while, then a common all-zero "unsupported" sentinel mid-stream,
    must rebase off the last known-good (t, idx) pair rather than jump to
    the absolute idx/fps clock (which can go backward relative to where
    PTS had already drifted, breaking downstream parabola fits). Mirrors
    tests/test_video_reader.py::
    test_frame_timestamps_rebase_at_pts_seam_stay_monotonic's fixture and
    reasoning, applied to the live loop instead of VideoReader."""
    import cv2

    sim, video = sim_video

    class _HealthyThenZeroPtsCap:
        """Reports real-seeming (24fps-rate) PTS for the first 10 frames,
        then the common all-zero sentinel from frame 10 on."""

        def __init__(self, real):
            self._real = real
            self._idx = 0

        def read(self):
            ok, frame = self._real.read()
            if ok:
                self._idx += 1
            return ok, frame

        def get(self, prop_id):
            if prop_id == cv2.CAP_PROP_POS_MSEC:
                if self._idx - 1 < 10:
                    return (self._idx - 1) * (1000.0 / 24.0)
                return 0.0
            return self._real.get(prop_id)

        def __getattr__(self, name):
            return getattr(self._real, name)

    real_ctor = cv2.VideoCapture
    monkeypatch.setattr(cv2, "VideoCapture", lambda src: _HealthyThenZeroPtsCap(real_ctor(src)))

    ts = []
    run_live(str(video), FakeDetector(sim.detections), display=False,
             on_state=lambda s, f: ts.append(s.t))

    assert all(b > a for a, b in zip(ts, ts[1:])), (
        "timestamps must stay strictly monotonic across the PTS seam"
    )
    # The seam itself must continue from the last known-good PTS (0.375 at
    # idx=9), not jump back to the absolute idx/fps clock (10/30=0.3333,
    # which would be a backward jump).
    assert ts[10] == pytest.approx(ts[9] + 1 / 30.0)
    post_seam = ts[10:]
    deltas = [b - a for a, b in zip(post_seam, post_seam[1:])]
    assert all(d == pytest.approx(1 / 30.0) for d in deltas)


def test_run_live_warmup_latency_does_not_drag_down_mean_fps(sim_video, monkeypatch):
    """S3: mean_processing_fps must be warmup-corrected -- a slow FIRST
    detect() call (simulating cap-open/detector-construction latency
    bleeding into the loop) must not drag down the returned mean the way a
    naive from-the-start (idx+1)/elapsed calculation would."""
    import time as time_module

    sim, video = sim_video

    class _SlowFirstFrameDetector:
        def __init__(self, real):
            self._real = real
            self._first = True

        def detect(self, frame, idx, t):
            if self._first:
                self._first = False
                time_module.sleep(0.2)
            return self._real.detect(frame, idx, t)

    final, mean_fps = run_live(
        str(video), _SlowFirstFrameDetector(FakeDetector(sim.detections)),
        display=False, max_frames=30,
    )
    # A naive (idx+1)/elapsed-since-loop-start mean over ~30 fast frames
    # plus one 0.2s outlier would land in the double digits at best; the
    # warmup-corrected mean (excluding that one interval) should be far
    # higher on any machine capable of running this test suite.
    assert mean_fps > 100, f"mean_fps={mean_fps:.1f} -- warmup latency was not excluded"


def test_run_live_file_source_warns_on_short_read(sim_video, monkeypatch, capsys):
    """S6: a file source that ends well short of its own reported frame
    count likely hit a decode problem partway through, not a clean
    end-of-stream -- warn to stderr rather than staying silent."""
    import cv2

    sim, video = sim_video

    class _InflatedFrameCountCap:
        def __init__(self, real):
            self._real = real

        def get(self, prop_id):
            if prop_id == cv2.CAP_PROP_FRAME_COUNT:
                return self._real.get(prop_id) * 10
            return self._real.get(prop_id)

        def __getattr__(self, name):
            return getattr(self._real, name)

    real_ctor = cv2.VideoCapture
    monkeypatch.setattr(cv2, "VideoCapture", lambda src: _InflatedFrameCountCap(real_ctor(src)))

    run_live(str(video), FakeDetector(sim.detections), display=False)
    err = capsys.readouterr().err
    assert "stream may have ended early" in err


def test_run_live_max_frames_stop_does_not_warn(sim_video, monkeypatch, capsys):
    """Contrast with the above: an intentional --max-frames early stop is
    NOT a short-read problem and must not warn."""
    sim, video = sim_video
    run_live(str(video), FakeDetector(sim.detections), display=False, max_frames=10)
    err = capsys.readouterr().err
    assert "stream may have ended early" not in err


def _session(state):
    """The finalized session without the wall-clock analysis timing."""
    return state.model_dump(exclude={"last_analysis_ms"})


class _RaiseAtFrameDetector:
    def __init__(self, real, frame_idx, exc):
        self._real = real
        self._frame_idx = frame_idx
        self._exc = exc

    def detect(self, frame, idx, t):
        if idx == self._frame_idx:
            raise self._exc
        return self._real.detect(frame, idx, t)


def test_run_live_ctrl_c_returns_finalized_session(sim_video, capsys):
    """Ctrl-C must end the session the way q does: run_live returns the
    finalized state for every frame processed so far, so the CLI can print
    the summary and write --out. With --no-display it is the only way to
    stop a webcam session."""
    sim, video = sim_video
    expected, _ = run_live(str(video), FakeDetector(sim.detections), display=False,
                           max_frames=60)
    capsys.readouterr()

    final, _ = run_live(
        str(video),
        _RaiseAtFrameDetector(FakeDetector(sim.detections), 60, KeyboardInterrupt()),
        display=False,
    )

    assert _session(final) == _session(expected)
    assert "stream may have ended early" not in capsys.readouterr().err


def test_run_live_q_press_does_not_warn(sim_video, monkeypatch, capsys):
    """Pressing q is a deliberate stop, not a truncated file."""
    import cv2

    sim, video = sim_video
    keys = iter([-1] * 59 + [ord("q")])
    monkeypatch.setattr(cv2, "imshow", lambda name, frame: None)
    monkeypatch.setattr(cv2, "waitKeyEx", lambda delay: next(keys))
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    final, _ = run_live(str(video), FakeDetector(sim.detections), display=True)

    expected, _ = run_live(str(video), FakeDetector(sim.detections), display=False,
                           max_frames=60)
    assert _session(final) == _session(expected)
    assert "stream may have ended early" not in capsys.readouterr().err


def test_run_live_detector_error_propagates_without_short_read_warning(sim_video, capsys):
    """A detector failure is not a truncated file: the error reaches the
    caller and the short-read warning stays quiet."""
    sim, video = sim_video
    with pytest.raises(RuntimeError, match="detector broke"):
        run_live(
            str(video),
            _RaiseAtFrameDetector(FakeDetector(sim.detections), 60,
                                  RuntimeError("detector broke")),
            display=False,
        )
    assert "stream may have ended early" not in capsys.readouterr().err


def test_run_live_imshow_failure_continues_headless(sim_video, monkeypatch, capsys):
    """A display backend that cannot open a window falls back to headless
    and still processes the whole stream."""
    import cv2

    sim, video = sim_video

    def broken_imshow(name, frame):
        raise cv2.error("no display")

    monkeypatch.setattr(cv2, "imshow", broken_imshow)

    final, _ = run_live(str(video), FakeDetector(sim.detections), display=True)

    expected, _ = run_live(str(video), FakeDetector(sim.detections), display=False)
    assert _session(final) == _session(expected)
    assert "continuing headless" in capsys.readouterr().err


def test_run_live_webcam_source_retries_transient_read_failures(monkeypatch):
    """S6: a webcam source gets a bounded retry (not an immediate
    end-of-stream conclusion) on a transient read() failure -- e.g. a
    single dropped USB frame -- so the session doesn't end after one
    hiccup. The proxy below never touches real hardware (source=0 is only
    ever handed to the monkeypatched cv2.VideoCapture constructor)."""
    import cv2

    class _FlakyWebcamCap:
        def __init__(self):
            self._frame = np.zeros((240, 320, 3), dtype=np.uint8)
            self._reads = 0

        def isOpened(self):
            return True

        def read(self):
            self._reads += 1
            if self._reads in (2, 3):  # transient failures, still recoverable
                return False, None
            if self._reads > 25:
                return False, None  # the "camera" is gone for good
            return True, self._frame.copy()

        def get(self, prop_id):
            return 30.0

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda src: _FlakyWebcamCap())
    states = []
    run_live(0, FakeDetector([]), display=False, on_state=lambda s, f: states.append(s))
    assert len(states) > 15, (
        f"only {len(states)} frames processed -- the transient failures at "
        "reads 2-3 should have been retried, not treated as end-of-stream"
    )


def test_score_review_preserves_edits_when_the_window_closes(monkeypatch):
    import cv2

    from juggletrack.pipeline.live import PracticeScore, _review_score
    from juggletrack.pipeline.realtime import RunRecord

    run = RunRecord(start_t=0, end_t=5, catches=3, throws=4, drops=1, end_reason="finalize")
    score = PracticeScore(primary_runs=(run,))
    state = RealtimeState(t=5, catches_total=3, drops_total=1, runs_completed=1)
    score.handle_key(ord("-"), state)
    keys = iter([ord("u"), ord("s"), -1])
    visible = iter([1, 1, 0])
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "waitKeyEx", lambda _: next(keys))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: next(visible))
    monkeypatch.setattr(cv2, "destroyWindow", lambda title: None)
    _review_score(score, state)
    assert score.primary_run_catches == [2]
    assert score.removed == 1
    assert score.primary_runs == (run,)


def test_score_review_skips_a_failed_display(sim_video, monkeypatch):
    import cv2

    from juggletrack.pipeline.live import PracticeScore

    def fail(*args):
        raise cv2.error("display unavailable")

    shown = []
    monkeypatch.setattr(cv2, "imshow", fail)
    monkeypatch.setattr("juggletrack.pipeline.live._review_score", lambda *args: shown.append(1))
    sim, video = sim_video
    final, _ = run_live(str(video), FakeDetector(sim.detections), max_frames=3,
                        practice=PracticeScore(), review_score=True)
    assert not shown
    assert final.t > 0


def test_practice_only_adjusts_between_runs_and_within_bounds():
    from juggletrack.pipeline.live import PracticeScore

    score = PracticeScore()
    idle = RealtimeState(t=1, catches_total=1)
    active = RealtimeState(t=2, run_active=True, catches_total=2)
    score.handle_key(ord("-"), RealtimeState(t=0))
    score.handle_key(ord("-"), active)
    assert score.removed == 0
    for _ in range(2):
        score.handle_key(ord("-"), idle)
    assert score.hint(idle).startswith("Practice 0 ")
    assert not score.hint(active)
    score.handle_key(ord("u"), active)
    assert score.removed == 1
    for _ in range(2):
        score.handle_key(ord("u"), idle)
    assert score.removed == 0
    assert idle.catches_total == 1


def test_practice_drop_correction_is_bounded_even_without_catches():
    from juggletrack.pipeline.live import PracticeScore

    score = PracticeScore()
    idle = RealtimeState(t=1, drops_total=1)
    active = RealtimeState(t=2, run_active=True, drops_total=2)
    score.handle_key(ord("d"), RealtimeState(t=0))
    score.handle_key(ord("d"), active)
    assert score.removed_drops == 0
    for _ in range(2):
        score.handle_key(ord("d"), idle)
    score.handle_key(ord("u"), active)
    assert score.removed_drops == 1
    assert score.hints(idle) == ["[u] undo drop edit", "Practice drops 0"]
    assert not score.hints(active)
    assert score.removed == 0
    assert score.primary_run_catches is None
    assert idle.drops_total == 1


def test_only_final_review_can_add_a_drop_even_when_no_drops_were_detected():
    from juggletrack.pipeline.live import PracticeScore

    score = PracticeScore()
    state = RealtimeState(t=1, catches_total=1)
    score.handle_key(ord("a"), state)
    assert score.drop_total(state) == 0
    score.handle_key(ord("-"), state)
    score.handle_key(ord("a"), state, final=True)
    assert score.hints(state)[0] == "[u] undo drop edit"
    assert score.drop_total(state) == score.removed == 1
    for _ in range(2):
        score.handle_key(ord("d"), state, final=True)
    assert score.added_drops == score.removed_drops == 1
    assert score.drop_total(state) == 0
    for drops, removed in [(1, 1), (0, 1), (0, 0)]:
        score.handle_key(ord("u"), state, final=True)
        assert (score.drop_total(state), score.removed) == (drops, removed)
    assert not score.has_drop_edits
    assert state.drops_total == 0


def test_practice_undo_follows_drop_and_catch_edits_across_runs():
    from juggletrack.pipeline.live import PracticeScore
    from juggletrack.pipeline.realtime import RunRecord

    first = RunRecord(start_t=0, end_t=1, catches=2, throws=3, drops=1, end_reason="close")
    score = PracticeScore(primary_runs=(first,))
    idle = RealtimeState(t=1, drops_total=1, catches_total=2, runs_completed=1)
    for key in "sd-":
        score.handle_key(ord(key), idle)
    assert (score.removed, score.removed_drops) == (2, 1)
    assert score.primary_run_catches == [1]

    score.primary_runs += (RunRecord(start_t=2, end_t=3, catches=4, throws=5, drops=1,
                                     end_reason="close"),)
    later = RealtimeState(t=4, drops_total=2, catches_total=6, runs_completed=2)
    score.handle_key(ord("d"), later)
    assert score.removed_drops == 2
    assert "[u] undo drop edit" in score.hints(later)
    for catches, drops in [(2, 1), (1, 1), (1, 0), (0, 0)]:
        score.handle_key(ord("u"), later)
        assert (score.removed, score.removed_drops) == (catches, drops)
        assert score.primary_run_catches == ([1, 4] if catches else None)
        if catches == 2:
            assert "[u] undo catch edit" in score.hints(later)


def test_practice_streak_correction_and_undo_are_lifo_across_runs():
    from juggletrack.pipeline.live import PracticeScore
    from juggletrack.pipeline.realtime import RunRecord

    runs = (
        RunRecord(start_t=0, end_t=1, catches=3, throws=4, drops=0, end_reason="close"),
        RunRecord(start_t=2, end_t=3, catches=5, throws=6, drops=0, end_reason="close"),
    )
    score = PracticeScore(primary_runs=runs[:1])
    first_break = RealtimeState(t=1, catches_total=3, runs_completed=1)
    second_run = RealtimeState(t=2, catches_total=4, runs_completed=1, run_active=True)
    second_break = RealtimeState(t=3, catches_total=8, runs_completed=2)

    score.handle_key(ord("s"), first_break)
    score.handle_key(ord("s"), second_run)
    assert score.removed == 1
    assert score.primary_run_catches == [2]
    score.handle_key(ord("u"), second_run)
    assert score.removed == 1

    score.primary_runs = runs
    score.handle_key(ord("-"), second_break)
    assert score.primary_run_catches == [2, 5]
    score.handle_key(ord("s"), second_break)
    assert score.removed == 3
    assert score.primary_run_catches == [2, 4]
    score.handle_key(ord("u"), second_break)
    assert score.removed == 2
    assert score.primary_run_catches == [2, 5]
    score.handle_key(ord("u"), second_break)
    assert score.removed == 1
    assert score.primary_run_catches == [2, 5]
    score.handle_key(ord("u"), second_break)
    assert score.removed == 0
    assert score.primary_run_catches is None
    assert score.primary_runs == runs


def test_practice_streak_correction_stops_when_latest_streak_reaches_zero():
    from juggletrack.pipeline.live import PracticeScore
    from juggletrack.pipeline.realtime import RunRecord

    score = PracticeScore()
    score.handle_key(ord("s"), RealtimeState(t=0, catches_total=1))
    assert score.removed == 0

    score.primary_runs = (
        RunRecord(start_t=0, end_t=1, catches=3, throws=4, drops=0, end_reason="close"),
        RunRecord(start_t=2, end_t=3, catches=1, throws=2, drops=0, end_reason="close"),
    )
    second_break = RealtimeState(t=3, catches_total=4, runs_completed=2)
    score.handle_key(ord("s"), second_break)
    score.handle_key(ord("s"), second_break)
    assert score.removed == 1
    assert score.primary_run_catches == [3, 0]


def test_idle_hud_accounts_for_late_catch_without_changing_streaks():
    history = [3, 5]
    idle = RealtimeState(t=14, runs_completed=2, catches_total=9)
    assert _hud_lines(idle, history, 30) == [
        "runs 2  catches 9  drops seen 0  fps 30", "history: 3, 5", "other catches: 1",
    ]
    assert history == [3, 5]
    for state in (idle.model_copy(update={"catches_total": 8}),
                  idle.model_copy(update={"run_active": True, "catches_current_run": 1})):
        assert len(_hud_lines(state, history, 30)) == 2


def test_idle_hud_distinguishes_older_streaks_from_other_catches():
    idle = RealtimeState(t=99, runs_completed=7, catches_total=30)
    assert _hud_lines(idle, [4, 6, 1, 2, 3, 4, 5], 30)[1:] == [
        "history: 1, 2, 3, 4, 5", "catches in earlier runs: 10", "other catches: 5",
    ]
    assert _hud_lines(RealtimeState(t=2, catches_total=1), [], 30)[-1] == "other catches: 1"


def test_live_window_adds_a_late_catch_to_the_streak_it_belongs_to(tmp_path, monkeypatch):
    """Four landings are confirmed 2.6 s after the streak closed on screen with two."""
    import cv2

    import juggletrack.pipeline.live as live_module
    from juggletrack.pipeline.live import PracticeScore

    sim = simulate_cascade(n_throws=8, noise=0.008, dropout=0.25, seed=8)
    video = tmp_path / "late.mp4"
    write_test_video(video, n_frames=330, fps=30.0)
    frames, lines, keys = [], [], [ord("s")]

    def press(_delay):
        frames.append(list(lines))
        lines.clear()
        return keys.pop() if keys and "history: 2" in frames[-1] else -1

    monkeypatch.setattr(live_module, "draw_live_text", lambda frame, large, small: lines.extend(small))
    monkeypatch.setattr(cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(cv2, "waitKeyEx", press)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    practice = PracticeScore()
    final, _ = run_live(str(video), FakeDetector(sim.detections), practice=practice)

    shown = [line for frame in frames for line in frame if line.startswith(("history", "Best", "other"))]
    assert list(dict.fromkeys(shown)) == [
        "history: 2", "Best primary run: 2 catches", "history: 6", "Best primary run: 6 catches",
    ]
    assert any("Practice runs: 5  best 5" in frame for frame in frames)
    assert [r.catches for r in practice.primary_runs] == [final.catches_total] == [6]
