"""Opposing motion in a replay can support a description without another catch."""

import pytest
from typer.testing import CliRunner

from juggletrack.analyze import AnalyzeConfig, analyze_detections
from juggletrack.cli import app
from juggletrack.pipeline import overlay
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.practice.motion import opposing_motion
from juggletrack.practice.patterns import recognize_patterns
from juggletrack.types import Detection
from tests.helpers import write_test_video


def sequence(*, mirror=False, returns=range(9), missing_center=False):
    """30 Hz, one high throw every 19 frames and a short return after the catch."""
    points = []
    for i in range(9):
        start = 14 + 19 * i
        for high, first, duration in [(True, start, 29), (False, start + 35, 13)]:
            if not high and i not in returns:
                continue
            for k in range(duration + 1):
                if not high and missing_center and k == 6:
                    continue
                frame = first + k
                x = 0.32 + 0.36 * k / duration
                y = 0.69 - 1.35 * (k / 30) * ((duration - k) / 30)
                points.append(Detection(frame_idx=frame, t=frame / 30, y=y,
                                        x=x if high != mirror else 1 - x, w=0.018, h=0.025))
    return sorted(points, key=lambda p: p.t)


def cues(points):
    session = analyze_detections(points)
    assert len(session.arcs) == 9
    return opposing_motion(recognize_patterns(session), session.arcs, points, AnalyzeConfig())


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("missing_center", [False, True])
def test_screen_direction_with_short_returns(mirror, missing_center):
    cue, = cues(sequence(mirror=mirror, missing_center=missing_center))[1]
    assert cue.label == ("High left, low right" if mirror else "High right, low left")
    assert (cue.start_t, cue.end_t) == pytest.approx((58 / 30, 172 / 30))


def test_one_return_is_insufficient_and_missing_return_breaks_the_sequence():
    assert not cues(sequence(returns=[2]))
    before, after = cues(sequence(returns=[0, 1, 2, 4, 5, 6]))[1]
    assert before.end_t < (49 + 3 * 19) / 30 < after.start_t


@pytest.mark.parametrize("drift", [0, 0.003])
def test_short_distractors_cannot_stand_in_for_leftward_motion(drift):
    points = sequence(returns=[])
    for i in range(9):
        # Five nearby fragments appear in succession. None moves left.
        for j in range(10):
            frame = 14 + 19 * i + 34 + j
            x = 0.606 - 0.046 * (j // 2) + drift * (j % 2)
            points.append(Detection(frame_idx=frame, t=frame / 30, x=x, y=0.67))
    assert not cues(sorted(points, key=lambda p: p.t))


def test_motion_on_replay_only_between_returns_does_not_reclassify_or_recount(tmp_path, monkeypatch):
    video, det = tmp_path / "practice.mp4", tmp_path / "detections.jsonl"
    write_test_video(video, n_frames=230)
    save_detections_jsonl(sequence(), det)
    rows = []

    def observe(frame, text, *, y=24):
        if y == 24:
            rows.append([text, None])
        if y == 48:
            rows[-1][1] = text

    monkeypatch.setattr(overlay, "draw_hud", observe)
    args = ["analyze", str(video), "--detections", str(det)]
    plain, trial = tmp_path / "plain", tmp_path / "trial"
    baseline = CliRunner().invoke(app, [*args, "--patterns", "--out", str(plain)])
    assert baseline.exit_code == 0, baseline.output
    assert "Screen motion" not in baseline.output
    old = rows.copy()
    rows.clear()
    result = CliRunner().invoke(app, [*args, "--pattern-motion", "--out", str(trial)])
    assert result.exit_code == 0, result.output
    assert "Screen motion 1.93s to 5.73s  High right, low left" in result.output
    assert len(rows) == len(old) == 230
    for i, (headline, label) in enumerate(rows):
        assert headline == old[i][0]
        assert label == ("High right, low left" if 58 <= i <= 172 else old[i][1])
    for file in ("analysis.json", "patterns.json"):
        assert (plain / file).read_bytes() == (trial / file).read_bytes()
