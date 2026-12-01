"""Diagnostic invariance and abstention, independent of event extraction."""

import pytest
from juggletrack.eval.wrist_attachment import WristBallSample, wrist_attachment


def samples(ball_delta=0, confidence=0.9, scale=1):
    return [
        WristBallSample(
            t=i / 30,
            ball=((20 + i * 5 + ball_delta * i) * scale, 20 * scale),
            wrist=((20 + i * 5) * scale, 24 * scale),
            elbow=((20 + i * 5) * scale, 64 * scale),
            wrist_confidence=confidence,
            elbow_confidence=0.9,
        )
        for i in range(4)
    ]


def test_attached_motion_is_scale_invariant():
    for scale in [1, 3]:
        r = wrist_attachment(samples(scale=scale), 576 * scale)
        assert r["state"] == "attached_evidence"
        assert r["relative_rms_forearms"] == pytest.approx(0)


def test_relative_motion_and_missing_pose_do_not_mean_same_thing():
    assert wrist_attachment(samples(ball_delta=30), 576)["state"] == "flight_evidence"
    assert wrist_attachment(samples(confidence=0.49), 576)["state"] == "unknown"
    assert wrist_attachment(samples()[:2], 576)["state"] == "unknown"


def test_gap_duplicate_clock_and_nonfinite_abstain():
    s = samples()
    assert wrist_attachment([s[0], s[0], s[1]], 576)["state"] == "unknown"
    s[3] = WristBallSample(0.5, s[3].ball, s[3].wrist, s[3].elbow, 0.9, 0.9)
    assert wrist_attachment(s, 576)["state"] == "unknown"
    with pytest.raises(ValueError):
        wrist_attachment(samples(), 0)
