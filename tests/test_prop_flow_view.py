import hashlib
import json

import cv2
import numpy as np
import pytest

from juggletrack.data.prop_flow_view import write_prop_flow_view


@pytest.fixture
def scored_pair(tmp_path):
    frames = []
    rows = []
    for i in range(2):
        image = np.full((48, 64, 3), 36 + i * 10, np.uint8)
        ok, encoded = cv2.imencode(".png", image)
        assert ok
        raw = encoded.tobytes()
        path = tmp_path / f"frame_{i:08d}.png"
        path.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        frames.append(
            dict(
                frame_idx=i,
                source_pts_s=1 + i / 30,
                frame_png_sha256=digest,
                visibility="visible" if i == 0 else "absent",
            )
        )
        rows.append(
            dict(
                frame_idx=i,
                image=path.name,
                t=i / 30,
                source_pts_s=1 + i / 30,
                offset_s=i / 30,
                image_sha256=digest,
            )
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            dict(
                schema_version=1,
                source_sha256="a" * 64,
                width=64,
                height=48,
                frames=rows,
                clock="session_seconds_zero_at_first_source_pts",
                timestamp_mode="ffprobe_frame_pts_no_fallback",
                target_t=0,
                source_pts_offset_s=1,
            )
        )
    )
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    report = dict(
        kind="reviewed_prop_feature_flow",
        manifest_sha256=manifest_sha,
        source_sha256="a" * 64,
        focal_id="ball <script>alert(1)</script>",
        width=64,
        height=48,
        frames=frames,
        elapsed_s=1 / 30,
        target_minus_hand=None,
        classes={
            "target": dict(
                sampled=2,
                accepted=1,
                stationary_destinations={},
                flow_destinations={"unmarked": 1},
                features=[
                    dict(
                        start_px=[10, 12],
                        end_px=[14, 15],
                        status="accepted",
                        endpoint_label="unmarked",
                    ),
                    dict(
                        start_px=[13, 14],
                        end_px=None,
                        status="round_trip_rejected",
                        endpoint_label=None,
                    ),
                ],
            ),
            "hand": dict(
                sampled=1,
                accepted=0,
                stationary_destinations={},
                flow_destinations={},
                features=[
                    dict(
                        start_px=[20, 22], end_px=None, status="forward_failed", endpoint_label=None
                    )
                ],
            ),
        },
    )
    return manifest, report


def test_paired_source_and_destination_marks_absence_and_unmarked(scored_pair, tmp_path):
    manifest, report = scored_pair
    out = tmp_path / "flow.html"
    write_prop_flow_view(out, manifest, report)
    text = out.read_text()
    assert text.count("data:image/png;base64,") == 2
    assert "Source · frame 0" in text and "Destination · frame 1" in text
    assert 'data-label="false target point"' in text
    assert "destination reviewed absent" in text
    assert "endpoint on unmarked" in text
    assert "Too few endpoints landed on both reviewed regions" in text
    assert "Pixels checked against the gallery PNGs" in text
    assert "<script>alert(1)</script>" not in text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in text
    # Rejected source features remain visible, while destination circles only come from accepted rows.
    assert "round_trip_rejected" in text
    assert text.count("<line x1=") == 1


def test_changed_png_and_existing_output_are_rejected(scored_pair, tmp_path):
    manifest, report = scored_pair
    changed = manifest.parent / "frame_00000000.png"
    original = changed.read_bytes()
    changed.write_bytes(original + b"changed")
    with pytest.raises(ValueError, match="PNG"):
        write_prop_flow_view(tmp_path / "changed.html", manifest, report)
    changed.write_bytes(original)
    out = tmp_path / "exists.html"
    out.write_text("keep")
    with pytest.raises(FileExistsError):
        write_prop_flow_view(out, manifest, report)
    assert out.read_text() == "keep"


def test_joint_support_and_native_scale_are_rendered(scored_pair, tmp_path):
    manifest, report = scored_pair
    report["original_video_verified"] = True
    report["target_minus_hand"] = dict(dx_px=2.5, dy_px=-1.0, distance_px=2.6926)
    out = tmp_path / "supported.html"
    write_prop_flow_view(out, manifest, report)
    text = out.read_text()
    assert (
        "Target movement relative to the hand was 2.50 px horizontally and -1.00 px vertically"
        in text
    )
    assert "data-native" in text and "Native pixel scale" in text
    assert "Pixels checked against the original video" in text
    assert ".mark.is-hidden" in text and "display: none" in text
    assert 'cx="10.50" cy="12.50"' in text
