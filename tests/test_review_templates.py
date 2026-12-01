import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.review import export_source_review
from juggletrack.detect.review_templates import _features, _small, template_proposals


def prop(x):
    image = np.full((96, 128, 3), 50, dtype=np.uint8)
    cv2.circle(image, (x, 48), 12, (20, 100, 240), -1)
    cv2.ellipse(image, (x, 48), (12, 12), 30, 0, 180, (200, 200, 200), -1)
    return image


def test_motion_is_bracketed_and_uses_recorded_frame_clock():
    frames = [(0, .02, prop(40)), (1, .051, prop(64)), (2, .113, prop(88))]
    features = _features(_small(frames[1][2]))
    patch = features[9:16, 13:20].copy()
    points = list(template_proposals(frames, [patch], 12/96))
    assert points and all((d.frame_idx, d.t) == (1, .051) for d in points)
    assert abs(points[0].x * 128 - 64) < 4 and abs(points[0].y * 96 - 48) < 4
    frames[2] = (2, .113, prop(64))  # only the earlier neighbor shows a change
    assert not list(template_proposals(frames, [patch], 12/96))


def test_review_enrollment_and_cli_output_guard(tmp_path):
    video = tmp_path/"prop.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (128, 96))
    xs = [30, 46, 62, 78, 94]
    for x in xs:
        writer.write(prop(x))
    writer.release()
    gallery = tmp_path/"gallery"
    export_source_review(video, gallery, at=.07, before=.1, after=.1)
    manifest = gallery/"manifest.json"
    marked = json.loads(manifest.read_text())
    marked.update(kind="focal_flight_review", focal_id="moving", review_method="synthetic")
    for row in marked["frames"]:
        row.update(state="airborne", center={"x": xs[row["frame_idx"]]/128, "y": .5})
    review = tmp_path/"review.json"
    review.write_text(json.dumps(marked))
    out = tmp_path/"proposals.jsonl"
    args = ["balls", "propose-templates", str(video), "--gallery", str(manifest),
            "--review", str(review), "--radius-px", "12", "--out", str(out)]
    run = CliRunner().invoke(app, args)
    assert run.exit_code == 0, run.output
    saved = out.read_bytes()
    assert {json.loads(row)["frame_idx"] for row in saved.splitlines()} == {1, 2, 3}
    for row in marked["frames"]:
        row.update(state="held")
    review.write_text(json.dumps(marked))
    bad = CliRunner().invoke(app, args)
    assert bad.exit_code and "three definite airborne" in bad.output
    assert out.read_bytes() == saved
    assert CliRunner().invoke(app, [*args[:-1], str(video)]).exit_code


@pytest.mark.parametrize("xs", [[0, 0, 0], [16, 16, 16]])
def test_empty_or_static_target_produces_no_motion(xs):
    frames = [(i, i/30, prop(x)) for i, x in enumerate(xs)]
    bank = [_features(_small(prop(64)))[9:16, 13:20]]
    assert not list(template_proposals(frames, bank, 12/96))
