import json

import pytest

from juggletrack.eval.assisted_edits import detection_edits


def _row(frame_idx=0, x=0.2, **extra):
    return dict(frame_idx=frame_idx, t=float(frame_idx), x=x, y=0.3, **extra)


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_detects_change_add_delete_and_order(tmp_path):
    parent, edited = tmp_path / "parent.jsonl", tmp_path / "edited.jsonl"
    _write(parent, [_row(0), _row(1), _row(1, x=0.4)])
    _write(edited, [_row(0, x=0.25), _row(1, x=0.4), _row(2)])
    changes = detection_edits(parent.read_bytes(), edited.read_bytes(), [0.0, 1.0, 2.0])
    assert [c["frame_idx"] for c in changes] == [0, 1, 2]
    assert changes[0]["before"][0]["x"] == 0.2
    assert changes[0]["after"][0]["x"] == 0.25
    assert len(changes[1]["before"]) == 2
    assert len(changes[1]["after"]) == 1
    assert changes[2]["before"] == [] and len(changes[2]["after"]) == 1


def test_order_is_significant_and_noop_rejected(tmp_path):
    parent, edited = tmp_path / "p", tmp_path / "e"
    rows = [_row(0), _row(0, x=0.4)]
    _write(parent, rows)
    _write(edited, list(reversed(rows)))
    change = detection_edits(parent.read_bytes(), edited.read_bytes(), [0.0])[0]
    assert change["after"][0]["x"] == 0.4
    assert change["order_only"] is True
    _write(edited, [rows[0], rows[0]])
    assert detection_edits(parent.read_bytes(), edited.read_bytes(), [0.0])[0]["order_only"] is False
    _write(edited, rows)
    with pytest.raises(ValueError, match="no changes"):
        detection_edits(parent.read_bytes(), edited.read_bytes(), [0.0])


@pytest.mark.parametrize("payload, message", [
    ('{"frame_idx":0,"frame_idx":0,"t":0,"x":0.2,"y":0.3}', "duplicate"),
    ('{"frame_idx":0,"t":NaN,"x":0.2,"y":0.3}', "nonfinite"),
    ('{"frame_idx":0,"t":0,"x":1.1,"y":0.3}', "position"),
    ('{"frame_idx":2,"t":0,"x":0.2,"y":0.3}', "outside"),
    ('{"frame_idx":0,"t":0.002,"x":0.2,"y":0.3}', "1 ms"),
    ('{"frame_idx":0,"t":0,"x":0.2,"y":0.3,"other":1}', "unknown"),
    ('{"frame_idx":0.0,"t":0,"x":0.2,"y":0.3}', "integer"),
])
def test_rejects_invalid_rows(tmp_path, payload, message):
    parent, edited = tmp_path / "p", tmp_path / "e"
    _write(parent, [_row()])
    edited.write_text(payload + "\n")
    with pytest.raises(ValueError, match=message):
        detection_edits(parent.read_bytes(), edited.read_bytes(), [0.0])


def test_requires_valid_pts(tmp_path):
    parent, edited = tmp_path / "p", tmp_path / "e"
    _write(parent, [_row()])
    _write(edited, [_row(0, x=0.5)])
    with pytest.raises(ValueError, match="pts"):
        detection_edits(parent.read_bytes(), edited.read_bytes(), [0.0, 0.0])


def test_center_position_is_valid_when_box_reaches_past_edge(tmp_path):
    parent, edited = tmp_path / "p", tmp_path / "e"
    _write(parent, [_row()])
    _write(edited, [_row(x=0.9, w=0.4)])
    assert detection_edits(parent.read_bytes(), edited.read_bytes(), [0.0])[0]["after"][0]["x"] == 0.9
