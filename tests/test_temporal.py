import hashlib
import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.detect.temporal import temporal_frames, temporal_report


def image(x, width=192, height=144):
    frame = np.full((height, width, 3), 210, dtype=np.uint8)
    cv2.circle(frame, (30, 30), 4, (15, 15, 15), -1)  # static dark distraction
    cv2.circle(frame, (x, 96), 4, (15, 15, 15), -1)
    return frame


def test_observed_and_available_vfr_clocks_edges_and_static_rejection():
    clocks = np.cumsum([.02 + .003 * (i % 3) for i in range(25)])
    rows = list(temporal_frames((i, float(clocks[i]), image(30+5*i)) for i in range(25)))
    assert [r['frame'] for r in rows] == list(range(25))
    assert all(not r['candidates'] for r in rows[:5] + rows[-5:])
    assert all(r['available_t'] is None for r in rows[-5:])
    for i in range(5, 20):
        row = rows[i]
        assert row['observed_t'] == clocks[i]
        assert row['available_t'] == clocks[i+5]
        assert row['lookahead_delay_s'] == clocks[i+5] - clocks[i]
        assert len(row['candidates']) == 1
        c = row['candidates'][0]
        assert abs(c['x_px'] - (30+5*i)) < 1
        assert abs(c['y_px'] - 96) < 1


@pytest.mark.parametrize('length', [0, 1, 4, 5, 6, 9, 10, 11])
def test_short_clip_has_every_edge_frame_exactly_once(length):
    rows = list(temporal_frames((i, i/30, image(30+5*i)) for i in range(length)))
    assert [r['frame'] for r in rows] == list(range(length))
    assert all(not r['candidates'] for r in rows if r['status'].startswith('ABSTAIN'))


def test_cli_generated_source_binding_and_no_detector_advertisement(tmp_path, monkeypatch):
    video = tmp_path/'moving.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 30, (192, 144))
    assert writer.isOpened()
    for i in range(25):
        writer.write(image(30+5*i))
    writer.release()
    out = tmp_path/'review.json'
    args = ['balls', 'propose-temporal', str(video), '--out', str(out)]
    run = CliRunner().invoke(app, args)
    assert run.exit_code == 0, run.output
    result = json.loads(out.read_text())
    assert result['source']['sha256'] == hashlib.sha256(video.read_bytes()).hexdigest()
    assert result['source']['frames_decoded'] == 25
    assert result['candidate_count'] >= 15
    assert len(result['frames']) == 25
    for row in result['frames'][5:-5]:
        assert any(abs(c['x_px'] - (30+5*row['frame'])) < 2 for c in row['candidates'])
    assert 'confidence' not in out.read_text() and 'detector_receipt' not in out.read_text()
    saved = out.read_bytes()
    assert CliRunner().invoke(app, args).exit_code != 0
    assert out.read_bytes() == saved
    assert CliRunner().invoke(app, [*args[:-1], str(video)]).exit_code != 0
    assert temporal_report(video)['source']['sha256'] == result['source']['sha256']

    raced = tmp_path/'created-during-inference.json'

    def concurrent_writer(source):
        report = temporal_report(source)
        raced.write_text('concurrent writer')
        return report

    monkeypatch.setattr('juggletrack.detect.temporal.temporal_report', concurrent_writer)
    run = CliRunner().invoke(app, [*args[:-1], str(raced)])
    assert run.exit_code != 0
    assert raced.read_text() == 'concurrent writer'


def test_integer_resize_uses_actual_axis_ratios():
    # 191x143 resizes to 721x540: native x and y ratios differ.
    rows = list(temporal_frames((i, i/30, image(30+5*i, 191, 143)) for i in range(15)))
    c = rows[7]['candidates'][0]
    assert abs(c['x_px'] - 65) < .5
    assert abs(c['y_px'] - 96) < .5
    x, y, w, h = c['bbox_px']
    assert np.isclose(x/(191/721), round(x/(191/721)))
    assert np.isclose(y/(143/540), round(y/(143/540)))
    assert all(np.isfinite([x, y, w, h, c['x_px'], c['y_px']]))


def test_rejects_bad_source_clock_and_geometry():
    with pytest.raises(ValueError, match='clocks'):
        list(temporal_frames([(0, 0., image(30)), (1, float('nan'), image(35))]))
    with pytest.raises(ValueError, match='geometry'):
        list(temporal_frames([(0, 0., image(30)), (1, .1, image(35, 194))]))
