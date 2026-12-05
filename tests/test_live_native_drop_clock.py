"""Native source-clock receipts must survive rotated VFR files with a PTS epoch."""
import hashlib
import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.review import _source_frame_pts
from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline.drop_timeline import DropTimeline
from juggletrack.pipeline.live import run_live
from juggletrack.sim import simulate_cascade
from juggletrack.types import Arc
from tests.helpers import write_test_video


def test_actual_rotated_vfr_native_marks_and_issue_clock(tmp_path):
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        pytest.skip('native clock integration requires ffmpeg and ffprobe')
    sim = simulate_cascade(n_throws=10, drop_at_throw=7, fps=30, seed=2)
    count = max(d.frame_idx for d in sim.detections) + 1
    encoded = tmp_path / 'encoded.mp4'
    writer = cv2.VideoWriter(str(encoded), cv2.VideoWriter_fourcc(*'mp4v'), 30, (240, 400))
    by_frame = {}
    for detection in sim.detections:
        by_frame.setdefault(detection.frame_idx, []).append(detection)
    for frame_idx in range(count):
        image = np.zeros((240, 400, 3), np.uint8)
        for detection in by_frame.get(frame_idx, []):
            cv2.circle(image, (round(detection.x * 400), round(detection.y * 240)),
                       4, (0, 255, 255), -1)
        writer.write(cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE))
    writer.release()

    def ffmpeg(*args):
        subprocess.run(['ffmpeg', '-v', 'error', '-y', *map(str, args)], check=True,
                       capture_output=True)

    clock = tmp_path / 'clock.mp4'
    ffmpeg('-i', encoded, '-vf', 'settb=1/30000,setpts=60000+N*1000+floor(N/9)*50',
           '-fps_mode', 'vfr', '-enc_time_base', '1/30000', '-c:v', 'libx264',
           '-output_ts_offset', '2', clock)
    video = tmp_path / 'source.mp4'
    capabilities = subprocess.run(['ffmpeg', '-h', 'full'], capture_output=True, text=True,
                                  check=True).stdout
    if '-display_rotation' in capabilities:
        ffmpeg('-copyts', '-display_rotation', '90', '-i', clock, '-c', 'copy', video)
    else:
        ffmpeg('-copyts', '-i', clock, '-c', 'copy', '-metadata:s:v:0', 'rotate=90', video)
    pts = _source_frame_pts(video)
    assert pts[0] > 0
    assert len({round(b-a, 6) for a, b in zip(pts, pts[1:])}) > 1
    raw = tmp_path / 'detections.jsonl'
    raw.write_text(''.join(d.model_copy(update={'t': pts[d.frame_idx]-pts[0]}).model_dump_json()
                           + '\n' for d in sim.detections))

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    (tmp_path / 'analysis.json').write_text(json.dumps({'meta': dict(
        detector_binding_version=1, detector_source_sha256=digest(video),
        detector_detections_sha256=digest(raw), detector_detections_filename=raw.name)}))
    cli = CliRunner()
    timeline = tmp_path / 'timeline.json'
    result = cli.invoke(app, ['live', str(video), '--detections', str(raw), '--no-display',
                             '--drop-timeline', str(timeline), '--provisional-drops'])
    assert result.exit_code == 0, result.output
    data = json.loads(timeline.read_text())
    for row in data['provisional']['snapshots'] + data['confirmations']:
        assert row['source_pts_s'] == pytest.approx(pts[row['frame_idx']])
        assert row['state_t'] == pytest.approx(pts[row['frame_idx']]-pts[0])
    assert data['provisional']['snapshots'][-1]['phase'] == 'finalize'
    start = next(r for r in data['provisional']['transitions'] if r['action'] == 'start')
    fit = Arc(id=0, **start['candidate']['support'])
    marks = []
    for frame, balls in by_frame.items():
        t = pts[frame]-pts[0]
        if not fit.t_start <= t <= fit.t_end or frame > start['frame_idx']:
            continue
        d = min(balls, key=lambda d: (d.x-fit.x_at(t))**2 + (d.y-fit.y_at(t))**2)
        if (np.hypot((d.x-fit.x_at(t))*400, (d.y-fit.y_at(t))*240) < 5
                and 0 <= d.x < 1 and 0 <= d.y < 1):
            marks.append(dict(frame_idx=frame, x_px=d.x*400, y_px=d.y*240, radius_px=6))
    assert len(marks) >= 2
    review = tmp_path / 'review.json'
    review.write_text(json.dumps(dict(
        schema_version=1, source_sha256=digest(video), review_method='human', trials=[dict(
            id='loss', kind='loss', first_frame=0, last_frame=count-1,
            onset_first_frame=start['frame_idx'], onset_last_frame=start['frame_idx'],
            source_marks=[marks[0], marks[-1]])])))
    out = tmp_path / 'score.json'
    result = cli.invoke(app, ['drop-warning-eval', str(video), str(timeline), str(raw),
                             str(review), '--out', str(out)])
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    evidence = report['trials'][0]['provisional_source_evidence']
    assert (evidence['source_width_px'], evidence['source_height_px']) == (400, 240)
    assert evidence['starts'][0]['status'] == 'compatible'
    signal = report['trials'][0]['signals']['provisional_episode_starts']
    assert signal['timing_category'] == 'on_bracket'
    assert signal['first_issue']['source_pts_s'] == pytest.approx(pts[start['frame_idx']])


@pytest.mark.parametrize('probe', ['unavailable', 'mismatched', 'short'])
def test_drop_clock_never_substitutes_backend_pts_for_unverified_native(tmp_path, monkeypatch, probe):
    video = tmp_path / 'source.mp4'
    write_test_video(video, n_frames=6, fps=30)
    calls = []

    def native_pts(path):
        calls.append(path)
        if probe == 'unavailable':
            raise ValueError('not available')
        if probe == 'short':
            return [9., 9.+1/30]
        return [9.+i/20 for i in range(6)]

    monkeypatch.setattr('juggletrack.data.review._source_frame_pts', native_pts)
    timeline = DropTimeline(source=str(video), provisional=True)
    run_live(str(video), FakeDetector([]), display=False, drop_timeline=timeline, catch_events=[])
    assert calls == [video]
    rows = timeline.report['provisional']['snapshots']
    assert rows[-1]['clock_mode'] == 'file_native_pts_unverified'
    assert rows[-1]['source_pts_s'] is None
    if probe == 'unavailable':
        assert all(row['source_pts_s'] is None for row in rows)
