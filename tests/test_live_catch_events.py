import json
import shutil
import subprocess

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.sim import simulate_cascade
from juggletrack.types import Arc
from tests.helpers import cli_words, write_test_video


def test_catch_events_requires_an_output():
    result = CliRunner().invoke(app, ['live', '--catch-events'])
    assert result.exit_code == 2 and 'requires --out' in cli_words(result.output)


@pytest.mark.parametrize("matching", [[], ["--catch-matching", "shared"], ["--catch-matching", "carry"]])
def test_cli_records_exact_fit_and_confirmation_frame(tmp_path, matching):
    sim = simulate_cascade(n_throws=10, fps=30, seed=2)
    video = tmp_path / 'source.mp4'
    write_test_video(video, n_frames=max(d.frame_idx for d in sim.detections) + 1, fps=30)
    detections = tmp_path / 'detections.jsonl'
    detections.write_text(''.join(d.model_dump_json() + '\n' for d in sim.detections))
    command = ['live', str(video), '--detections', str(detections), '--no-display']
    command.extend(matching)
    outputs = []
    for name, flags in [('plain', []), ('observed', ['--catch-events'])]:
        directory = tmp_path / name
        result = CliRunner().invoke(app, [*command, *flags, '--out', str(directory)])
        assert result.exit_code == 0, result.output
        state = json.loads((directory / 'live_session.json').read_bytes())
        state.pop('last_analysis_ms')
        outputs.append(state)
    plain, observed = outputs
    assert plain['catch_matching'] == (matching[-1] if matching else 'flight')
    report = observed.pop('catch_events')
    assert observed == plain
    assert report['source_sha256'] == sha256_file(video)
    assert report['detections_sha256'] == sha256_file(detections)
    assert report['detector_source_binding'] == 'unbound'
    entries = report['confirmations']
    timing = report['confirmation_timing']
    assert timing['measured_feed_count'] == sum(e['phase'] == 'feed' for e in entries)
    assert timing['excluded_count'] == sum(e['phase'] == 'finalize' for e in entries)
    assert len(entries) == plain['catches_total'] > 0
    assert {e['phase'] for e in entries} == {'feed', 'finalize'}
    for row in entries:
        arc = Arc.model_validate(row['fit'])
        assert arc.x_at(row['estimated_event_t']) == pytest.approx(row['x'])
        assert row['clock_mode'] == 'file_pts'
        assert row['frame_idx'] / 30 == pytest.approx(row['state_t'], abs=1e-6)
        assert row['source_pts_s'] == pytest.approx(row['state_t'])
        assert row['source_session_t'] == pytest.approx(row['state_t'])


@pytest.mark.parametrize('flags', [['--catch-events'], [], ['--catch-matching', 'persistent']])
def test_catch_events_protects_replay_input(tmp_path, flags):
    out = tmp_path / 'report'
    out.mkdir()
    detections = out / 'live_session.json'
    detections.write_bytes(b'original')
    video = tmp_path / 'video.mp4'
    video.touch()
    result = CliRunner().invoke(app, ['live', str(video), '--detections', str(detections),
                                     '--out', str(out), *flags])
    assert result.exit_code == 2 and 'must not overwrite' in result.output
    assert detections.read_bytes() == b'original'


def test_nonzero_native_vfr_epoch_survives_live_ledger_and_gallery(tmp_path):
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        pytest.skip('native video PTS test requires ffmpeg and ffprobe')
    from juggletrack.data.review import _source_frame_pts

    sim = simulate_cascade(n_throws=10, fps=30, seed=2)
    original, video = tmp_path / 'original.mp4', tmp_path / 'vfr.mp4'
    write_test_video(original, n_frames=max(d.frame_idx for d in sim.detections) + 1,
                     fps=30, size=(80, 60))
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(original), '-vf',
                    r'settb=1/90000,setpts=180000+N*3000+mod(N\,2)*900',
                    '-fps_mode', 'vfr', '-enc_time_base', '1/90000', '-c:v', 'libx264',
                    '-video_track_timescale', '90000', str(video)], check=True)
    pts = _source_frame_pts(video)
    assert pts[0] == 2.
    assert pts[1] - pts[0] != pytest.approx(pts[2] - pts[1])
    detections = tmp_path / 'detections.jsonl'
    detections.write_text(''.join(d.model_copy(update={'t': pts[d.frame_idx] - pts[0]})
                                 .model_dump_json() + '\n' for d in sim.detections))
    out = tmp_path / 'ledger'
    result = CliRunner().invoke(app, ['live', str(video), '--detections', str(detections),
        '--no-display', '--catch-events', '--max-frames', '140', '--out', str(out)])
    assert result.exit_code == 0, result.output
    rows = json.loads((out / 'live_session.json').read_text())['catch_events']['confirmations']
    assert {r['phase'] for r in rows} == {'feed', 'finalize'}
    for row in rows:
        assert row['source_pts_mode'] == 'ffprobe_native_frame_pts'
        assert row['source_pts_s'] == pytest.approx(pts[row['frame_idx']])
        assert row['state_t'] == pytest.approx(pts[row['frame_idx']] - pts[0])
        assert row['source_session_t'] == pytest.approx(pts[row['frame_idx']] - pts[0])
    for phase in ('feed', 'finalize'):
        index = next(i + 1 for i, r in enumerate(rows) if r['phase'] == phase)
        result = CliRunner().invoke(app, ['live-catch-review', str(video),
            str(out / 'live_session.json'), '--catch-index', str(index), '--around', 'issue',
            '--before', '.08', '--after', '.08', '--out', str(tmp_path / phase)])
        assert result.exit_code == 0, result.output
        manifest = json.loads((tmp_path / phase / 'manifest.json').read_text())
        assert manifest['source_pts_offset_s'] == 2.
        assert manifest['confirmation']['frame_idx'] == rows[index - 1]['frame_idx']


def test_missing_native_pts_does_not_fabricate_a_source_clock(tmp_path, monkeypatch):
    from juggletrack.detect.fake import FakeDetector
    from juggletrack.pipeline.live import run_live

    sim = simulate_cascade(n_throws=10, fps=30, seed=2)
    video = tmp_path / 'source.mp4'
    write_test_video(video, n_frames=max(d.frame_idx for d in sim.detections) + 1, fps=30)
    def unavailable(_video):
        raise ValueError('ffprobe unavailable')
    monkeypatch.setattr('juggletrack.data.review._source_frame_pts', unavailable)
    rows = []
    observed, _ = run_live(str(video), FakeDetector(sim.detections), display=False,
                           catch_events=rows)
    plain, _ = run_live(str(video), FakeDetector(sim.detections), display=False)
    assert observed.catches_total == plain.catches_total == len(rows) > 0
    assert all(row['source_pts_s'] is None
               and row['source_pts_mode'] == 'unavailable_unverified' for row in rows)
