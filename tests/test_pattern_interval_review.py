import hashlib
import json
import re
import shutil
import subprocess

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.review import export_source_review
from tests.helpers import write_test_video
from tests.test_source_review import known_pts


@pytest.fixture()
def source(tmp_path, monkeypatch):
    video = tmp_path / 'raw.mp4'
    write_test_video(video, n_frames=6, fps=10, size=(80, 60))
    known_pts(monkeypatch, [5, 5.04, 5.09, 5.17, 5.21, 5.32])
    return video


def page_data(out):
    page = (out / 'index.html').read_text()
    match = re.search(r'<script id="page-data" type="application/json">(.*?)</script>', page, re.S)
    return page, json.loads(match[1])


def test_pattern_mode_cli_binds_native_frames_to_offline_page(source, tmp_path):
    out = tmp_path / 'pattern-review'
    args = ['source-review', str(source), '--frames', '2', '5',
            '--out', str(out), '--pattern-intervals']
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    manifest = json.loads((out / 'manifest.json').read_text())
    page, data = page_data(out)
    assert 'fetch(' not in page and 'https://' not in page
    assert not (out / 'prop-pixels.html').exists()
    assert str(source) not in page
    assert data['binding'] == {
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'clock': manifest['clock'], 'timestamp_mode': manifest['timestamp_mode'],
        'source_pts_offset_s': 5.0, 'frame_index': manifest['frame_index'],
        'width': 80, 'height': 60, 'first_frame_idx': 2, 'last_frame_idx': 5,
        'native_frames_sha256': hashlib.sha256(
            json.dumps(data['frames'], separators=(',', ':')).encode()).hexdigest(),
    }
    for row, original in zip(data['frames'], manifest['frames'], strict=True):
        assert row == {key: value for key, value in original.items() if key != 'offset_s'}
        assert row['image_sha256'] == hashlib.sha256((out / row['image']).read_bytes()).hexdigest()
    assert [row['frame_idx'] for row in data['frames']] == [2, 3, 4, 5]
    assert [row['source_pts_s'] for row in data['frames']] == pytest.approx([5.09, 5.17, 5.21, 5.32])
    assert [row['t'] for row in data['frames']] == pytest.approx([.09, .17, .21, .32])

    default = tmp_path / 'default-review'
    export_source_review(source, default, frames=(2, 5))
    assert (default / 'prop-pixels.html').exists()
    assert (default / 'manifest.json').read_bytes() == (out / 'manifest.json').read_bytes()
    out_t = tmp_path / 'time-window'
    export_source_review(source, out_t, at=.17, before=.08, after=.15, pattern_intervals=True)
    assert page_data(out_t)[1] == data
    shortened = tmp_path / 'shortened'
    export_source_review(source, shortened, frames=(2, 4), pattern_intervals=True)
    assert page_data(shortened)[1]['binding']['native_frames_sha256'] != (
        data['binding']['native_frames_sha256'])


def test_pattern_mode_refuses_seed_and_out_of_range_extras(source, tmp_path):
    out = tmp_path / 'rejected'
    result = CliRunner().invoke(app, [
        'source-review', str(source), '--frames', '2', '4', '--out', str(out),
        '--pattern-intervals', '--seed-track', str(tmp_path / 'seed.json'),
    ])
    assert result.exit_code != 0
    assert '--pattern-intervals' in re.sub(r'\x1b\[[0-9;]*m', '', result.output)
    assert not out.exists()
    with pytest.raises(ValueError, match='consecutive source frames'):
        export_source_review(source, out, frames=(2, 4), include_frames=(0,), pattern_intervals=True)
    assert not out.exists()


def test_portable_pattern_review_rejects_invalid_or_stale_intervals(source, tmp_path, monkeypatch):
    node = shutil.which('node')
    if not node:
        pytest.skip('JavaScript import validation requires node')
    out = tmp_path / 'validation'
    export_source_review(source, out, frames=(1, 5), pattern_intervals=True)
    page, data = page_data(out)
    helpers = page[page.index('const {first_frame_idx'):page.index('const $ = ')]
    script = f'const {{binding, frames}} = {json.dumps(data)};\n' + helpers + '''
const check = (condition, message) => {if (!condition) throw Error(message);};
const pattern = {kind:'pattern', family:'<b> 3-ball cascade </b>',
  first:endpoint(frames[0]), last:endpoint(frames[1])};
const pause = {kind:'pause', family:null,
  first:endpoint(frames[2]), last:endpoint(frames[2])};
const uncertain = {kind:'uncertain', family:null,
  first:endpoint(frames.at(-1)), last:endpoint(frames.at(-1))};
const report = {...reportHeader, intervals:[uncertain, pattern, pause]};
const saved = JSON.stringify(report);
const validated = validateReport(JSON.parse(saved));
check(JSON.stringify(validated) === JSON.stringify([pattern, pause, uncertain]), 'changed intervals');
check(validated[2].last.t === frames.at(-1).t, 'inferred a later endpoint');
check(validateReport({...reportHeader, intervals:[]}).length === 0, 'empty review refused');
const invalid = [
  review => review.intervals.push(pattern),
  review => review.intervals[0].first = pattern.last,
  review => review.intervals[0].last = pattern.last,
  review => review.intervals[0].last.frame_idx = lastIndex + 1,
  review => review.intervals[0].first.source_pts_s += .001,
  review => review.intervals[0].first.t = String(review.intervals[0].first.t),
  review => review.intervals[0].duration_s = 1,
  review => review.intervals[0].last.estimated_end_s = 1,
  review => delete review.intervals[0].first,
  review => review.intervals[0].family = '',
  review => review.intervals[1].family = '  ',
  review => review.intervals[1].kind = 'unreviewed',
  review => review.intervals[1] = null,
  review => review.intervals = {},
  review => review.unreviewed_ranges = [],
  ...Object.keys(reportHeader).map(key => review => delete review[key]),
  ...Object.keys(reportHeader).map(key => review => review[key] = 'different'),
];
for (const mutate of invalid) {
  const bad = JSON.parse(saved);
  mutate(bad);
  let refused = false;
  try { validateReport(bad); } catch { refused = true; }
  check(refused, 'accepted a malformed review: ' + mutate.toString());
  check(JSON.stringify(report) === saved, 'mutated the original review');
}
'''
    monkeypatch.undo()
    result = subprocess.run([node, '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
