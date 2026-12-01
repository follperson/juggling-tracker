import copy
import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.prefix_gallery import export_prefix_review
from juggletrack.pipeline.prefix_review import PrefixReview, apply_prefix_review
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.video.reader import VideoReader
from tests.helpers import write_test_video
from tests.test_source_review import known_pts


@pytest.fixture
def case(tmp_path):
    video, report = tmp_path/'raw.mp4', tmp_path/'report.json'
    write_test_video(video, n_frames=6, fps=10, size=(80, 60))
    hashes = dict(video=sha256_file(video), primary='b'*64, proposals='c'*64)
    row = dict(source='supplemental_prefix', fit={'t_start': 0.}, evidence={},
               estimated_event_t=.1, issued_t=.5, issued_frame=5, phase='feed')
    raw = dict(confirmations=[row])
    data = apply_prefix_review(raw, hashes)
    data['inputs'] = dict(source_sha256=hashes['video'], frames=6, first_source_pts_s=0.,
                          primary={'detections_sha256': hashes['primary']},
                          proposals={'detections_sha256': hashes['proposals']})
    report.write_text(json.dumps(data))
    return video, report, data, raw, hashes


def test_native_consecutive_context_separate_issue_and_decision_roundtrip(case, tmp_path, monkeypatch):
    video, report, data, raw, hashes = case
    known_pts(monkeypatch, [0, .04, .1, .18, .31, .5])
    out = tmp_path/'review'
    result = export_prefix_review(video, report, out, before=.07, after=.09)
    entry = result['candidates'][0]
    assert entry['context_frames'] == [1, 3]
    assert [r['frame_idx'] for r in entry['frames']] == [1, 2, 3, 5]
    assert entry['candidate']['issued_t'] == .5
    assert result['review']['decisions'][0]['outcome'] == 'unreviewed'
    with VideoReader(video) as reader:
        source = list(reader.frames())[2][2]
    assert np.array_equal(source, cv2.imread(str(out/'candidate-001/frame_00000002.png')))
    review = copy.deepcopy(result['review'])
    review['review_method'] = 'human'
    review['decisions'][0]['outcome'] = 'retained'
    assert apply_prefix_review(raw, hashes, PrefixReview.model_validate(review))['catches_total'] == 1
    page = (out/'index.html').read_text()
    assert 'Save decisions JSON' in page and 'isolated issue frame outside context' in page
    assert data['prefix_review'] == result['review']


@pytest.mark.parametrize('fault', ['source', 'id', 'candidate', 'duplicate', 'missing', 'outcome',
                                  'method', 'clock', 'frame', 'contact'])
def test_reject_inconsistent_inputs(case, tmp_path, fault):
    video, report, data, _, _ = case
    if fault == 'source':
        data['inputs']['source_sha256'] = 'd'*64
    elif fault == 'id':
        data['prefix_review']['input_id'] = 'e'*64
    elif fault == 'candidate':
        data['prefix_candidates'][0]['fit']['t_start'] = .05
    elif fault == 'duplicate':
        data['prefix_review']['decisions'] *= 2
    elif fault == 'missing':
        data['prefix_review']['decisions'] = []
    elif fault == 'outcome':
        data['prefix_review']['decisions'][0]['outcome'] = 'yes'
    elif fault == 'method':
        data['prefix_review']['decisions'][0]['outcome'] = 'retained'
        data['prefix_candidates'][0]['review_outcome'] = 'retained'
    elif fault == 'clock':
        data['inputs']['first_source_pts_s'] = 3
    elif fault == 'frame':
        data['prefix_candidates'][0]['issued_frame'] = 4
    else:
        data['prefix_candidates'][0]['estimated_event_t'] = float('nan')
    report.write_text(json.dumps(data))
    original = report.read_bytes()
    with pytest.raises(ValueError):
        export_prefix_review(video, report, tmp_path/'bad')
    assert not (tmp_path/'bad').exists()
    assert report.read_bytes() == original


def test_cli_and_input_protection(case, tmp_path):
    video, report, _, _, _ = case
    runner = CliRunner()
    args = ['prefix-review', str(video), str(report), '--before', '.1', '--after', '.1']
    result = runner.invoke(app, [*args, '--out', str(tmp_path/'review')])
    assert result.exit_code == 0, result.output
    assert '1 prefix candidates' in result.output
    original = report.read_bytes()
    assert runner.invoke(app, [*args, '--out', str(report)]).exit_code == 2
    assert report.read_bytes() == original
    assert runner.invoke(app, [*args, '--out', str(tmp_path/'review')]).exit_code == 2
    result = runner.invoke(app, [*args, '--out', str(tmp_path/'small'), '--max-frames', '1'])
    assert result.exit_code == 2 and not (tmp_path/'small').exists()


def test_browser_load_validation_rejects_wrong_partial_and_duplicate_reviews(case, tmp_path):
    if not shutil.which('node'):
        pytest.skip('node unavailable')
    video, report, _, _, _ = case
    result = export_prefix_review(video, report, tmp_path/'review')
    page = (tmp_path/'review/index.html').read_text()
    function = page.split('function validated(v){', 1)[1].split("\n$('save')", 1)[0]
    script = 'const data='+json.dumps(result)+';const allowed=["unreviewed","retained","unretained","uncertain"];\nfunction validated(v){'+function
    script += '''
validated(data.review);
for(const change of [v=>v.input_id='a'.repeat(64),v=>v.decisions=[],
v=>v.decisions.push(v.decisions[0]),v=>v.decisions[0].outcome='retained',
v=>v.decisions[0].outcome='yes']) {
const v=structuredClone(data.review);change(v);let rejected=false;
try{validated(v)}catch(e){rejected=true}if(!rejected)throw Error('accepted invalid review');}
const v=structuredClone(data.review);v.review_method='human';v.decisions[0].outcome='uncertain';validated(v);
'''
    subprocess.run(['node', '-e', script], check=True, capture_output=True, text=True)
