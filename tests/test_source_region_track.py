"""Human source rectangles initialize existing pixel inspection without detections."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from juggletrack.detect.seed_track import inspect_seed_track
from tests.test_seed_track import frame


def fixture(tmp_path, monkeypatch, *, decoded=None, on_close=None):
    from juggletrack.data import review
    from juggletrack.video import reader

    video = tmp_path / 'source.mp4'
    video.write_bytes(b'original source bytes')
    region = tmp_path / 'region.json'
    data = dict(schema_version=1, kind='source_track_seed_region',
                source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                width=300, height=200, frame_idx=1, source_pts_s=4.29,
                source_pts_offset_s=4.25, box_px=[88, 88, 112, 112])
    region.write_text(json.dumps(data))
    monkeypatch.setattr(review, '_source_frame_pts', lambda _: [4.25, 4.29, 4.34, 4.38])

    class Reader:
        info = SimpleNamespace(width=300, height=200)

        def __init__(self, _):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            if on_close:
                on_close(video, region)

        def frames(self):
            if decoded is not None:
                yield from decoded
            else:
                for i, x in enumerate([90, 100, 110, 120]):
                    yield i, -999., frame([x])  # only ffprobe source PTS is trusted

    monkeypatch.setattr(reader, 'VideoReader', Reader)
    return video, region, data


def rewrite(region, data, **updates):
    data.update(updates)
    region.write_text(json.dumps(data))


def test_source_region_without_detector_native_pixels_and_exact_byte_hash(tmp_path, monkeypatch):
    video, region, _ = fixture(tmp_path, monkeypatch)
    payload = region.read_bytes()
    report = inspect_seed_track(video, region=region, max_frames=3)
    assert report['seed_origin'] == 'source_region'
    assert report['seed_region_sha256'] == hashlib.sha256(payload).hexdigest()
    assert report['seed_box_px'] == [88, 88, 112, 112]
    assert report['source_pts_offset_s'] == 4.25
    assert report['seed'] == pytest.approx(dict(frame_idx=1, t=.04,
                                               x=100/300, y=.5, w=24/300, h=24/200))
    assert not {'detections_sha256', 'seed_row', 'confidence'} & report.keys()
    assert 'confidence' not in report['seed']
    assert [row['status'] for row in report['frames']] == ['seed', 'observed', 'observed']
    assert report['frames'][0]['frame_rgb_sha256'] == hashlib.sha256(
        frame([100])[:, :, ::-1].tobytes()).hexdigest()
    assert [row['t'] for row in report['frames']] == pytest.approx([.04, .09, .13])
    assert report['frames'][1]['center_px'] == pytest.approx([110., 100.])


def test_region_cli_writes_a_track_and_preserves_existing_output(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from juggletrack.cli import app

    video, region, _ = fixture(tmp_path, monkeypatch)
    out = tmp_path / 'track.json'
    args = ['inspect-seed-track', str(video), '--seed-region', str(region),
            '--max-frames', '2', '--out', str(out)]
    runner = CliRunner()
    assert runner.invoke(app, [*args, '--seed-row', '0']).exit_code == 2
    assert not out.exists()
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    original = out.read_bytes()
    report = json.loads(original)
    assert report['seed_origin'] == 'source_region'
    assert report['method'] == 'fixed_seed_lab_components_causal_velocity_v2_edge_abstention'
    assert [f['status'] for f in report['frames']] == ['seed', 'observed']
    assert runner.invoke(app, args).exit_code == 2
    assert out.read_bytes() == original

    adaptive = tmp_path / 'adaptive.json'
    result = runner.invoke(app, [*args[:-1], str(adaptive), '--adapt-area'])
    assert result.exit_code == 0, result.output
    assert json.loads(adaptive.read_bytes())['method'] == 'fixed_seed_lab_components_causal_velocity_v3_bounded_area_history'


@pytest.mark.parametrize('kwargs', [dict(seed_row=0), dict(at_pixel=(1, 100, 100)),
                                   dict(detections='anything')])
def test_region_mutually_exclusive_with_detector_inputs(tmp_path, kwargs):
    with pytest.raises(ValueError, match='mutually exclusive'):
        inspect_seed_track(tmp_path/'missing.mp4', region=tmp_path/'missing.json', **kwargs)


@pytest.mark.parametrize('payload', [b'\xff', b'{', b'[]', b'{}',
    b'{"width":300,"width":300}', b'{"x":NaN}', b'{"x":Infinity}'])
def test_strict_region_json_bytes_rejected(tmp_path, monkeypatch, payload):
    video, region, _ = fixture(tmp_path, monkeypatch)
    region.write_bytes(payload)
    with pytest.raises(ValueError):
        inspect_seed_track(video, region=region)


@pytest.mark.parametrize('updates', [
    dict(schema_version=True), dict(schema_version=2), dict(kind='detector'),
    dict(source_sha256='f'*64), dict(width=True), dict(width=301), dict(height=201),
    dict(frame_idx=True), dict(frame_idx=-1), dict(frame_idx=9), dict(frame_idx=1.0),
    dict(source_pts_s=4.290002), dict(source_pts_offset_s=4.250002),
    dict(source_pts_s=True), dict(source_pts_s=float('nan')),
    dict(source_pts_s=10**400), dict(extra='field'),
    dict(box_px=[88., 88, 112, 112]), dict(box_px=[True, 88, 112, 112]),
    dict(box_px=[-1, 88, 112, 112]), dict(box_px=[88, 88, 301, 112]),
    dict(box_px=[88, 88, 95, 112]), dict(box_px=[88, 88, 112, 95]),
    dict(box_px=[112, 88, 88, 112]), dict(box_px=[88, 88, 112]),
])
def test_reject_wrong_binding_types_clock_and_half_open_bounds(tmp_path, monkeypatch, updates):
    video, region, data = fixture(tmp_path, monkeypatch)
    rewrite(region, data, **updates)
    with pytest.raises(ValueError):
        inspect_seed_track(video, region=region, max_frames=1)


def test_native_pts_tolerance_and_boundary_box(tmp_path, monkeypatch):
    video, region, data = fixture(tmp_path, monkeypatch)
    rewrite(region, data, box_px=[292, 192, 300, 200],
            source_pts_s=4.2900005, source_pts_offset_s=4.2500005)
    report = inspect_seed_track(video, region=region, max_frames=1)
    assert report['seed_box_px'] == [292, 192, 300, 200]
    assert report['frames'][0]['center_px'] == pytest.approx([296, 196])


@pytest.mark.parametrize('which', ['source', 'region'])
def test_mutation_during_decode_refuses_complete_report(tmp_path, monkeypatch, which):
    def mutate(video, region):
        (video if which == 'source' else region).write_bytes(b'changed')
    video, region, _ = fixture(tmp_path, monkeypatch, on_close=mutate)
    with pytest.raises(ValueError, match='changed during inspection'):
        inspect_seed_track(video, region=region, max_frames=1)


def test_seed_never_decodes_refuses_report(tmp_path, monkeypatch):
    video, region, _ = fixture(tmp_path, monkeypatch, decoded=[(0, 0., frame([100]))])
    with pytest.raises(ValueError, match='seed frame unavailable'):
        inspect_seed_track(video, region=region)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['region.json', 'source.mp4']


def test_native_dimensions_checked_against_decoded_pixels(tmp_path, monkeypatch):
    video, region, _ = fixture(tmp_path, monkeypatch, decoded=[(1, 0., frame([100])[:199])])
    with pytest.raises(ValueError, match='decoded pixels'):
        inspect_seed_track(video, region=region)


def test_actual_source_pts_and_decoder_integration(tmp_path):
    from juggletrack.data.review import _source_frame_pts
    from tests.helpers import write_test_video

    video = tmp_path/'native.mp4'
    write_test_video(video, n_frames=3, fps=25., size=(300, 200))
    pts = _source_frame_pts(video)
    region = tmp_path/'seed.json'
    region.write_text(json.dumps(dict(schema_version=1, kind='source_track_seed_region',
        source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(), width=300, height=200,
        frame_idx=1, source_pts_s=pts[1], source_pts_offset_s=pts[0],
        box_px=[88, 88, 112, 112])))
    report = inspect_seed_track(video, region=region, max_frames=1)
    assert report['seed']['t'] == pytest.approx(pts[1]-pts[0])
    assert report['frames'][0]['status'] == 'seed'
    assert len(report['frames'][0]['frame_rgb_sha256']) == 64


def test_eight_pixel_region_survives_normalization_on_real_196_wide_source(tmp_path):
    from juggletrack.data.review import _source_frame_pts
    from tests.helpers import write_test_video

    # IEEE-754 division/multiplication lands one ULP below the allowed minimum.
    assert (8/196)*196 < 8
    video = tmp_path/'196-wide.mp4'
    write_test_video(video, n_frames=2, fps=25., size=(196, 196))
    pts = _source_frame_pts(video)
    region = tmp_path/'eight-pixel-region.json'
    region.write_text(json.dumps(dict(schema_version=1, kind='source_track_seed_region',
        source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(), width=196, height=196,
        frame_idx=1, source_pts_s=pts[1], source_pts_offset_s=pts[0],
        box_px=[88, 88, 96, 96])))
    report = inspect_seed_track(video, region=region, max_frames=1)
    assert report['seed_box_px'] == [88, 88, 96, 96]
    assert report['frames'][0]['status'] == 'seed'
    assert report['frames'][0]['center_px'] == pytest.approx([92., 92.])
    assert len(report['frames'][0]['frame_rgb_sha256']) == 64


def test_region_validation_error_names_the_source_artifact(tmp_path, monkeypatch):
    video, region, _ = fixture(tmp_path, monkeypatch)
    region.write_text('{}')
    with pytest.raises(ValueError) as exc:
        inspect_seed_track(video, region=region)
    assert str(region) in str(exc.value)
