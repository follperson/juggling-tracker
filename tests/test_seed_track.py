"""The inspector must stop rather than bridge absent or competing source evidence."""
import numpy as np
import pytest

from juggletrack.detect.seed_track import follow_seed
from juggletrack.types import Detection


def frame(xs):
    image = np.full((200, 300, 3), 245, np.uint8)
    yy, xx = np.ogrid[:200, :300]
    for x in xs:
        image[(xx-x)**2+(yy-100)**2 <= 12**2] = [80, 110, 85]
    return image


def seed():
    return Detection(frame_idx=0, t=0., x=100/300, y=.5, w=24/300, h=24/200)


def test_causal_tracking_stops_at_absence_never_reappears():
    frames = [(i, i/30, frame(xs)) for i, xs in enumerate(([100], [110], [], [130]))]
    rows = follow_seed(frames, seed())
    assert [r['status'] for r in rows] == ['seed', 'observed', 'abstained_no_pixel_component']
    assert rows[1]['center_px'] == pytest.approx([110, 100])
    assert 'center_px' not in rows[-1]


def test_competing_components_abstain_without_identity_choice():
    rows = follow_seed([(0, 0., frame([100])), (1, 1/30, frame([80, 120]))], seed())
    assert rows[-1]['status'] == 'abstained_ambiguous_components'
    assert 'center_px' not in rows[-1]


def test_gap_refuses_to_bridge_source_frames():
    with pytest.raises(ValueError, match='consecutive'):
        follow_seed([(0, 0., frame([100])), (2, .067, frame([120]))], seed())


def test_clock_gap_abstains_and_has_no_observed_center():
    rows = follow_seed([(0, 0., frame([100])), (1, .2, frame([110]))], seed())
    assert rows[-1]['status'] == 'abstained_clock_gap'
    assert 'center_px' not in rows[-1]


def test_large_repeated_clothing_patch_is_not_a_ball_observation():
    cloth = np.full((200, 300, 3), 245, np.uint8)
    cloth[60:140, 60:140] = [80, 110, 85]
    rows = follow_seed([(0, 0., frame([100])), (1, 1/30, cloth)], seed())
    assert rows[-1]['status'] == 'abstained_no_pixel_component'


def test_component_cut_by_search_boundary_is_not_reported():
    rows = follow_seed([(0, 0., frame([100])), (1, 1/30, frame([110])),
                        (2, 2/30, frame([140]))], seed())
    assert rows[-1]['status'] == 'abstained_no_pixel_component'


@pytest.mark.parametrize('field,value', [('x', float('nan')), ('y', -1.), ('w', 0.),
                                       ('h', 1.1), ('t', float('inf')), ('frame_idx', -1)])
def test_invalid_seed_is_rejected_before_reading_frames(field, value):
    bad = seed().model_copy(update={field: value})
    with pytest.raises(ValueError, match='seed requires'):
        follow_seed([], bad)


def test_atomic_publish_refuses_existing_or_concurrently_created_file(tmp_path, monkeypatch):
    from juggletrack.detect import seed_track

    out = tmp_path/'result.json'
    link = seed_track.os.link

    def competing_writer(source, destination):
        out.write_text('other complete report')
        link(source, destination)

    monkeypatch.setattr(seed_track.os, 'link', competing_writer)
    with pytest.raises(FileExistsError):
        seed_track.write_inspection(out, {'frames': []})
    assert out.read_text() == 'other complete report'
    assert list(tmp_path.iterdir()) == [out]


def test_serialization_failure_leaves_no_output_or_temporary_file(tmp_path):
    from juggletrack.detect.seed_track import write_inspection

    out = tmp_path/'result.json'
    with pytest.raises(TypeError):
        write_inspection(out, {'bad': object()})
    assert list(tmp_path.iterdir()) == []


def test_source_change_during_binding_is_rejected(tmp_path, monkeypatch):
    from juggletrack.detect.seed_track import inspect_seed_track
    from juggletrack.pipeline import source_binding

    video, detections = tmp_path/'video.mp4', tmp_path/'detections.jsonl'
    video.write_bytes(b'original source')
    detections.write_text('')

    def changed_source(*args, **kwargs):
        video.write_bytes(b'replaced during binding')
        return 'verified_detector_source'

    monkeypatch.setattr(source_binding, 'check_detector_source', changed_source)
    with pytest.raises(ValueError, match='source changed during detector binding'):
        inspect_seed_track(video, detections, seed_row=0)


def test_atomic_publish_produces_complete_json(tmp_path):
    import json
    from juggletrack.detect.seed_track import write_inspection

    out = tmp_path/'result.json'
    report = {'frames': [{'status': 'observed', 'center_px': [100., 200.]}]}
    write_inspection(out, report)
    assert json.loads(out.read_bytes()) == report
    assert list(tmp_path.iterdir()) == [out]


def test_source_change_during_decode_is_rejected(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from juggletrack.data import review
    from juggletrack.detect import seed_track
    from juggletrack.pipeline import source_binding
    from juggletrack.video import reader

    video, detections = tmp_path/'video.mp4', tmp_path/'detections.jsonl'
    video.write_bytes(b'original source')
    detections.write_text(seed().model_dump_json()+'\n')
    monkeypatch.setattr(source_binding, 'check_detector_source',
                        lambda *args, **kwargs: 'verified_detector_source')
    monkeypatch.setattr(review, '_source_frame_pts', lambda _: [0.])

    class ChangedReader:
        info = SimpleNamespace(width=300, height=200)

        def __init__(self, _):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            video.write_bytes(b'replaced during decoding')

        def frames(self):
            yield 0, 0., frame([100])

    monkeypatch.setattr(reader, 'VideoReader', ChangedReader)
    with pytest.raises(ValueError, match='source changed during inspection'):
        seed_track.inspect_seed_track(video, detections, seed_row=0)


def test_native_pixel_seed_selection_refuses_unobserved_or_ambiguous_identity():
    from juggletrack.detect.seed_track import _select_seed_row

    rows = [seed().model_copy(update={'frame_idx': 1}), seed(),
            seed().model_copy(update={'x': .8})]
    assert _select_seed_row(rows, 300, 200, (0, 100, 100)) == 1
    assert _select_seed_row(rows, 300, 200, (0, 240, 100)) == 2
    with pytest.raises(ValueError, match='no raw detector box'):
        _select_seed_row(rows, 300, 200, (0, 20, 20))
    with pytest.raises(ValueError, match='within the native'):
        _select_seed_row(rows, 300, 200, (0, 300, 150))
    with pytest.raises(ValueError, match='overlapping'):
        _select_seed_row(rows+[seed()], 300, 200, (0, 100, 100))
