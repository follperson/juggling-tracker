import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.data.review import _source_frame_pts
from juggletrack.eval.reception_benchmark import reception_benchmark
from tests.helpers import write_test_video


def study(tmp_path):
    video = tmp_path/'raw.mp4'
    write_test_video(video, n_frames=6, fps=10, size=(80, 60))
    pts = _source_frame_pts(video)
    frames = [dict(frame_idx=i, t=t-pts[0], source_pts_s=t,
                   offset_s=t-pts[0], image=f'{i}.png') for i, t in enumerate(pts)]
    common = dict(schema_version=1, source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                  width=80, height=60, clock='session_seconds_zero_at_first_source_pts',
                  timestamp_mode='ffprobe_frame_pts_no_fallback', source_pts_offset_s=pts[0],
                  target_t=0., frames=frames)
    (tmp_path/'manifest.json').write_text(json.dumps(common))
    review = dict(common, schema_version=2, receiving_hand='screen_left',
                  kind='focal_flight_review', focal_id='ball', review_method='human', frames=[
        dict(f, state='airborne' if i == 0 else 'held' if i < 3 else 'falling',
             center=dict(x=.4, y=.2+i*.1),
             palm=dict(state='visible', center=dict(x=.4, y=.3+min(i, 2)*.1)))
        for i, f in enumerate(frames)])
    (tmp_path/'review.json').write_text(json.dumps(review))
    path = tmp_path/'study.json'
    path.write_text(json.dumps(dict(schema_version=1, cases=[dict(video='raw.mp4',
        manifest='manifest.json', review='review.json', session='session-one', split='holdout',
        ball_error_px=0., palm_error_px=0.)])))
    return path


def alter(path, name, mutate):
    file = path.parent/name
    obj = json.loads(file.read_text())
    mutate(obj)
    file.write_text(json.dumps(obj))


def test_real_source_fixed_cues_targets_and_cli_no_clobber(tmp_path):
    path = study(tmp_path)
    report = reception_benchmark(path)
    summary = report['by_split']['holdout']
    assert summary['baseline_ball_down']['held']['flagged'] == 2
    assert summary['downward_separating']['held']['flagged'] == 0
    assert summary['downward_separating']['falling']['flagged'] == 2
    assert summary['downward_separating']['held']['targets'] == 2
    assert report['cases'][0]['frames'][1]['anchor_frame'] == 0  # airborne history
    assert report['cases'][0]['frames'][0]['target'] is False
    assert len(report['cases'][0]['frames'][0]['review_sha256']) == 64
    out = tmp_path/'out.json'
    args = ['reception-benchmark', str(path), '--out', str(out)]
    assert CliRunner().invoke(app, args).exit_code == 0
    before = out.read_bytes()
    assert CliRunner().invoke(app, args).exit_code != 0
    assert out.read_bytes() == before
    assert CliRunner().invoke(app, args[:-1]+[str(path)]).exit_code != 0


def test_uncertain_guessed_center_excluded_and_breaks_history(tmp_path):
    path = study(tmp_path)
    alter(path, 'review.json', lambda r: r['frames'][2].update(state='uncertain'))
    rows = reception_benchmark(path)['cases'][0]['frames']
    assert rows[2]['status'] == 'missing_ball'
    assert rows[2]['baseline_ball_down'] is None
    assert rows[3]['ball_only_status'] == 'insufficient_history'
    assert rows[3]['status'] == 'insufficient_history'
    assert rows[4]['anchor_frame'] == 3


@pytest.mark.parametrize('mode', ['bound', 'palm', 'hand'])
def test_missing_positions_bounds_and_unbound_hand_abstain(tmp_path, mode):
    path = study(tmp_path)
    if mode == 'bound':
        alter(path, 'study.json', lambda s: s['cases'][0].pop('palm_error_px'))
    elif mode == 'hand':
        alter(path, 'review.json', lambda r: r.update(receiving_hand='unknown'))
    else:
        alter(path, 'review.json', lambda r: r['frames'][2].update(
            palm=dict(state='occluded', center=None)))
    result = reception_benchmark(path)
    assert result['by_split']['holdout']['ball_only_down']['held']['assessed'] == 2
    assert result['by_split']['holdout']['ball_only_down']['held']['flagged'] == 2
    if mode == 'palm':
        assert result['cases'][0]['frames'][3]['status'] == 'insufficient_history'
    else:
        assert result['by_split']['holdout']['baseline_ball_down']['held']['assessed'] == 0


@pytest.mark.parametrize('field,value', [('source_sha256', 'a'*64), ('width', 81),
                                         ('source_pts_offset_s', 1.)])
def test_source_binding_rejected(tmp_path, field, value):
    path = study(tmp_path)
    for file in ('review.json', 'manifest.json'):
        alter(path, file, lambda r: r.update({field: value}))
    with pytest.raises(ValueError):
        reception_benchmark(path)


@pytest.mark.parametrize('change,message', [({}, 'exact duplicate reviewed input'),
    ({'split': 'development'}, 'source recording'),
    ({'video': 'other.mp4', 'manifest': 'other-manifest.json', 'review': 'other-review.json',
      'split': 'development'}, 'session group')])
def test_overlap_and_source_session_leakage_rejected(tmp_path, change, message):
    path = study(tmp_path)
    if 'video' in change:
        # A distinct source byte digest with the same readable source clock.
        (tmp_path/'other.mp4').write_bytes((tmp_path/'raw.mp4').read_bytes()+b'new-recording')
        digest = hashlib.sha256((tmp_path/'other.mp4').read_bytes()).hexdigest()
        for kind in ('manifest', 'review'):
            doc = json.loads((tmp_path/f'{kind}.json').read_text())
            doc['source_sha256'] = digest
            (tmp_path/f'other-{kind}.json').write_text(json.dumps(doc))
    alter(path, 'study.json', lambda s: s['cases'].append(dict(s['cases'][0], **change)))
    with pytest.raises(ValueError, match=message):
        reception_benchmark(path)


def test_synthetic_and_invalid_bound_rejected_cleanly(tmp_path):
    path = study(tmp_path)
    alter(path, 'study.json', lambda s: s['cases'][0].update(ball_error_px=-1))
    result = CliRunner().invoke(app, ['reception-benchmark', str(path), '--out', str(tmp_path/'new')])
    assert result.exit_code != 0
    assert not (tmp_path/'new').exists()
    alter(path, 'study.json', lambda s: s['cases'][0].update(ball_error_px=0.))
    alter(path, 'review.json', lambda r: r.update(review_method='synthetic'))
    with pytest.raises(ValueError, match='real human'):
        reception_benchmark(path)


def test_native_pts_checked_and_one_probe_per_source(tmp_path, monkeypatch):
    path = study(tmp_path)
    import juggletrack.eval.reception_benchmark as module
    calls = []
    original = module._source_frame_pts

    def probe(video):
        calls.append(video)
        return original(video)

    monkeypatch.setattr(module, '_source_frame_pts', probe)
    # Two disjoint review ranges in the same source are valid.
    for kind in ('manifest', 'review'):
        doc = json.loads((tmp_path/f'{kind}.json').read_text())
        other = dict(doc, frames=doc['frames'][3:])
        doc['frames'] = doc['frames'][:3]
        (tmp_path/f'{kind}.json').write_text(json.dumps(doc))
        (tmp_path/f'other-{kind}.json').write_text(json.dumps(other))
    alter(path, 'study.json', lambda s: s['cases'].append(dict(s['cases'][0],
        manifest='other-manifest.json', review='other-review.json')))
    reception_benchmark(path)
    assert len(calls) == 1
    for kind in ('manifest', 'review'):
        alter(path, f'other-{kind}.json', lambda d: [f.update(source_pts_s=f['source_pts_s']+.001,
            t=f['t']+.001, offset_s=f['offset_s']+.001) for f in d['frames']])
    with pytest.raises(ValueError, match='native PTS'):
        reception_benchmark(path)


@pytest.mark.parametrize('version', [True, 1.0, '1', 2])
def test_study_version_requires_integer_one(tmp_path, version):
    path = study(tmp_path)
    alter(path, 'study.json', lambda s: s.update(schema_version=version))
    with pytest.raises(ValueError):
        reception_benchmark(path)


def test_ball_only_keeps_history_across_palm_gap(tmp_path):
    path = study(tmp_path)
    alter(path, 'review.json', lambda r: r['frames'][2].update(
        palm=dict(state='occluded', center=None)))
    rows = reception_benchmark(path)['cases'][0]['frames']
    assert rows[2]['baseline_ball_down'] is None
    assert rows[2]['ball_only_down'] is True
    assert rows[3]['baseline_ball_down'] is None
    assert rows[3]['ball_only_anchor_frame'] == 2
    assert rows[3]['ball_only_down'] is True
    alter(path, 'study.json', lambda s: s['cases'][0].update(ball_error_px=None))
    summary = reception_benchmark(path)['by_split']['holdout']
    assert summary['ball_only_down']['held']['assessed'] == 0


def add_review(path, mutate):
    review = json.loads((path.parent/'review.json').read_text())
    mutate(review)
    (path.parent/'other-review.json').write_text(json.dumps(review))
    alter(path, 'study.json', lambda s: s['cases'].append(
        dict(s['cases'][0], review='other-review.json')))


def test_overlapping_gallery_context_with_disjoint_targets_is_scored_once(tmp_path):
    path = study(tmp_path)
    add_review(path, lambda r: [f.update(state='airborne') for f in r['frames']
                               if f['state'] == 'held'])
    alter(path, 'review.json', lambda r: [f.update(state='airborne') for f in r['frames']
                                        if f['state'] == 'falling'])
    report = reception_benchmark(path)
    for cue in report['by_split']['holdout'].values():
        assert cue['held']['targets'] == 2
        assert cue['falling']['targets'] == 3
    assert len(report['cases'][0]['frames']) == len(report['cases'][1]['frames']) == 6
    assert report['cases'][1]['frames'][3]['anchor_frame'] == 2


def test_target_overlap_rejected_even_for_different_focal_name(tmp_path):
    path = study(tmp_path)
    add_review(path, lambda r: r.update(focal_id='another-ball'))
    with pytest.raises(ValueError, match='same-source scored target frames'):
        reception_benchmark(path)


@pytest.mark.parametrize('zero_targets', [False, True])
def test_exact_duplicate_review_bytes_rejected_across_copied_paths(tmp_path, zero_targets):
    path = study(tmp_path)
    if zero_targets:
        alter(path, 'review.json', lambda r: [f.update(state='airborne') for f in r['frames']])
    add_review(path, lambda r: None)
    with pytest.raises(ValueError, match='exact duplicate reviewed input'):
        reception_benchmark(path)


def test_source_cannot_change_session_within_one_split(tmp_path):
    path = study(tmp_path)
    add_review(path, lambda r: r.update(focal_id='another-ball'))
    alter(path, 'study.json', lambda s: s['cases'][1].update(session='Another session'))
    with pytest.raises(ValueError, match='source recording must use one session'):
        reception_benchmark(path)


def test_session_names_normalize_unicode_case_and_whitespace(tmp_path):
    path = study(tmp_path)
    add_review(path, lambda r: [f.update(state='airborne') for f in r['frames']
                               if f['state'] == 'held'])
    alter(path, 'review.json', lambda r: [f.update(state='airborne') for f in r['frames']
                                        if f['state'] == 'falling'])
    alter(path, 'study.json', lambda s: s['cases'][0].update(session='  CAFÉ\tPractice  '))
    alter(path, 'study.json', lambda s: s['cases'][1].update(session='cafe\u0301 practice'))
    report = reception_benchmark(path)
    assert [case['session'] for case in report['cases']] == ['café practice', 'café practice']
    assert next(iter(report['by_recording'].values()))['sessions'] == ['café practice']


def test_access_time_changes_do_not_invalidate_video_snapshot(tmp_path, monkeypatch):
    path = study(tmp_path)
    original = Path.stat
    calls = []

    def changing_access_time(file, *args, **kwargs):
        stat = original(file, *args, **kwargs)
        if file == path.parent/'raw.mp4':
            calls.append(file)
            values = {name: getattr(stat, name) for name in dir(stat) if name.startswith('st_')}
            values.update(st_atime=stat.st_atime + len(calls),
                          st_atime_ns=stat.st_atime_ns + len(calls)*1_000_000_000)
            return SimpleNamespace(**values)
        return stat

    monkeypatch.setattr(Path, 'stat', changing_access_time)
    assert reception_benchmark(path)['cases']
    assert len(calls) >= 4


@pytest.mark.parametrize('phase', ['hashing', 'source verification', 'benchmark'])
def test_true_source_mutation_rejected_at_each_boundary(tmp_path, monkeypatch, phase):
    path = study(tmp_path)
    import juggletrack.eval.reception_benchmark as module
    function = {'hashing': 'sha256_file', 'source verification': '_source_frame_pts',
                'benchmark': 'separation_trace'}[phase]
    original = getattr(module, function)
    changed = False

    def mutate(*args, **kwargs):
        nonlocal changed
        result = original(*args, **kwargs)
        if not changed:
            with (path.parent/'raw.mp4').open('ab') as source:
                source.write(b'changed')
            changed = True
        return result

    monkeypatch.setattr(module, function, mutate)
    with pytest.raises(ValueError, match=f'source changed during {phase}'):
        reception_benchmark(path)


def test_shared_review_snapshot_is_read_once_and_hashed_from_used_bytes(tmp_path, monkeypatch):
    path = study(tmp_path)
    add_review(path, lambda r: [f.update(state='airborne') for f in r['frames']
                               if f['state'] == 'held'])
    alter(path, 'review.json', lambda r: [f.update(state='airborne') for f in r['frames']
                                        if f['state'] == 'falling'])
    original = Path.read_bytes
    reads = {}

    def read(file):
        reads[file] = reads.get(file, 0) + 1
        result = original(file)
        if file == path.parent/'review.json':
            # Mutation after the read cannot change the already parsed snapshot/hash.
            file.write_text('{}')
        return result

    before = original(path.parent/'review.json')
    monkeypatch.setattr(Path, 'read_bytes', read)
    report = reception_benchmark(path)
    assert reads[path.parent/'review.json'] == reads[path.parent/'manifest.json'] == 1
    assert report['cases'][0]['review_sha256'] == hashlib.sha256(before).hexdigest()
    assert report['by_split']['holdout']['ball_only_down']['falling']['targets'] == 3


def test_same_size_source_write_with_restored_mtime_is_detected(tmp_path, monkeypatch):
    path = study(tmp_path)
    import juggletrack.eval.reception_benchmark as module
    original = module.sha256_file

    def mutate(video):
        digest = original(video)
        stat = video.stat()
        data = video.read_bytes()
        video.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        os.utime(video, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert video.stat().st_size == stat.st_size
        assert video.stat().st_mtime_ns == stat.st_mtime_ns
        return digest

    monkeypatch.setattr(module, 'sha256_file', mutate)
    with pytest.raises(ValueError, match='source changed during hashing'):
        reception_benchmark(path)


def test_normalized_session_names_cannot_hide_cross_split_leakage(tmp_path):
    path = study(tmp_path)
    other_video = tmp_path/'other.mp4'
    other_video.write_bytes((tmp_path/'raw.mp4').read_bytes() + b'distinct-source')
    digest = hashlib.sha256(other_video.read_bytes()).hexdigest()
    for kind in ('manifest', 'review'):
        data = json.loads((tmp_path/f'{kind}.json').read_text())
        data['source_sha256'] = digest
        (tmp_path/f'other-{kind}.json').write_text(json.dumps(data))
    alter(path, 'study.json', lambda s: s['cases'][0].update(session='CAFÉ Practice'))
    alter(path, 'study.json', lambda s: s['cases'].append(dict(s['cases'][0],
        video='other.mp4', manifest='other-manifest.json', review='other-review.json',
        session='  cafe\u0301\tpractice ', split='development')))
    with pytest.raises(ValueError, match='session group cannot cross splits'):
        reception_benchmark(path)


@pytest.mark.parametrize('failure', ['schema', 'review', 'missing_file'])
def test_input_errors_identify_case_number_and_resolved_review_path(tmp_path, failure):
    path = study(tmp_path)
    add_review(path, lambda r: r.update(focal_id='second-ball'))
    if failure == 'schema':
        alter(path, 'study.json', lambda s: s['cases'][1].update(ball_error_px=-1.))
    elif failure == 'review':
        alter(path, 'other-review.json', lambda r: r.update(width=81))
    else:
        (tmp_path/'other-review.json').unlink()
    with pytest.raises(ValueError) as error:
        reception_benchmark(path)
    assert f'case 2 review {tmp_path / "other-review.json"}:' in str(error.value)


@pytest.mark.parametrize('shift', [4.45e-7, -4.45e-7, .001, .01])
def test_native_pts_allows_submicrosecond_roundoff_but_rejects_real_shifts(tmp_path, shift):
    path = study(tmp_path)
    for name in ('manifest.json', 'review.json'):
        def change(doc):
            doc['source_pts_offset_s'] += shift
            for frame in doc['frames']:
                frame['source_pts_s'] += shift
        alter(path, name, change)
    if abs(shift) < 1e-6:
        assert reception_benchmark(path)['cases']
    else:
        with pytest.raises(ValueError, match='PTS epoch differs'):
            reception_benchmark(path)


def test_native_pts_roundoff_does_not_relax_internal_gallery_clock(tmp_path):
    path = study(tmp_path)
    for name in ('manifest.json', 'review.json'):
        alter(path, name, lambda doc: doc['frames'][2].update(
            source_pts_s=doc['frames'][2]['source_pts_s'] + 4.45e-7))
    with pytest.raises(ValueError, match='inconsistent source clock'):
        reception_benchmark(path)


def two_props_study(tmp_path):
    """One source/gallery: a right retained ball and distinct left falling ball."""
    path = study(tmp_path)
    alter(path, 'study.json', lambda doc: doc['cases'][0].update(ball_error_px=2.))

    def held(doc):
        doc.update(focal_id='right-retained-prop', receiving_hand='screen_right')
        for frame in doc['frames']:
            frame.update(state='held', center=dict(x=.75, y=.4),
                         palm=dict(state='visible', center=dict(x=.75, y=.42)))
    alter(path, 'review.json', held)

    def falling(doc):
        doc.update(focal_id='left-falling-prop', receiving_hand='screen_left')
        for index, frame in enumerate(doc['frames']):
            frame.update(state='falling', center=dict(x=.25, y=.2 + index*.1),
                         palm=dict(state='visible', center=dict(x=.25, y=.35)))
    add_review(path, falling)
    return path


def test_two_spatially_distinct_props_share_gallery_without_losing_held_targets(tmp_path):
    path = two_props_study(tmp_path)
    report = reception_benchmark(path)
    assert report['metric_unit'] == 'reviewed_ball_frame'
    assert [row['reference_state'] for row in report['cases'][0]['frames']] == ['held']*6
    assert [row['reference_state'] for row in report['cases'][1]['frames']] == ['falling']*6
    for cue in report['by_split']['holdout'].values():
        assert cue['held']['targets'] == cue['falling']['targets'] == 6


@pytest.mark.parametrize('failure', [
    'same_focal', 'same_hand', 'unknown_first_hand', 'unknown_second_hand',
    'zero_first_radius', 'zero_second_radius', 'missing_first_radius', 'missing_second_radius',
    'touching_discs', 'overlapping_discs', 'same_ball_renamed',
])
def test_overlapping_prop_targets_require_positive_distinct_identity_evidence(tmp_path, failure):
    path = two_props_study(tmp_path)
    if failure == 'same_focal':
        alter(path, 'other-review.json', lambda doc: doc.update(focal_id='right-retained-prop'))
    elif failure == 'same_hand':
        alter(path, 'other-review.json', lambda doc: doc.update(receiving_hand='screen_right'))
    elif failure in ('unknown_first_hand', 'unknown_second_hand'):
        name = 'review.json' if failure == 'unknown_first_hand' else 'other-review.json'
        alter(path, name, lambda doc: doc.update(receiving_hand='unknown'))
    elif 'radius' in failure:
        index = 0 if 'first' in failure else 1
        value = 0. if failure.startswith('zero') else None
        alter(path, 'study.json', lambda doc: doc['cases'][index].update(ball_error_px=value))
    else:
        # Native 80x60 geometry: two 10px discs exactly touch at 20px separation.
        x = {'touching_discs': .5, 'overlapping_discs': .6, 'same_ball_renamed': .75}[failure]
        alter(path, 'other-review.json', lambda doc: [frame.update(center=dict(x=x, y=.4))
                                                      for frame in doc['frames']])
        alter(path, 'study.json', lambda doc: [case.update(ball_error_px=10.)
                                              for case in doc['cases']])
    with pytest.raises(ValueError, match='disjoint native-pixel uncertainty discs'):
        reception_benchmark(path)


def test_overlap_identity_is_checked_against_every_prior_target(tmp_path):
    path = two_props_study(tmp_path)
    third = json.loads((tmp_path/'other-review.json').read_text())
    third.update(focal_id='third-prop')
    for frame in third['frames']:
        frame['center']['x'] = .1
    (tmp_path/'third-review.json').write_text(json.dumps(third))
    alter(path, 'study.json', lambda doc: doc['cases'].append(
        dict(doc['cases'][1], review='third-review.json')))
    # It is spatially distinct from both, and opposite the first hand, but shares
    # the second hand: two earlier accepted targets must not collapse to one entry.
    with pytest.raises(ValueError, match='conflicts with case 2 review'):
        reception_benchmark(path)
