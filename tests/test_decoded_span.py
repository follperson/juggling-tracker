"""Header estimates never bound fully decoded source-pixel recovery."""
import math

import cv2
import pytest
from typer.testing import CliRunner

from juggletrack.analyze import AnalyzeConfig
from juggletrack.cli import app
from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline.color_recovery import add_color_runs, supplement_color_runs
from juggletrack.pipeline.offline import run_offline
from juggletrack.types import Detection, SessionResult
from juggletrack.video.reader import VideoInfo, VideoReader
from tests.helpers import write_test_video
from tests.test_local_cascade import flights
from tests.test_registered_recovery import diagram


def wrong_header(monkeypatch, frame_count, *, pts_fps=None):
    real_capture = cv2.VideoCapture

    class Capture:
        def __init__(self, *args):
            self.real = real_capture(*args)
            self.decoded = 0

        def grab(self):
            ok = self.real.grab()
            self.decoded += int(ok)
            return ok

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return frame_count
            if prop == cv2.CAP_PROP_POS_MSEC and pts_fps:
                return (self.decoded - 1) * 1000 / pts_fps
            return self.real.get(prop)

        def __getattr__(self, name):
            return getattr(self.real, name)

    monkeypatch.setattr(cv2, 'VideoCapture', Capture)


def test_passive_span_requires_eof_and_resets_for_partial_pass(tmp_path):
    video = tmp_path / 'span.mp4'
    write_test_video(video, n_frames=12, fps=30.)
    with VideoReader(video) as reader:
        assert reader.decoded_span is None
        iterator = reader.frames()
        next(iterator)
        assert reader.decoded_span is None
        iterator.close()
        rows = list(reader.frames())
        span = reader.decoded_span
        assert span.frames == 12
        assert span.first_t == rows[0][1] == 0.
        assert span.last_t == rows[-1][1]
        assert span.end_exclusive_t == math.nextafter(rows[-1][1], math.inf)
        again = reader.frames()
        next(again)
        assert reader.decoded_span is None
        again.close()


@pytest.mark.parametrize('header_frames', [10, 180])
def test_detector_span_uses_all_vfr_frames_despite_stride_and_missing_detections(
    tmp_path, monkeypatch, header_frames,
):
    video = tmp_path / 'vfr.mp4'
    write_test_video(video, n_frames=60, fps=30.)
    wrong_header(monkeypatch, header_frames, pts_fps=24.)
    early = [Detection(frame_idx=0, t=0., x=.5, y=.5)]
    session, detections, info = run_offline(
        video, FakeDetector(early), stride=3, recover_color_runs=False,
    )
    assert detections == early
    assert info.frame_count == session.meta['frame_count'] == header_frames
    assert session.meta['duration_s'] == header_frames / 30.
    assert session.meta['t_last'] == 0.  # Not the source's final frame.
    assert session.meta['frames_decoded'] == 60
    assert session.meta['decoded_first_t'] == 0.
    assert session.meta['decoded_last_t'] == pytest.approx(59/24.)
    assert session.meta['decoded_end_exclusive_t'] == math.nextafter(
        session.meta['decoded_last_t'], math.inf,
    )
    assert session.meta['decoded_last_t'] != 59/30.


@pytest.mark.parametrize('header_frames', [15, 450])
def test_saved_explicit_pixel_recovery_reads_real_tail_and_cli_keeps_header_metadata(
    tmp_path, monkeypatch, header_frames,
):
    video, profile, empty = diagram(tmp_path)
    wrong_header(monkeypatch, header_frames)
    args = ['analyze', str(video), '--detections', str(empty), '--no-overlay']
    plain = CliRunner().invoke(app, [*args, '--out', str(tmp_path/'plain')])
    assert plain.exit_code == 0, plain.output
    old = SessionResult.model_validate_json((tmp_path/'plain/analysis.json').read_text())
    assert 'frames_decoded' not in old.meta
    assert 'decoded_last_t' not in old.meta

    result = CliRunner().invoke(app, [*args, '--recovery-profile', str(profile),
                                     '--out', str(tmp_path/'pixels')])
    assert result.exit_code == 0, result.output
    session = SessionResult.model_validate_json((tmp_path/'pixels/analysis.json').read_text())
    assert session.meta['frame_count'] == header_frames
    assert session.meta['duration_s'] == header_frames / 30.
    assert session.meta['frames_decoded'] == 75
    assert session.meta['decoded_last_t'] == pytest.approx(74/30.)
    assert len(session.runs) == 1 and session.runs[0].catches == 6
    assert session.runs[0].end_t > .5  # Beyond the underreported header.


def test_completed_span_avoids_phantom_trailing_gap_and_another_pixel_pass(monkeypatch):
    base = add_color_runs(SessionResult(), flights(), [(0., 3.)], AnalyzeConfig())
    assert base.runs and sum(r.catches for r in base.runs) == 6
    base.meta.update(decoded_end_exclusive_t=math.nextafter(2.4, math.inf))
    info = VideoInfo(path='unused.mp4', fps=30., width=640, height=480,
                     frame_count=450, duration=15.)

    def unexpected(*args):
        pytest.fail('an overstated header must not cause another source-pixel pass')

    monkeypatch.setattr('juggletrack.pipeline.color_recovery.VideoReader', unexpected)
    assert supplement_color_runs('unused.mp4', info, flights(), base, AnalyzeConfig()) is base


def test_last_observed_source_frame_is_inside_half_open_recovery_gap(tmp_path):
    from juggletrack.pipeline.color_recovery import _gap_frames, uncovered_intervals

    video = tmp_path / 'clip.mp4'
    write_test_video(video, n_frames=60, fps=30.)
    with VideoReader(video) as reader:
        times = [t for _, t, _ in reader.frames()]
        span = reader.decoded_span
        gap = uncovered_intervals(SessionResult(), span.end_exclusive_t)
        assert [t for _, t, _ in _gap_frames(reader, gap)] == times
        assert reader.decoded_span == span
    assert span.end_exclusive_t - span.last_t < 1e-14


def test_recovery_pass_reads_only_the_gaps_and_stops_after_the_last(tmp_path):
    from juggletrack.pipeline.color_recovery import _gap_frames

    video = tmp_path / 'clip.mp4'
    write_test_video(video, n_frames=60, fps=30.)
    with VideoReader(video) as reader:
        rows = list(_gap_frames(reader, [(.2, .5), (1., 1.4)]))
        assert reader.decoded_span is None
    assert [i for i, _, _ in rows] == [*range(6, 15), *range(30, 42)]


@pytest.mark.parametrize('header_frames', [15, 450])
def test_explicit_pixel_cli_validates_tail_rows_against_actual_decode(
    tmp_path, monkeypatch, header_frames,
):
    from juggletrack.pipeline.offline import save_detections_jsonl

    video, profile, saved = diagram(tmp_path)
    wrong_header(monkeypatch, header_frames)
    valid_tail = Detection(frame_idx=74, t=74/30., x=.5, y=.5)
    save_detections_jsonl([valid_tail], saved)
    args = ['analyze', str(video), '--detections', str(saved), '--no-overlay']
    explicit = [*args, '--recovery-profile', str(profile)]
    result = CliRunner().invoke(app, [*explicit, '--out', str(tmp_path/'valid')])
    assert result.exit_code == 0, result.output
    session = SessionResult.model_validate_json((tmp_path/'valid/analysis.json').read_text())
    assert session.meta['frames_decoded'] == 75
    assert session.meta['decoded_last_t'] == pytest.approx(74/30.)
    assert sum(r.catches for r in session.runs) == 6
    if header_frames < 75:
        plain = CliRunner().invoke(app, [*args, '--out', str(tmp_path/'plain-tail')])
        assert plain.exit_code == 0, plain.output
        checked_plain = SessionResult.model_validate_json(
            (tmp_path/'plain-tail/analysis.json').read_text())
        assert checked_plain.meta['frames_decoded'] == 75
        assert checked_plain.meta['decoded_last_t'] == pytest.approx(74/30.)
        assert checked_plain.runs == []

        # With one saved detection, auto recovery has too few catches to run.
        # Its explicit request can still verify an apparently out-of-bounds row.
        no_seed = CliRunner().invoke(app, [*args, '--recover-color-runs',
                                           '--out', str(tmp_path/'no-seed-tail')])
        assert no_seed.exit_code == 0, no_seed.output
        checked = SessionResult.model_validate_json((tmp_path/'no-seed-tail/analysis.json').read_text())
        assert checked.meta['frames_decoded'] == 75
        assert checked.runs == []

    save_detections_jsonl([valid_tail.model_copy(update={'frame_idx': 75})], saved)
    invalid = CliRunner().invoke(app, [*explicit, '--out', str(tmp_path/'invalid')])
    assert invalid.exit_code == 2, invalid.output
    assert "outside" in invalid.output and "75" in invalid.output
    assert not (tmp_path/'invalid/analysis.json').exists()


def test_no_gain_decode_metadata_does_not_skip_broader_second_profile(tmp_path, monkeypatch):
    from juggletrack.detect.registered import BallProfile
    from juggletrack.pipeline import color_recovery

    video = tmp_path / 'broad.mp4'
    write_test_video(video, n_frames=180, fps=30.)
    base = add_color_runs(SessionResult(), flights(), [(0., 3.)], AnalyzeConfig())
    profiles = [BallProfile(hue=h, saturation_min=100., value_min=100.,
                            radius_fraction=.02) for h in (0., 60.)]
    trials = []

    def enrollment(frames, *args, **kwargs):
        list(frames)  # Completion records the real span despite no run gain.
        return profiles

    def proposals(frames, selected, **kwargs):
        list(frames)
        trials.append(selected)
        return []

    monkeypatch.setattr(color_recovery, 'discover_profiles', enrollment)
    monkeypatch.setattr(color_recovery, 'registered_proposals', proposals)
    with VideoReader(video) as reader:
        info = reader.info
    result = supplement_color_runs(video, info, flights(), base, AnalyzeConfig())
    assert result.runs == base.runs
    assert result.meta['frames_decoded'] == 180
    assert len(trials) == 2
    assert trials[0] == profiles
    assert trials[1][0].radius_fraction == pytest.approx(.02*math.sqrt(2))
    assert trials[1][0].saturation_min == 85.


@pytest.mark.parametrize(('enrolled_size', 'larger_size', 'recovered'), [(6, 8, 6), (0, 8, 8)])
def test_larger_ball_size_counts_only_when_the_enrolled_size_adds_nothing(
    tmp_path, monkeypatch, enrolled_size, larger_size, recovered,
):
    from juggletrack.detect.registered import BallProfile
    from juggletrack.pipeline import color_recovery

    video = tmp_path / 'later.mp4'
    write_test_video(video, n_frames=300, fps=30.)
    base = add_color_runs(SessionResult(), flights(), [(0., 3.)], AnalyzeConfig())

    def later(count):
        return [d.model_copy(update={'frame_idx': d.frame_idx + 150, 't': d.t + 5})
                for d in flights(count)]

    monkeypatch.setattr(color_recovery, 'discover_profiles', lambda *args, **kwargs: [
        BallProfile(hue=h, saturation_min=100., value_min=100., radius_fraction=.02)
        for h in (0., 60.)])
    found = iter([later(enrolled_size), later(larger_size)])
    monkeypatch.setattr(color_recovery, 'registered_proposals', lambda *args, **kwargs: next(found))
    with VideoReader(video) as reader:
        info = reader.info
    result = supplement_color_runs(video, info, flights(), base, AnalyzeConfig())
    assert [r.catches for r in result.runs] == [6, recovered]


def test_colors_are_learned_only_from_practice_frames_with_a_detection(tmp_path, monkeypatch):
    from juggletrack.pipeline import color_recovery

    video = tmp_path / 'late.mp4'
    write_test_video(video, n_frames=150, fps=30.)
    base = add_color_runs(SessionResult(), flights(), [(0., 3.)], AnalyzeConfig())
    boxes = [d for d in flights() if d.frame_idx % 3]
    boxes += [boxes[0].model_copy(update={'frame_idx': i, 't': i/30}) for i in (119, 120, 121)]
    seen = []

    def enrollment(frames, *args, **kwargs):
        seen.extend((i, t) for i, t, _ in frames)
        return []

    monkeypatch.setattr(color_recovery, 'discover_profiles', enrollment)
    with VideoReader(video) as reader:
        times = {i: t for i, t, _ in reader.frames()}
        info, span = reader.info, reader.decoded_span
    indices = sorted({d.frame_idx for d in boxes})
    base = base.model_copy(update={
        'meta': {'analysis_from_s': times[indices[5]], 'analysis_to_s': times[120]}})
    result = supplement_color_runs(video, info, boxes, base, AnalyzeConfig())
    assert seen == [(i, times[i]) for i in indices[5:-2]]
    assert result.meta['decoded_end_exclusive_t'] == span.end_exclusive_t


def test_first_search_that_finds_no_gap_left_ends_recovery_without_error(tmp_path, monkeypatch):
    from juggletrack.detect.registered import BallProfile
    from juggletrack.pipeline import color_recovery

    video = tmp_path / 'short.mp4'
    write_test_video(video, n_frames=75, fps=30.)
    base = add_color_runs(SessionResult(), flights(), [(0., 3.)], AnalyzeConfig())
    # The recorded end leaves room for a run after the last frame, which the first search corrects.
    base = base.model_copy(update={'meta': {**base.meta, 'decoded_end_exclusive_t': 6.}})
    monkeypatch.setattr(color_recovery, 'discover_profiles', lambda *args, **kwargs: [
        BallProfile(hue=h, saturation_min=100., value_min=100., radius_fraction=.02)
        for h in (0., 60.)])
    with VideoReader(video) as reader:
        result = supplement_color_runs(video, reader.info, flights(), base, AnalyzeConfig())
    assert result.runs == base.runs
    assert result.meta['frames_decoded'] == 75


def test_partial_enrollment_finishes_same_pass_and_skips_absent_tail(tmp_path, monkeypatch):
    from juggletrack.pipeline import color_recovery

    video = tmp_path / 'covered.mp4'
    write_test_video(video, n_frames=75, fps=30.)
    base = add_color_runs(SessionResult(), flights(), [(0., 3.)], AnalyzeConfig())
    assert base.runs

    def first_seed(frames, *args, **kwargs):
        next(frames)
        return [object()]  # A valid profile would only matter in a real gap.

    def unexpected(*args, **kwargs):
        pytest.fail('covered source reopened to search for a nonexistent tail')

    monkeypatch.setattr(color_recovery, 'discover_profiles', first_seed)
    monkeypatch.setattr(color_recovery, 'registered_proposals', unexpected)
    with VideoReader(video) as reader:
        result = supplement_color_runs(video, reader.info, flights(), base, AnalyzeConfig())
    assert result.runs == base.runs
    assert result.meta['frames_decoded'] == 75


def test_explicit_pixels_reuses_required_decode_and_skips_ineligible_replay(tmp_path, monkeypatch):
    video, profile, empty = diagram(tmp_path)
    original = VideoReader.frames
    passes = []

    def observed(self, **kwargs):
        passes.append(self.info.path)
        yield from original(self, **kwargs)

    monkeypatch.setattr(VideoReader, 'frames', observed)
    args = ['analyze', str(video), '--detections', str(empty), '--no-overlay']
    no_work = CliRunner().invoke(app, [*args, '--recover-color-runs',
                                       '--out', str(tmp_path/'none')])
    assert no_work.exit_code == 0, no_work.output
    assert passes == []
    with_pixels = CliRunner().invoke(app, [*args, '--recovery-profile', str(profile),
                                           '--out', str(tmp_path/'once')])
    assert with_pixels.exit_code == 0, with_pixels.output
    assert len(passes) == 1
