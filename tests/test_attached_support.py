"""Exact raster sampling, bounded retention, and explicit incomplete guard evidence."""
import cv2
import numpy as np

from juggletrack.pipeline.attached_support import AttachedSupportCache, _Tile
from juggletrack.pipeline.live_color import LiveColorRecovery
from juggletrack.pipeline.realtime import RealtimeConfig
from juggletrack.types import Arc, Detection
from tests.test_registered import enrollment, image
from tests.test_color_recovery import shifted_flights


def flight(identifier=0):
    return Arc(id=identifier, t_start=0., t_end=1., ay=.5, by=-.5, cy=.6,
               bx=.2, cx=.35, n_points=30, rmse=.001)


def test_integer_origin_tiles_preserve_original_fractional_raster_sampling():
    gray = np.random.default_rng(7).integers(0, 256, (200, 300), dtype=np.uint8)
    tile = _Tile((30, 40), gray[40:170, 30:260].copy(), np.zeros((130, 230), np.uint8), None)
    for center in [(100.03173828, 99.5786132), (121.125, 110.875), (76.00001, 82.00001)]:
        expected = cv2.resize(cv2.getRectSubPix(gray.astype(np.float32), (41, 41), center),
                              (65, 65), interpolation=cv2.INTER_LINEAR)
        assert np.array_equal(tile.patch(tile.gray, center, 41), expected)


def test_crowded_cache_stays_under_byte_cap_and_expires_old_metadata():
    cache = AttachedSupportCache([enrollment()], max_tile_bytes=96_000)
    frame = image()
    proposals = [Detection(frame_idx=0, t=0., x=x, y=y) for x in [.2, .5, .8] for y in [.3, .6]]
    for index in range(40):
        cache.feed(frame, index, index*.5, proposals)
        assert cache.tile_bytes <= 96_000
        assert cache.tile_bytes == sum(array.nbytes for _, tiles in cache.frames.values()
                                       for tile in tiles
                                       for array in [tile.gray, tile.prop, tile.stationary_previous]
                                       if array is not None)
        assert len(cache.previous) <= 2
        assert len(cache.frames) <= 17
    assert cache.budget_evicted_tiles and cache.shortage_frames
    assert cache.report()['max_tile_bytes'] == 96_000


def test_extreme_radius_does_not_retain_whole_raster_history():
    profile = enrollment().model_copy(update={'radius_fraction': .49})
    cache = AttachedSupportCache([profile])
    for index in range(12):
        cache.feed(image(), index, index/30, [Detection(frame_idx=index, t=index/30, x=.5, y=.5)])
    assert cache.tile_bytes == 0 and cache.unusable_radius_frames == 12
    assert len(cache.previous) == 2
    result = cache.evaluate(flight())
    assert result["inconclusive"] and result["reason"] == "insufficient_comparable_phase_pairs"


def test_missing_budget_or_proposal_pixels_are_inconclusive_when_they_could_flip_veto():
    a = flight()
    for budget, proposals in [(1, True), (64*1024*1024, False)]:
        cache = AttachedSupportCache([enrollment()], max_tile_bytes=budget)
        for index in range(31):
            t = index/30
            points = [Detection(frame_idx=index, t=t, x=a.x_at(t), y=a.y_at(t))] if proposals else []
            cache.feed(image(), index, t, points)
        result = cache.evaluate(a)
        assert not result['veto'] and result['inconclusive']
        assert result['missing_cache_pairs'] > 4
        assert result['missing_pairs_could_flip_veto']
        assert bool(result['budget_shortage_pairs']) == proposals
        assert result['observed_through_frame'] == 30
        assert all(row['frame'] <= 30 for row in result['coverage_skips'])


def test_budget_shortage_abstains_cohort_without_recycling_or_zero_history():
    color = LiveColorRecovery([enrollment()], RealtimeConfig())
    color.colors = shifted_flights(1., 0.)
    color.support.evaluate = lambda arc: dict(veto=False, inconclusive=True, budget_shortage_pairs=1)
    assert color._analyze(6., final=True) == []
    assert color.support_withheld == color.support_budget_withheld == 6
    assert color.catches == color.runs == 0 and not color.cohort_history
    assert color._analyze(6.1, final=True) == []
    assert color.support_withheld == 6


def test_numeric_evidence_and_result_memo_are_bounded():
    cache = AttachedSupportCache([enrollment()])
    cache.feed(image(), 0, 10., [])
    for identifier in range(300):
        cache.evaluate(flight(identifier))
    assert len(cache.evaluations) == len(cache.results) == 256
    assert cache.report()['omitted_evaluations'] == 44
