"""Bounded causal cache for the frozen experimental connected-support witness.

Only two transient grayscale rasters and local per-proposal tiles are retained.
A fitted-flight query can abstain from pairs whose required pixels were not
cached; it cannot read a video or manufacture missing support evidence.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from statistics import median

import cv2
import numpy as np

from juggletrack.detect.registered import _hue_distance

@dataclass
class _Tile:
    origin: tuple[int, int]
    gray: np.ndarray
    prop: np.ndarray
    stationary_previous: np.ndarray | None

    def contains(self, center, extent):
        x, y = center
        ox, oy = self.origin
        h, w = self.gray.shape
        return (math.floor(x-extent) >= ox and math.floor(y-extent) >= oy
                and math.ceil(x+extent)+1 < ox+w and math.ceil(y+extent)+1 < oy+h)

    def patch(self, array, center, size):
        # Match getRectSubPix's original C float coordinates before removing
        # the integer crop origin; this preserves its fractional sample phase.
        ox, oy = self.origin
        center = (float(np.float32(center[0]))-ox, float(np.float32(center[1]))-oy)
        return cv2.resize(cv2.getRectSubPix(array.astype(np.float32), (size, size), center),
                          (65, 65), interpolation=cv2.INTER_LINEAR)


class AttachedSupportCache:
    def __init__(self, profiles, *, window_s=8., tolerance=.02, max_tile_bytes=64*1024*1024):
        self.profiles = profiles
        self.window_s = window_s
        self.tolerance = tolerance
        self.frames = {}
        self.frame_bytes = {}
        self.frame_info = {}
        self.tile_bytes = 0
        self.max_tile_bytes = max_tile_bytes
        self.budget_evicted_tiles = 0
        self.budget_skipped_tiles = 0
        self.shortage_frames = 0
        self.unusable_radius_frames = 0
        self.previous = deque(maxlen=2)
        self.shape = None
        self.radius = None
        self.now = 0.
        self.last_index = -1
        self.max_bytes = 0
        self.results = {}
        self.evaluations = deque(maxlen=256)
        self.evaluation_count = 0
        yy, xx = np.mgrid[:65, :65].astype(float)
        xx -= 32
        yy -= 32
        self.rho = np.hypot(xx, yy)
        self.annulus = (self.rho >= 1.4*8) & (self.rho <= 4*8)
        self.sector = ((np.arctan2(yy, xx)+math.pi)/(2*math.pi)*8).astype(int) % 8

    @property
    def bytes(self):
        return self.tile_bytes+sum(gray.nbytes for _, gray in self.previous)

    def report(self):
        return dict(algorithm="connected_attached_support_v1", window_s=self.window_s,
                    max_tile_bytes=self.max_tile_bytes, current_array_bytes=self.bytes,
                    peak_array_bytes=self.max_bytes, budget_evicted_tiles=self.budget_evicted_tiles,
                    budget_skipped_tiles=self.budget_skipped_tiles, shortage_frames=self.shortage_frames,
                    unusable_radius_frames=self.unusable_radius_frames,
                    total_evaluations=self.evaluation_count,
                    omitted_evaluations=max(0, self.evaluation_count-len(self.evaluations)),
                    evaluations=list(self.evaluations))

    def _release(self, index, *, budget=False):
        t, tiles = self.frames[index]
        self.tile_bytes -= self.frame_bytes.pop(index, 0)
        self.frames[index] = (t, [])
        if budget and index in self.frame_info:
            self.frame_info[index]["budget_evicted"] = True
        return len(tiles)

    def feed(self, frame, index, t, proposals):
        scale = min(1., 720/max(frame.shape[:2]))
        raster = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(raster, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(raster, cv2.COLOR_BGR2HSV)
        prop = np.zeros(gray.shape, np.uint8)
        for profile in self.profiles:
            prop |= ((_hue_distance(hsv[:, :, 0].astype(float), profile.hue)
                      <= min(20, profile.hue_halfwidth+4))
                     & (hsv[:, :, 1] >= profile.saturation_min*.85)
                     & (hsv[:, :, 2] >= profile.value_min*.85)).astype(np.uint8)
        self.shape = gray.shape
        h, w = self.shape
        self.radius = median(p.radius_fraction for p in self.profiles)*min(h, w)
        extent = math.ceil(4*self.radius)+math.ceil(self.tolerance*max(h, w))+3
        previous = next((g for i, g in self.previous if i == index-2), None)
        cut = t-self.window_s
        for old in [i for i, row in self.frames.items() if row[0] < cut]:
            self._release(old)
            del self.frames[old]
            self.frame_info.pop(old, None)
        tiles, seen = [], set()
        allocated, shortage = 0, False
        raw_proposals = len(proposals)
        skipped_before = self.budget_skipped_tiles
        if 2*math.ceil(4*self.radius) >= min(h, w):
            proposals = []
            self.unusable_radius_frames += 1
        for proposal in proposals:
            x, y = proposal.x*w, proposal.y*h
            x0, x1 = max(0, math.floor(x)-extent), min(w, math.ceil(x)+extent+1)
            y0, y1 = max(0, math.floor(y)-extent), min(h, math.ceil(y)+extent+1)
            bounds = (x0, x1, y0, y1)
            if bounds in seen or x1 <= x0 or y1 <= y0:
                continue
            seen.add(bounds)
            required = (x1-x0)*(y1-y0)*(2 if previous is None else 3)
            if required > self.max_tile_bytes or allocated+required > self.max_tile_bytes:
                self.budget_skipped_tiles += 1
                shortage = True
                continue
            while self.tile_bytes+allocated+required > self.max_tile_bytes:
                oldest = next((i for i, row in self.frames.items() if row[1]), None)
                if oldest is None:
                    break
                self.budget_evicted_tiles += self._release(oldest, budget=True)
                shortage = True
            allocated += required
            tiles.append(_Tile((x0, y0), gray[y0:y1, x0:x1].copy(), prop[y0:y1, x0:x1].copy(),
                               None if previous is None else previous[y0:y1, x0:x1].copy()))
        self.frames[index] = (t, tiles)
        self.frame_bytes[index] = allocated
        self.frame_info[index] = dict(raw_proposals=raw_proposals, stored_tiles=len(tiles),
                                      budget_evicted=False,
                                      budget_skipped_tiles=self.budget_skipped_tiles-skipped_before,
                                      unusable_radius=2*math.ceil(4*self.radius) >= min(h, w))
        self.tile_bytes += allocated
        self.shortage_frames += int(shortage)
        self.previous.append((index, gray))
        self.now, self.last_index = t, index
        self.results = {key: row for key, row in self.results.items() if row['fit']['t_end'] >= cut}
        self.max_bytes = max(self.max_bytes, self.bytes)

    @staticmethod
    def _find(tiles, center, extent):
        return next((tile for tile in tiles if tile.contains(center, extent)), None)

    def _coverage(self, index, center, extent):
        _, tiles = self.frames[index]
        info = self.frame_info[index]
        return dict(frame=index, query_center=list(center), query_extent=extent, **info,
                    retained_tiles=len(tiles),
                    tile_bounds=[[tile.origin[0], tile.origin[1], tile.gray.shape[1], tile.gray.shape[0]]
                                 for tile in tiles[:16]])

    def evaluate(self, arc, *, record=True):
        key = tuple(arc.model_dump().items())
        if key in self.results:
            return self.results[key]
        samples, missing, geometrically_valid = [], 0, 0
        coverage_skips = []
        budget_pairs = 0
        if self.shape is None:
            return dict(veto=False, inconclusive=True, budget_shortage_pairs=0,
                        valid_pairs=0, missing_cache_pairs=0, samples=[], status="inconclusive",
                        reason="insufficient_comparable_phase_pairs")
        h, w = self.shape
        radius = self.radius
        extent = math.ceil(4*radius)
        size = 2*extent+1
        mid = (arc.t_start+arc.t_end)/2
        half = (arc.t_end-arc.t_start)*.3
        for index, (t, current_tiles) in self.frames.items():
            if index-2 not in self.frames or not mid-half <= t <= mid+half:
                continue
            tp, previous_tiles = self.frames[index-2]
            x, y = arc.x_at(t)*w, arc.y_at(t)*h
            px, py = arc.x_at(tp)*w, arc.y_at(tp)*h
            movement = math.hypot(x-px, y-py)/radius
            if movement < .4 or movement > 6:
                continue
            if (min(x, y, px, py) < extent or x+extent >= w or px+extent >= w
                    or y+extent >= h or py+extent >= h):
                continue
            geometrically_valid += 1
            current = self._find(current_tiles, (x, y), extent)
            previous = self._find(previous_tiles, (px, py), extent)
            if current is None or previous is None or current.stationary_previous is None:
                missing += 1
                a = self._coverage(index, (x, y), extent)
                b = self._coverage(index-2, (px, py), extent)
                budget = any(row['budget_evicted'] or row['budget_skipped_tiles'] for row in (a, b))
                budget_pairs += int(budget)
                coverage_skips.append(dict(frame=index, t=t,
                    phase='rise' if arc.vy_at(t) < 0 else 'fall',
                    reason=('budget_shortage' if budget else 'proposal_tile_coverage'),
                    current=a, previous=b,
                    current_covered=current is not None, previous_covered=previous is not None,
                    stationary_previous_available=current is not None and current.stationary_previous is not None))
                continue
            c = current.patch(current.gray, (x, y), size)
            p = previous.patch(previous.gray, (px, py), size)
            s = current.patch(current.stationary_previous, (x, y), size)
            rawcm = current.patch(current.prop, (x, y), size) > .05
            rawpm = previous.patch(previous.prop, (px, py), size) > .05
            cm = cv2.dilate(rawcm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            pm = cv2.dilate(rawpm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            grad = np.hypot(cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3),
                            cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3))
            stable, moving = np.abs(c-p), np.abs(c-s)
            candidate = (self.annulus & ~cm & ~pm & (stable <= 12)
                         & (moving >= 24) & (grad >= 8)).astype(np.uint8)
            bridge_pixels = ((self.rho <= 32) & (stable <= 18)
                             & ((moving >= 12) | (grad >= 12))).astype(np.uint8)
            bridge_pixels[rawcm] = 1
            _, bridge_labels, _, _ = cv2.connectedComponentsWithStats(bridge_pixels)
            _, color_labels, _, centers = cv2.connectedComponentsWithStats(rawcm.astype(np.uint8))
            components = [(math.hypot(cx-32, cy-32), j)
                          for j, (cx, cy) in enumerate(centers[1:], 1)]
            prop_region = np.zeros(rawcm.shape, bool)
            if components and min(components)[0] <= 12:
                prop_region = color_labels == min(components)[1]
            touching = set(int(v) for v in np.unique(bridge_labels[prop_region]) if v)
            connected = np.isin(bridge_labels, list(touching))
            _, labels, stats, _ = cv2.connectedComponentsWithStats(candidate)
            components, sectors = [], []
            for j, (_, _, _, _, area) in enumerate(stats[1:], 1):
                if area >= .3*8**2 and np.any(connected[labels == j]):
                    sector = int(np.bincount(self.sector[labels == j], minlength=8).argmax())
                    sectors.append(sector)
                    components.append(dict(area=int(area), sector=sector))
            samples.append(dict(frame=index, t=t, phase='rise' if arc.vy_at(t) < 0 else 'fall',
                                movement_radii=movement, coherent_pixels=int(candidate.sum()),
                                components=components, sectors=sectors,
                                prop_bridge_pixels=int(connected.sum())))
        hypotheses = []
        for sector in range(8):
            hits = [s for s in samples if any((v-sector) % 8 in (0, 1, 7) for v in s['sectors'])]
            hypotheses.append(dict(sector=sector, pairs=len(hits),
                                   rise=sum(s['phase'] == 'rise' for s in hits),
                                   fall=sum(s['phase'] == 'fall' for s in hits),
                                   fraction=len(hits)/max(1, geometrically_valid)))
        best = max(hypotheses, key=lambda row: (min(row['rise'], row['fall']), row['pairs']))
        veto = best['pairs'] >= 4 and best['rise'] >= 2 and best['fall'] >= 2 and best['fraction'] >= .5
        missing_rise = sum(row['phase'] == 'rise' for row in coverage_skips)
        missing_fall = len(coverage_skips)-missing_rise
        could_veto = any(row['pairs']+missing >= 4 and row['rise']+missing_rise >= 2
                         and row['fall']+missing_fall >= 2
                         and (row['pairs']+missing)/max(1, geometrically_valid) >= .5
                         for row in hypotheses)
        assessable_rise = sum(row['phase'] == 'rise' for row in samples)
        assessable_fall = len(samples)-assessable_rise
        insufficient = assessable_rise < 2 or assessable_fall < 2
        inconclusive = not veto and (insufficient or budget_pairs > 0 or (missing > 0 and could_veto))
        reason = ("connected_comoving_texture" if veto else "source_patch_budget_shortage" if budget_pairs
                  else "insufficient_comparable_phase_pairs" if insufficient
                  else "missing_pixels_could_change_veto" if inconclusive else "passed_fixed_support_rule")
        result = dict(fit=arc.model_dump(), radius_px=radius, valid_pairs=len(samples),
                      status='attached_support' if veto else 'inconclusive' if inconclusive else 'no_attached_support_found',
                      reason=reason, assessable_rise_pairs=assessable_rise,
                      assessable_fall_pairs=assessable_fall,
                      inconclusive=inconclusive, budget_shortage_pairs=budget_pairs,
                      coverage_skips=coverage_skips, missing_pairs_could_flip_veto=could_veto and missing > 0,
                      geometrically_valid_pairs=geometrically_valid, missing_cache_pairs=missing,
                      best_support=best, veto=veto, samples=samples,
                      observed_through_frame=self.last_index, observed_through_t=self.now)
        if not record:
            return result
        self.results[key] = result
        if len(self.results) > 256:
            self.results.pop(next(iter(self.results)))
        self.evaluations.append(result)
        self.evaluation_count += 1
        return result
