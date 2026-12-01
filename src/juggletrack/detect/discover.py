"""Learn conservative color proposals from already witnessed ballistic flights.

This is an optional second video pass, not a trained appearance classifier.
A false accepted trajectory can contaminate registration; exported profiles and
proposals need review. No source names or recording-specific colors are used.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
import math
from collections.abc import Iterable

import numpy as np

from juggletrack.detect.registered import BallProfile, _hue_distance, register_ball
from juggletrack.types import Arc, Detection


def discover_profiles(
    frames: Iterable[tuple[int, float, np.ndarray]],
    detections: list[Detection], arcs: list[Arc],
    *, support_arcs: list[Arc] | None = None,
) -> list[BallProfile]:
    """Register from at least two independent flights, including a counted flight.

    Callers must pass arcs belonging to accepted juggling runs, not every raw fit.
    Only the highest-confidence box near each trajectory in a frame is sampled.
    Slightly enlarge its radius because detector boxes can bound just a colored
    ball surface. Reject mixed/achromatic samples using the regular enrollment
    gates. Tight hue bands and a high saturation floor help separate skin from
    similarly colored props. Static clutter is still rejected by the subsequent
    three-frame motion witness in ``registered_proposals``.
    """
    seeds = defaultdict(list)
    ordered = sorted(detections, key=lambda d: d.t)
    times = [d.t for d in ordered]
    # Bounded independent witnesses keep registration cheap on long recordings.
    # Nearby uncounted fits may supply a color missing from the counted run,
    # but only with directly observed rising and falling ballistic evidence.
    accepted_ids = {a.id for a in arcs}
    extras = []
    for candidate in support_arcs or []:
        if candidate.id in accepted_ids or not _strong_support_arc(candidate):
            continue
        if any(candidate.t_start <= a.t_end+2 and candidate.t_end >= a.t_start-2
               for a in arcs):
            extras.append(candidate)
    eligible = [a for a in [*arcs, *extras] if a.n_points >= 6 and a.rmse <= .02
                and a.duration() >= .15]
    for arc in sorted(eligible, key=lambda a: (-a.n_points, a.rmse, a.t_start, a.id))[:48]:
        by_frame = defaultdict(list)
        for d in ordered[bisect_left(times, arc.t_start):bisect_right(times, arc.t_end)]:
            if (arc.t_start <= d.t <= arc.t_end and d.w > 0 and d.h > 0
                    and math.hypot(d.x-arc.x_at(d.t), d.y-arc.y_at(d.t)) <= .012):
                by_frame[d.frame_idx].append(d)
        representatives = [max(choices, key=lambda d: d.confidence)
                           for choices in by_frame.values()]
        for d in sorted(representatives, key=lambda d: (-d.confidence, d.frame_idx))[:6]:
            seeds[d.frame_idx].append((arc.id, d))
    if len({aid for rows in seeds.values() for aid, _ in rows}) < 2:
        return []
    samples = []
    last_seed = max(seeds)
    for index, _t, image in frames:
        if index > last_seed:
            break
        height, width = image.shape[:2]
        for arc_id, d in seeds.get(index, []):
            radius = round(.65*min(d.w*width, d.h*height))
            try:
                p = register_ball(image, round(d.x*width), round(d.y*height), radius)
            except ValueError:
                continue
            component_radius = _component_radius(
                image, round(d.x*width), round(d.y*height), radius, p)
            p = p.model_copy(update={'radius_fraction': component_radius/min(height, width)})
            # Registration stores .55 of the observed 10th percentile. Here
            # retain .90 to avoid expanding learned prop colors into skin.
            p = p.model_copy(update={
                'saturation_min': min(255., p.saturation_min*(.90/.55)),
            })
            samples.append((arc_id, p))
    sampled_ids = {aid for aid, _ in samples}
    if len(sampled_ids) < 2 or accepted_ids.isdisjoint(sampled_ids):
        return []
    # Deterministic greedy hue/scale modes. Rank by independent trajectory
    # support. A rare color may occur on only one accepted trajectory, but
    # needs three frames; enrollment as a whole requires two independent arcs.
    remaining = list(samples)
    profiles = []
    while remaining and len(profiles) < 6:
        def neighbors(center):
            return [(aid, p) for aid, p in remaining
                    if _hue_distance(p.hue, center.hue) <= 4
                    and .5 <= p.radius_fraction/center.radius_fraction <= 2]

        group, rank = [], (0, 0)
        for _, center in remaining:
            rows = neighbors(center)
            score = len({aid for aid, _ in rows}), len(rows)
            if len(rows) >= 3 and score > rank:
                group, rank = rows, score
        if len(group) < 3:
            break
        values = [p for _, p in group]
        angles = np.array([p.hue for p in values])*2*math.pi/180
        hue = float(np.angle(np.mean(np.exp(1j*angles)))*180/(2*math.pi) % 180)
        width = float(np.clip(np.percentile(
            [_hue_distance(p.hue, hue) for p in values], 90), 4., 8.))
        profiles.append(BallProfile(
            hue=hue, hue_halfwidth=width,
            saturation_min=float(np.median([p.saturation_min for p in values])),
            value_min=float(np.median([p.value_min for p in values])),
            radius_fraction=float(np.median([p.radius_fraction for p in values])),
        ))
        selected = {id(p) for _, p in group}
        remaining = [(aid, p) for aid, p in remaining if id(p) not in selected]
    return profiles


def _component_radius(image, x, y, radius, profile):
    """Recover size when a detector box encloses only a colored surface patch.

    A nearby compact hue component may enlarge enrollment by at most 2x. Crop
    boundary contacts and elongated components cannot inflate the prop size.
    """
    import cv2

    height, width = image.shape[:2]
    extent = 3*radius
    x0, y0 = max(0, x-extent), max(0, y-extent)
    x1, y1 = min(width, x+extent+1), min(height, y+extent+1)
    hsv = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    mask = ((_hue_distance(hsv[:, :, 0].astype(float), profile.hue) <= 4)
            & (hsv[:, :, 1] >= profile.saturation_min*(.90/.55))
            & (hsv[:, :, 2] >= profile.value_min)).astype(np.uint8)*255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    sizes = [float(radius)]
    for (bx, by, bw, bh, area), (cx, cy) in zip(stats[1:], centers[1:]):
        if (min(bw, bh) < 3 or max(bw/bh, bh/bw) > 2 or area/(bw*bh) < .4
                or min(bx, by) == 0 or bx+bw >= x1-x0 or by+bh >= y1-y0
                or math.hypot(cx-(x-x0), cy-(y-y0)) > radius):
            continue
        size = math.sqrt(area/math.pi)
        if radius <= size <= 2*radius:
            sizes.append(size)
    return max(sizes)


def _strong_support_arc(arc: Arc) -> bool:
    if (arc.n_points < 8 or arc.rmse > .008 or arc.duration() < .2
            or arc.ay <= 0 or abs(arc.bx*arc.duration()) < .025):
        return False
    apex = arc.apex_t()
    excursion = max(.01, 2*arc.rmse)
    return (arc.t_start < apex < arc.t_end
            and arc.y_at(arc.t_start)-arc.apex_y() >= excursion
            and arc.y_at(arc.t_end)-arc.apex_y() >= excursion)


def discover_video_proposals(
    video, detections: list[Detection], arcs: list[Arc],
    *, support_arcs: list[Arc] | None = None,
):
    """Return ``(proposals, profiles)`` using two passes of the original video.

    Pass only arcs belonging to accepted juggling runs.
    No model inference, filenames, annotations, or manual color choices enter
    this step. No eligible chromatic flight seeds means an empty result. Keep
    these proposals separate from baseline detections until independently
    validating their flights; foreground skin and held props can still pass.
    """
    from juggletrack.detect.registered import registered_proposals
    from juggletrack.video.reader import VideoReader

    if not arcs or not detections:
        return [], []
    with VideoReader(video) as reader:
        profiles = discover_profiles(reader.frames(), detections, arcs, support_arcs=support_arcs)
    if not profiles:
        return [], []
    with VideoReader(video) as reader:
        proposals = list(registered_proposals(
            reader.frames(), profiles, profile_merge_fraction=.75))
    return proposals, profiles
