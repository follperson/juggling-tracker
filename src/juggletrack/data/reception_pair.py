"""Opt-in schematic capture/edge-miss pair; never a real-hand accuracy metric.

Unlike the historical cascade generator this fixture has a visible moving palm,
closing support finger, downward carry, release, and a ballistic floor bounce.
Run ``python -m juggletrack.data.reception_pair --out NEW_PRIVATE_DIRECTORY``.
Add ``--two-height --fps 15`` for matched high retention/slip with a lower
retained reception. The slip follows 200 ms of support before free release.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from juggletrack.data.review import _source_frame_pts
from juggletrack.data.synthetic import SceneConfig, _encode_video, render_frame
from juggletrack.pipeline.offline import save_detections_jsonl
from juggletrack.pipeline.source_binding import sha256_file
from juggletrack.types import Detection

ARRIVAL_S = 1.
RELEASE_S = 2.
SLIP_S = 1.2
GRAVITY = .7  # image heights/s²; y points down
FLOOR_Y = .9
ARRIVAL_Y = .48
ARRIVAL_VY = .55
RESTITUTION = .45


def _hermite(t, duration, y0, y1, v0, v1):
    s = t / duration
    return ((2*s**3-3*s**2+1)*y0 + (s**3-2*s**2+s)*duration*v0
            + (-2*s**3+3*s**2)*y1 + (s**3-s**2)*duration*v1)


def carry_y(t: float) -> float:
    """Position and velocity join continuously at arrival, bottom, and launch."""
    u = t - ARRIVAL_S
    if u <= .6:
        return _hermite(u, .6, ARRIVAL_Y, .75, ARRIVAL_VY, 0.)
    return _hermite(u-.6, .4, .75, .60, 0., -.75)


def floor_impacts(end: float, *, height_offset: float = 0.) -> list[tuple[float, float]]:
    """Exact continuous impact time and outgoing speed, including later bounces."""
    delay = (-ARRIVAL_VY + math.sqrt(ARRIVAL_VY**2
             + 2*GRAVITY*(FLOOR_Y-ARRIVAL_Y-height_offset))) / GRAVITY
    t = ARRIVAL_S + delay
    speed = RESTITUTION * (ARRIVAL_VY + GRAVITY*delay)
    impacts = []
    while t <= end:
        impacts.append((t, speed))
        t += 2*speed/GRAVITY
        speed *= RESTITUTION
        if speed < 1e-5:  # finite settling, avoiding a Zeno loop
            break
    return impacts


def reception_state(t: float, outcome: str, *, height_offset: float = 0.) -> dict:
    if outcome not in {"capture", "miss"} or not math.isfinite(t) or t < 0:
        raise ValueError("require capture/miss and a finite nonnegative clock")
    u = t - ARRIVAL_S
    x = .60 - .10*u  # same horizontal ingress and follow-through in both scenes
    incoming = ARRIVAL_Y + height_offset + ARRIVAL_VY*u + .5*GRAVITY*u*u
    phase = "airborne"
    if t < ARRIVAL_S:
        y = incoming
    elif outcome == "capture":
        if t < RELEASE_S:
            y, phase = carry_y(t) + height_offset, "held"
        else:
            v = t - RELEASE_S
            y = .60 + height_offset - .75*v + .5*GRAVITY*v*v
    else:
        y, phase = incoming, "falling"
        impacts = floor_impacts(t, height_offset=height_offset)
        if impacts:
            impact, speed = impacts[-1]
            v = t - impact
            y = FLOOR_Y - speed*v + .5*GRAVITY*v*v
            phase = "floor_bounce"
    # A lowered hand follows exactly the same path in both conditions.
    hand_y = (.5 if t < ARRIVAL_S else
              carry_y(t) + .02 if t < RELEASE_S else .62) + height_offset
    return dict(ball_xy=[x, y], palm_xy=[x+.05, hand_y], phase=phase,
                support=outcome == "capture" and ARRIVAL_S <= t < RELEASE_S)


def _hand(background, state, width, height):
    """Schematic palm and support digit; drawn behind the visible ball raster.

    The prop passes just outside the open palm's left edge. Capture closes a
    left digit underneath it; the miss leaves that edge open. This idealized
    contact impulse is not a biomechanical simulation or an occlusion fixture.
    """
    image = background.copy()
    x, y = state["palm_xy"]
    cx, cy = round(x*width), round(y*height)
    skin = (135, 170, 215)
    cv2.line(image, (cx+16, cy+15), (cx+33, min(height-1, cy+95)), skin, 18)
    cv2.ellipse(image, (cx, cy+10), (15, 10), 0, 0, 360, skin, -1)
    cv2.line(image, (cx+12, cy+8), (cx+19, cy-21), skin, 6)
    if state["support"]:
        bx, by = state["ball_xy"]
        # support finger touches the bottom of a radius-ten ball
        cv2.line(image, (cx-8, cy+9), (round(bx*width), round(by*height)+13), skin, 6)
    else:
        cv2.line(image, (cx-10, cy+7), (cx-15, cy-23), skin, 6)
    return image


def _slip_launch() -> tuple[float, float]:
    s, duration = (SLIP_S-ARRIVAL_S)/.6, .6
    velocity = ((6*s*s-6*s)*ARRIVAL_Y/duration
                + (3*s*s-4*s+1)*ARRIVAL_VY
                + (-6*s*s+6*s)*.75/duration)
    return carry_y(SLIP_S)-.12, velocity


def slip_impacts(end: float) -> list[tuple[float, float]]:
    """Floor impacts after the high prop leaves a moving support finger."""
    y, vy = _slip_launch()
    delay = (-vy + math.sqrt(vy*vy + 2*GRAVITY*(FLOOR_Y-y)))/GRAVITY
    t, speed = SLIP_S+delay, RESTITUTION*(vy+GRAVITY*delay)
    impacts = []
    while t <= end:
        impacts.append((t, speed))
        t += 2*speed/GRAVITY
        speed *= RESTITUTION
        if speed < 1e-5:
            break
    return impacts


def two_height_state(t: float, outcome: str) -> list[dict]:
    """Matched high arrival plus a lower retained reception on the other hand.

    Both scenes have the same two palm paths. Only the high prop's contact
    support changes; the low prop stays attached during its downward carry.
    Coordinates are scripted normalized image geometry, not measured pose.
    """
    if outcome not in {"capture", "miss"}:
        raise ValueError("require capture/miss")
    high = reception_state(t, "capture", height_offset=-.12)
    if outcome == "miss" and t >= SLIP_S:
        y, vy = _slip_launch()
        u = t-SLIP_S
        high.update(phase="slipping", support=False)
        high["ball_xy"][1] = y + vy*u + .5*GRAVITY*u*u
        impacts = slip_impacts(t)
        if impacts:
            impact, speed = impacts[-1]
            u = t-impact
            high["ball_xy"][1] = FLOOR_Y-speed*u+.5*GRAVITY*u*u
            high["phase"] = "floor_bounce"
    low = reception_state(t, "capture", height_offset=.10)
    low["ball_xy"][0] = 1 - low["ball_xy"][0]
    low["palm_xy"][0] = 1 - low["palm_xy"][0]
    return [dict(ball_id=1, hand_id="high", **high),
            dict(ball_id=2, hand_id="low", **low)]


def generate_reception_pair(out: Path, *, fps: int = 30, two_height: bool = False) -> dict:
    """Render fixed controlled pair, read encoded PTS, export truth and replay boxes."""
    if type(fps) is not int or fps not in (15, 30):
        raise ValueError("fps must be 15 or 30")
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("use a new or empty private output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staged = Path(temp) / "pair"
        summaries = _render_pair(staged, fps=fps, two_height=two_height)
        staged.replace(out)
    return summaries


def _render_pair(out: Path, *, fps: int = 30, two_height: bool = False) -> dict:
    config = SceneConfig(width=640, height=480, fps=fps, frames=3*fps, radius=10,
                         clutter=0, noise=0, video=True)
    summaries = {}
    for outcome in ("capture", "miss"):
        scene = out / outcome
        for folder in ("images", "masks"):
            (scene / folder).mkdir(parents=True, exist_ok=True)
        images, annotations, truth = [], [], []
        background = np.full((480, 640, 3), (55, 55, 55), dtype=np.uint8)
        cv2.line(background, (0, round(FLOOR_Y*480)+10), (639, round(FLOOR_Y*480)+10),
                 (150, 150, 150), 2)
        for i in range(config.frames):
            props = two_height_state(i/config.fps, outcome) if two_height else []
            state = props[0] if props else reception_state(i/config.fps, outcome)
            hand = _hand(background, state, config.width, config.height)
            if props:
                hand = _hand(hand, props[1], config.width, config.height)
            positions = {1: tuple(state["ball_xy"]), 2: (.23, .7), 3: (.28, .7)}
            if props:
                positions[2] = tuple(props[1]["ball_xy"])
            # The third prop stays held; the single-height fixture holds both extras.
            cv2.ellipse(hand, (163, 350), (32, 8), 0, 0, 360, (135, 170, 215), -1)
            frame, mask, labels = render_frame(hand, positions, radius=config.radius)
            stem = f"frame_{i:06d}"
            for dest, pixels in ((scene/'images'/f'{stem}.jpg', frame),
                                 (scene/'masks'/f'{stem}.png', mask)):
                if not cv2.imwrite(str(dest), pixels):
                    raise OSError(f"could not write {dest}")
            images.append(dict(id=i+1, frame_idx=i, file_name=f'{stem}.jpg',
                               width=640, height=480, mask_file=f'masks/{stem}.png'))
            focal = {k: v for k, v in state.items() if k not in {"ball_id", "hand_id"}}
            truth.append(dict(frame_idx=i, **focal, ball_id=1,
                              other_balls=[dict(ball_id=2,
                                                phase=props[1]['phase'] if props else 'held'),
                                           dict(ball_id=3, phase='held')]))
            if props:
                truth[-1]['props'] = props
            for label in labels:
                annotations.append(dict(id=len(annotations)+1, image_id=i+1,
                                        category_id=1, iscrowd=0, **label))
        _encode_video(scene, config, images)
        pts = _source_frame_pts(scene/'scene.mp4')
        if len(pts) != config.frames:
            raise ValueError("encoded frame count differs from the rendered truth")
        detections = []
        for i, image in enumerate(images):
            image['t'] = pts[i]-pts[0]
            truth[i].update(t=image['t'], source_pts_s=pts[i])
            if abs(image['t']-i/config.fps) > 1e-5:
                raise ValueError("encoder clock differs from physics sampling clock")
        for a in annotations:
            i = a['image_id']-1
            x, y, w, h = a['bbox']
            detections.append(Detection(frame_idx=i, t=images[i]['t'], x=(x+w/2)/640,
                                        y=(y+h/2)/480, w=w/640, h=h/480))
        save_detections_jsonl(detections, scene/'detections.jsonl')
        (scene/'annotations.json').write_text(json.dumps(dict(images=images,
            annotations=annotations, categories=[dict(id=1, name='ball')]), indent=2)+'\n')
        events = [dict(kind='catch' if outcome == 'capture' else 'miss', t=ARRIVAL_S,
                       first_frame=fps, ball_id=1)]
        if outcome == 'capture':
            events.append(dict(kind='release', t=RELEASE_S, first_frame=2*fps, ball_id=1))
        else:
            events += [dict(kind='floor_impact', t=t, first_frame=math.ceil(t*fps), ball_id=1)
                       for t, speed in (slip_impacts((config.frames-1)/fps) if two_height
                                        else floor_impacts((config.frames-1)/fps))]
        if two_height:
            if outcome == "miss":
                events.append(dict(kind="slip_release", t=SLIP_S,
                                   first_frame=math.ceil(SLIP_S*fps), ball_id=1))
            events += [dict(kind="catch", t=ARRIVAL_S, first_frame=fps, ball_id=2),
                       dict(kind="release", t=RELEASE_S, first_frame=2*fps, ball_id=2)]
        manifest = dict(schema_version=1, synthetic=True, fixture='reception_pair',
            outcome=outcome,
            config=config.__dict__, video_sha256=sha256_file(scene/'scene.mp4'),
            events=events, gravity=GRAVITY, restitution=RESTITUTION,
            clock='session_seconds_zero_at_first_source_pts',
            timestamp_mode='ffprobe_frame_pts_no_fallback',
            limitations='scripted schematic palm/digit; ideal contact impulse; no real-hand claim')
        if two_height:
            events.sort(key=lambda event: event['t'])
            manifest['variant'] = 'two_height'
            y, vy = _slip_launch()
            manifest['two_height_physics'] = dict(
                contact_s=ARRIVAL_S, high_y=ARRIVAL_Y-.12, low_y=ARRIVAL_Y+.10,
                slip_s=SLIP_S, slip_y=y, slip_vy=vy, slip_vx=-.10,
                retained_release_s=RELEASE_S, coordinates='normalized_image_y_down',
                reception_outcome='high failed retention after brief support' if outcome == 'miss'
                else 'both retained through downward carry')
        (scene/'truth.json').write_text(json.dumps(dict(frames=truth), indent=2)+'\n')
        (scene/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        summaries[outcome] = manifest
    (out/'pair.json').write_text(json.dumps(summaries, indent=2)+'\n')
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fps', type=int, choices=(15, 30), default=30)
    parser.add_argument('--two-height', action='store_true',
                        help='High retained/slipped prop and simultaneous lower retained prop')
    args = parser.parse_args()
    generate_reception_pair(args.out, fps=args.fps, two_height=args.two_height)


if __name__ == '__main__':
    main()
