"""Automatic enrollment must be grounded in repeated accepted trajectories."""
import cv2
import numpy as np

from juggletrack.detect.discover import discover_profiles
from juggletrack.types import Arc, Detection


def scene(color=(20, 40, 180)):
    frames, detections, arcs = [], [], []
    for aid in range(2):
        start = aid * 10
        arcs.append(Arc(id=aid, t_start=start/30, t_end=(start+8)/30,
                        ay=1., by=0., cy=.3, bx=.5, cx=.2,
                        n_points=9, rmse=.001))
        for j in range(9):
            index, dt = start+j, j/30
            x, y = .2+.5*dt, .3+dt*dt
            image = np.zeros((300, 400, 3), np.uint8)
            cv2.circle(image, (round(x*400), round(y*300)), 12, color, -1)
            frames.append((index, index/30, image))
            detections.append(Detection(frame_idx=index, t=index/30, x=x, y=y,
                                        w=24/400, h=24/300, confidence=.9))
    return frames, detections, arcs


def test_discovers_portable_chromatic_profile_from_two_arcs():
    frames, detections, arcs = scene()
    profiles = discover_profiles(frames, detections, arcs)
    assert len(profiles) == 1
    assert profiles[0].saturation_min > 100
    assert profiles[0].hue_halfwidth == 4
    assert .03 < profiles[0].radius_fraction < .06
    assert profiles == discover_profiles(frames, detections, arcs)


def test_single_trajectory_cannot_enroll_color():
    frames, detections, arcs = scene()
    assert discover_profiles(frames, detections, arcs[:1]) == []


def test_achromatic_props_do_not_silently_create_unrestricted_profile():
    assert discover_profiles(*scene((150, 150, 150))) == []


def test_unrelated_boxes_and_poor_fits_cannot_seed_enrollment():
    frames, detections, arcs = scene()
    unrelated = [d.model_copy(update={'x': .8}) for d in detections]
    assert discover_profiles(frames, unrelated, arcs) == []
    assert discover_profiles(frames, detections, [a.model_copy(update={'rmse': .03})
                                                for a in arcs]) == []


def test_duplicate_boxes_cannot_manufacture_independent_arc_support():
    frames, detections, arcs = scene()
    assert discover_profiles(frames, detections*3, arcs[:1]) == []


def test_rare_color_is_supported_by_multiple_frames_of_one_accepted_arc():
    frames, detections, arcs = scene()
    for index, _t, image in frames:
        if index >= 10:
            # Change the same ball pixels to a distinct chromatic prop.
            foreground = image[:, :, 2] > 0
            image[foreground] = (20, 180, 40)
    profiles = discover_profiles(frames, detections, arcs)
    assert len(profiles) == 2
    assert abs(profiles[0].hue-profiles[1].hue) > 30


def test_optional_support_requires_rising_and_falling_witness():
    from juggletrack.detect.discover import _strong_support_arc

    arc = Arc(id=9, t_start=0., t_end=.3, ay=1., by=-.3, cy=.4,
              bx=.5, cx=.2, n_points=9, rmse=.001)
    assert _strong_support_arc(arc)
    assert not _strong_support_arc(arc.model_copy(update={'by': .1}))
    assert not _strong_support_arc(arc.model_copy(update={'ay': -1.}))
    assert not _strong_support_arc(arc.model_copy(update={'rmse': .02}))
    assert not _strong_support_arc(arc.model_copy(update={'bx': .01}))
    assert not _strong_support_arc(arc.model_copy(update={'n_points': 3}))


def test_support_arc_cannot_enroll_without_nearby_accepted_run():
    frames, detections, arcs = scene()
    accepted = [a.model_copy(update={'t_start': a.t_start+100, 't_end': a.t_end+100})
                for a in arcs]
    assert discover_profiles(frames, detections, accepted, support_arcs=arcs) == []


def test_seed_component_can_recover_undersized_box_without_inflating_clutter():
    from juggletrack.detect.discover import _component_radius
    from juggletrack.detect.registered import register_ball

    image = np.zeros((100, 100, 3), np.uint8)
    cv2.circle(image, (50, 50), 14, (20, 40, 180), -1)
    p = register_ball(image, 50, 50, 8)
    assert 13 <= _component_radius(image, 50, 50, 8, p) <= 15
    image[:] = (20, 40, 180)
    assert _component_radius(image, 50, 50, 8, p) == 8
    image[:] = 0
    cv2.rectangle(image, (30, 47), (70, 53), (20, 40, 180), -1)
    assert _component_radius(image, 50, 50, 8, p) == 8


def test_nearby_flights_cannot_enroll_if_the_counted_flights_have_no_prop_samples():
    frames, dets, arcs = scene()
    supports = [a.model_copy(update={"by": -.26}) for a in arcs]
    for (idx, t, image), d in zip(frames, dets):
        a = supports[idx // 10]
        d.y = a.y_at(t)
        image[:] = 0
        cv2.circle(image, (round(d.x * 400), round(d.y * 300)), 12, (20, 40, 180), -1)
    unrelated = [a.model_copy(update={"id": a.id + 10, "cx": .85}) for a in supports]
    assert discover_profiles(frames, dets, supports)
    assert discover_profiles(frames, dets, unrelated, support_arcs=supports) == []
