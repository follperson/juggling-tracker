"""One-pass prefix appearance enrollment without retaining source images."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import math

from juggletrack.data.color_palette import ALGORITHM, build_palette
from juggletrack.data.flight_enrollment import flight_enrollment_seeds, sample_flight_appearance
from juggletrack.pipeline.live_color import LiveColorRecovery, LiveColorState


class LiveLearningState(LiveColorState):
    color_enrollment_status: str = "calibrating"
    color_calibration_until: float
    color_activation_t: float | None = None


class StreamingColorEnrollment:
    """Cache compact box appearances, then run the shared prefix selector once.

    No frame or crop survives observe(). A rejected appearance stays rejected;
    selecting up to24boxes per flight never substitutes another box after that
    selection. This is the same ordering and sampling policy as enroll-flights.
    """

    def __init__(self, before: float, config):
        if type(before) not in (int, float) or not math.isfinite(before) or before <= 0:
            raise ValueError("learn_colors_for must be finite and positive")
        self.before = float(before)
        self.cfg = config
        self.detections = []
        self.appearances = {}
        self.primary_detections = []
        self.primary_detection_count = 0
        self.primary_events = []
        self.recovery = None
        self.status = "calibrating"
        self.frames = 0
        self.last_t = None
        self.geometry = None
        self.prefix_hash = hashlib.sha256()
        self.receipt = {}
        self.fit_calls = 0

    @staticmethod
    def _key(d):
        return (d.frame_idx, d.t, d.x, d.y, d.w, d.h, d.confidence)

    def primary_confirmation(self, event, arc):
        if self.recovery is not None:
            return self.recovery.primary_confirmation(event, arc)
        if self.status == "calibrating":
            self.primary_events.append((event, arc))
        return True

    def observe(self, image, index, t, detections, *, primary_detections=None):
        if self.status != "calibrating":
            return
        if t > self.before:
            self._finish(t)
            return
        if self.geometry is not None and image.shape != self.geometry:
            raise ValueError("color calibration frame geometry must remain fixed")
        self.geometry = image.shape
        self.frames += 1
        self.last_t = t
        self.prefix_hash.update(image.tobytes())
        self.detections.extend(detections)
        primary = detections if primary_detections is None else primary_detections
        self.primary_detection_count += len(primary)
        self.primary_detections.extend(primary)
        self.primary_detections = [d for d in self.primary_detections
                                   if d.t >= t-self.cfg.window_s]
        for d in detections:
            if d.w <= 0 or d.h <= 0:
                continue
            if d.frame_idx != index or abs(d.t-t) > 1e-5:
                raise ValueError("calibration detection does not match the current source frame and clock")
            appearance = sample_flight_appearance(image, d)
            if appearance is not None:
                self.appearances[self._key(d)] = appearance
        self.primary_events = [(c, a) for c, a in self.primary_events
                               if c.t >= t-self.cfg.window_s-1.]

    def _finish(self, activation_t):
        if self.status != "calibrating":
            return
        self.fit_calls += 1
        arcs, seeds = flight_enrollment_seeds(self.detections)
        selected = defaultdict(list)
        for index, choices in sorted(seeds.items()):
            for aid, detection in choices:
                sampled = self.appearances.get(self._key(detection))
                if sampled is not None:
                    profile, selection = sampled
                    selected[aid].append((index, profile, selection))
        rows = [dict(arc_id=aid, frame_idx=index, t=selection['detection']['t'],
                     profile=profile.model_dump(), **selection)
                for aid, choices in sorted(selected.items()) for index, profile, selection in choices]
        samples = [(index, profile) for _, choices in sorted(selected.items())
                   for index, profile, _ in choices]
        reason = None
        try:
            profiles, groups = build_palette(samples)
        except ValueError as exc:
            profiles, groups = [], []
            reason = str(exc)
        self.status = "active" if profiles else "abstained"
        if profiles:
            self.recovery = LiveColorRecovery(profiles, self.cfg, after=self.before)
            self.recovery.primary = [d for d in self.primary_detections
                                     if d.t >= activation_t-self.cfg.window_s]
            self.recovery.primary_events = list(self.primary_events)
        self.receipt.update(dict(
            schema_version=1, kind="streaming_prefix_flight_appearance_bank",
            status=self.status, before=self.before, boundary="inclusive",
            activation_t=activation_t, clock="live_source_relative_seconds",
            grouping="shared_palette", split_hues=True, broaden=False,
            algorithm={**ALGORITHM, "sampling": "sample_flight_appearance: register_ball default hue width; "
                       ".65 times shorter box dimension; compact component radius; saturation .90/.55 capped255"},
            decoded_prefix_frames=self.frames, observed_end=self.last_t,
            decoded_prefix_bgr_sha256=self.prefix_hash.hexdigest(),
            frame_geometry=None if self.geometry is None else list(self.geometry),
            prefix_detections=len(self.detections),
            primary_prefix_detections=self.primary_detection_count,
            successful_box_appearances=len(self.appearances),
            strong_arcs=[a.model_dump() for a in arcs], samples=rows,
            profiles=[dict(profile=p.model_dump(), sample_indices=indices)
                      for p, indices in zip(profiles, groups)],
            abstained=not profiles, abstention_reason=reason,
            retained_prefix_detections=0, retained_box_appearances=0,
        ))
        self.primary_detections.clear()
        self.detections.clear()
        self.appearances.clear()
        self.primary_events.clear()

    def finalize(self, t):
        if self.status == "calibrating":
            # A stopped calibration does not authorize recovery over its own
            # prefix. Release buffers and report an incomplete abstention.
            self.receipt.update(dict(
                schema_version=1, kind="streaming_prefix_flight_appearance_bank",
                status="incomplete", before=self.before, boundary="inclusive",
                activation_t=None, clock="live_source_relative_seconds",
                decoded_prefix_frames=self.frames, observed_end=self.last_t,
                decoded_prefix_bgr_sha256=self.prefix_hash.hexdigest(),
                prefix_detections=len(self.detections),
                primary_prefix_detections=self.primary_detection_count, profiles=[], abstained=True,
                abstention_reason="source stopped before a frame crossed the calibration cutoff",
                retained_prefix_detections=0, retained_box_appearances=0,
            ))
            self.status = "incomplete"
            self.primary_detections.clear()
            self.detections.clear()
            self.appearances.clear()
            self.primary_events.clear()

    def snapshot(self, state):
        data = state.model_dump()
        if not isinstance(state, LiveColorState):
            data['primary_catches_total'] = state.catches_total
        return LiveLearningState(**{**data, "color_enrollment_status": self.status,
                                  "color_calibration_until": self.before,
                                  "color_activation_t": self.receipt.get('activation_t')})
