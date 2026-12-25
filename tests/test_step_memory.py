"""What live analysis remembers between windows must be what it would compute."""
import dataclasses
from collections import Counter
from contextlib import contextmanager
from itertools import combinations
from typing import get_args

import numpy as np
import pytest
from pydantic import BaseModel

from juggletrack.analyze import AnalyzeConfig, analyze_detections
from juggletrack.arcs import extract, fit
from juggletrack.arcs.fit import record_members
from juggletrack.detect.cluster import cluster_detections
from juggletrack.events import missed
from juggletrack.pipeline import realtime
from juggletrack.pipeline.realtime import RealtimeAnalyzer, RealtimeConfig
from juggletrack.sim import simulate_cascade
from juggletrack.step_memory import UNKNOWN, StepMemory, step_memory
from juggletrack.types import Detection

_FPS = 30.0


def _frames(seed, **options):
    """A cascade with noise, missing boxes, false boxes, doubled boxes and an
    object at rest, one list of boxes a frame."""
    rng = np.random.default_rng(seed)
    dets = simulate_cascade(
        n_throws=16, fps=_FPS, noise=0.004, dropout=0.1, false_positives_per_frame=0.4,
        seed=seed, **options,
    ).detections
    frames = [[] for _ in range(max(d.frame_idx for d in dets) + 1)]
    for d in dets:
        frames[d.frame_idx].append(d)
        if rng.random() < 0.2:
            frames[d.frame_idx].append(d.model_copy(update={
                "x": d.x + rng.normal(0, 0.004), "confidence": rng.uniform(0.1, 0.9)}))
    for i, frame in enumerate(frames):
        frame.append(Detection(frame_idx=i, t=i / _FPS, x=0.93, y=0.55, w=0.03, h=0.05, confidence=0.4))
    return frames


_DROP = _frames(5, drop_at_throw=9, continue_after_drop=True)
_CLEAN = _frames(6)
# Every ball again beside itself: first a second ball that is seen as surely as the
# first, later a shadow that is not. The simulation gives its boxes no size.
_DOUBLED = [
    [ball.model_copy(update={"w": 0.03, "h": 0.05, "x": ball.x + apart, "confidence": ball.confidence * sure})
     for ball in frame for apart, sure in ((0.0, 1.0), (0.05, 1.0 if i < len(_CLEAN) / 2 else 0.4))]
    for i, frame in enumerate(_CLEAN)
]


def _bits(value):
    """``value`` in a form that is equal only if every number in it is, to the last bit."""
    if isinstance(value, np.ndarray):
        return value.tobytes()
    if isinstance(value, float):
        return float(value).hex()
    if isinstance(value, BaseModel):
        # JSON holds every float to the last bit, but not the points of an arc.
        points = [getattr(m, "_members", None) for m in (value, *getattr(value, "arcs", ()))]
        return type(value).__name__, value.model_dump_json(), points
    if dataclasses.is_dataclass(value):
        return _bits({f.name: getattr(value, f.name) for f in dataclasses.fields(value)})
    if isinstance(value, dict):
        return {k: _bits(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_bits(v) for v in value]
    return value


@pytest.fixture
def replay(monkeypatch):
    """``replay((analyzer, frames), ...)`` feeds the analyzers in turns. For each
    it returns the bits of every window's session and of every state."""
    log = None
    analyze = realtime.analyze_detections

    def recorded(*args, **options):
        session = analyze(*args, **options)
        log.append(_bits(session))
        return session

    monkeypatch.setattr(realtime, "analyze_detections", recorded)

    def run(*pairs):
        nonlocal log
        logs = [[] for _ in pairs]
        for i in range(max(len(frames) for _, frames in pairs)):
            for (analyzer, frames), log in zip(pairs, logs):
                if i < len(frames):
                    log.append(_bits(_untimed(analyzer.feed(frames[i], i / _FPS))))
        for (analyzer, _), log in zip(pairs, logs):
            log.append(_bits(_untimed(analyzer.finalize())))
            log.append(_bits([analyzer.run_records, analyzer.confirmed_drop_times]))
        return logs

    return run


def _untimed(state):
    return state.model_dump(exclude={"last_analysis_ms"})


class _Recomputing(StepMemory):
    """Knows nothing, so every step is computed again, and compares each result
    with the earlier ones that had the same key."""

    def __init__(self):
        super().__init__()
        self.repeats = Counter()
        self._first = {}

    def find(self, key):
        return UNKNOWN

    def keep(self, key, result):
        kind = key[0] if isinstance(key[0], str) else key[0][0]
        bits = _bits(result)
        assert self._first.setdefault(key, bits) == bits, f"two {kind} results for one key"
        self.repeats[kind] += 1


@pytest.mark.parametrize("mode", get_args(RealtimeConfig.model_fields["catch_matching"].annotation))
@pytest.mark.parametrize("frames", [_DROP, _DOUBLED], ids=["drop", "doubled"])
def test_a_remembered_result_is_the_one_a_new_computation_gives(mode, frames, replay):
    config = RealtimeConfig(catch_matching=mode)
    recomputing = RealtimeAnalyzer(config)
    recomputing._memory = _Recomputing()

    remembered, = replay((RealtimeAnalyzer(config), frames))
    computed, = replay((recomputing, frames))

    assert remembered == computed
    assert min(recomputing._memory.repeats[k] for k in ("cluster", "cut", "fit", "union", "fall")) > 20


def test_the_results_of_other_settings_are_not_taken(replay):
    """One memory for analyzers with different settings, fed in turns: each must
    count as if it were alone, so a key names every setting its step reads."""
    configs = [
        RealtimeConfig(),
        RealtimeConfig(catch_matching="paired"),
        RealtimeConfig(analyze=AnalyzeConfig(resid_tol=0.012)),
        RealtimeConfig(analyze=AnalyzeConfig(cluster_merge_dist=0.004)),
    ]
    alone = [replay((RealtimeAnalyzer(c), _DROP))[0] for c in configs]
    assert all(a != b for a, b in combinations(alone, 2))

    together = [RealtimeAnalyzer(c) for c in configs]
    for analyzer in together:
        analyzer._memory = together[0]._memory
    assert replay(*((analyzer, _DROP) for analyzer in together)) == alone


def test_two_analyzers_in_turns_count_as_each_does_alone(replay):
    alone = [replay((RealtimeAnalyzer(), frames))[0] for frames in (_DROP, _CLEAN)]
    assert replay((RealtimeAnalyzer(), _DROP), (RealtimeAnalyzer(), _CLEAN)) == alone
    assert step_memory.get() is None


@contextmanager
def _remembering(memory):
    token = step_memory.set(memory)
    try:
        yield
    finally:
        step_memory.reset(token)


def _changed(rows, row, column, by):
    rows = rows.copy()
    rows[row, column] += by
    return rows


@pytest.fixture(scope="module")
def cloud():
    """The boxes of the clip with the drop in ascending time, and its flights."""
    dets = [d for frame in _DROP for d in frame]
    boxes = np.array(sorted((d.t, d.x, d.y, d.confidence) for d in dets))
    return boxes, extract.extract_arcs(dets)


# One memory for calls that differ in a single thing that the step reads. Each
# must give what it gives without a memory, the first time and the second.

def _assert_same_results(calls):
    memory = StepMemory()
    results = set()
    for step, *args in calls:
        computed = step(*args)
        with _remembering(memory):
            first, second = step(*args), step(*args)
        assert _bits(first) == _bits(second) == _bits(computed)
        results.add(str(_bits(computed)))
    return len(results)


def test_a_frame_is_remembered_for_its_own_boxes():
    frame = [Detection(frame_idx=4, t=0.2, x=0.5 + 0.01 * i, y=0.4, w=0.05, h=0.06, confidence=0.9 - 0.2 * i)
             for i in range(3)]
    frames = [frame, frame[::-1], frame[1:], [*frame, frame[0].model_copy(update={"y": 0.7})]]
    for name in ("frame_idx", "t", "x", "y", "w", "h", "confidence"):
        step = 1 if name == "frame_idx" else 0.003
        other = [d.model_copy(update={name: getattr(d, name) + step}) for d in frame]
        frames += [other, frame[:2] + other[2:]]

    def cluster(boxes, merge_dist):
        return cluster_detections(boxes, merge_dist=merge_dist)

    calls = [(cluster, boxes, merge_dist) for boxes in frames for merge_dist in (0.012, 0.03)]
    assert _assert_same_results(calls) > 20


def test_a_cut_is_remembered_for_its_own_input(cloud):
    boxes, _ = cloud
    calls = []
    for fragment in extract._link_fragments(boxes, 0.18, 0.08):
        rows = boxes[fragment]
        n = len(rows)
        # Gravity decides whether a run that turns sideways at its top is a flight.
        turning = rows.copy()
        turning[:, 1] = 0.5 + 0.1 * np.abs(rows[:, 0] - rows[np.argmin(rows[:, 2]), 0])
        inputs = [rows, turning, rows[1:], rows[:-1], _changed(rows, 0, 2, 0.05),
                  _changed(rows, n // 2, 1, 0.05), _changed(rows, n // 2, 3, -0.05)]
        calls += [(extract._cut_fragment, r, list(range(len(r))), tol, gravity)
                  for r in inputs for tol in (0.005, 0.02) for gravity in (None, 1.0, 5.0)]
        # The same rows elsewhere in a window
        calls.append((extract._cut_fragment, boxes, fragment, 0.02))
    assert _assert_same_results(calls) > 100


def test_a_merge_is_remembered_for_its_own_input(cloud):
    boxes, flights = cloud
    halves = []
    for a in flights:
        middle = (a.t_start + a.t_end) / 2
        halves += [a.model_copy(update={"t_end": middle}), a.model_copy(update={"t_start": middle})]
        halves[-1].cy, halves[-1].cx = a.y_at(middle), a.x_at(middle)
        halves[-1].by = a.vy_at(middle)

    def merge(boxes, arcs, tol, members):
        token = record_members.set(members)
        try:
            return extract._merge_pass(boxes, arcs, tol)
        finally:
            record_members.reset(token)

    moved = boxes + [0, 0, 0.004, 0]
    lifted = [a.model_copy(update={"cy": a.cy + 0.015}) for a in halves]
    calls = [(merge, rows, arcs, tol, members)
             for rows in (boxes, moved, boxes[::2]) for arcs in (halves, lifted)
             for tol in (0.004, 0.01, 0.02) for members in (False, True)]
    assert _assert_same_results(calls) == len(calls)

    with _remembering(StepMemory()):
        first, second = (extract._merge_pass(boxes, halves, 0.02) for _ in range(2))
    assert len(first) < len(halves)
    assert not {id(a) for a in first} & {id(a) for a in second} - {id(a) for a in halves}


def test_two_flights_side_by_side_are_judged_again_in_each_window():
    """The size of the boxes and their confidence are no part of a flight, and they
    can be others in the next window."""
    def pair(apart, sure=0.9, size=(0.02, 0.035)):
        return [Detection(frame_idx=i, t=i / _FPS, x=0.5 + x, y=0.4 + 5 * (i / _FPS - 0.25) ** 2,
                          w=size[0], h=size[1], confidence=c)
                for i in range(16) for x, c in ((0, 0.9), (apart, sure))]

    def flights(dets):
        return [fit.fit_arc(np.array([(d.t, d.x, d.y, 0.9) for d in dets[ball::2]])) for ball in (0, 1)]

    def merge(ball):
        dets = pair(0.04)
        boxes = np.array([(d.t, d.x, d.y, d.confidence) for d in dets])
        return extract._merge_pass(boxes, flights(dets), 0.02, ball=ball)

    def dedup(**boxes):
        dets = pair(0.08, **boxes)
        kept = extract.without_shadows(flights(pair(0.08)), dets)
        return extract.dedup_parallel_arcs(kept, ball=extract.ball_box(dets))

    sizes, seen = (None, (0.02, 0.035), (0.05, 0.09)), ({}, {"sure": 0.4}, {"size": (0.06, 0.1)})
    assert [len(merge(ball)) for ball in sizes] == [1, 2, 1]
    assert [len(dedup(**boxes)) for boxes in seen] == [2, 1, 1]
    calls = [(merge, ball) for ball in sizes] + [(lambda b: dedup(**b), boxes) for boxes in seen]
    _assert_same_results(calls + calls[::-1])
    _assert_same_results([(merge, ball) for ball in sizes[1:] + sizes])


def test_a_fall_is_remembered_for_its_own_input(cloud):
    def fall_after(arc, arcs, rows, gravity, tol, join):
        return missed._fall_after(arc, arcs, rows, gravity, tol, join_short_falls=join)

    boxes, flights = cloud
    calls = []
    for a in flights:
        others = [b for b in flights if b is not a]
        # A flight cut short leaves the rest of its own path to be found.
        short = a.model_copy(update={"t_end": a.t_end - 0.25})
        aside = short.model_copy(update={"cx": a.cx + 0.03})
        calls += [(fall_after, arc, arcs, rows, gravity, tol, join)
                  for arc in (short, aside)
                  for arcs in ([arc, *others], [arc.model_copy(), a.model_copy(update={"id": 99}), *others])
                  for rows in (boxes, boxes[7:], boxes + [0, 0.003, 0, 0])
                  for gravity in (2.0, 2.4) for tol in (0.02, 0.05) for join in (False, True)]
    assert _assert_same_results(calls) > 100


def test_a_whole_analysis_between_two_windows_is_apart(replay):
    """The same boxes as the live window's, so a shared memory would be used."""
    alone, = replay((RealtimeAnalyzer(), _DROP))
    dets = [d for frame in _DROP for d in frame]
    whole = _bits(analyze_detections(dets))
    analyzer = RealtimeAnalyzer()
    memory = analyzer._memory

    class Interrupted:
        """The analyzer, with a whole analysis before every 40th frame."""

        fed = 0

        def __getattr__(self, name):
            return getattr(analyzer, name)

        def feed(self, dets_of_frame, t):
            self.fed += 1
            if self.fed % 40 == 0:
                known = dict(memory._window), dict(memory._previous)
                assert _bits(analyze_detections(dets)) == whole
                assert (memory._window, memory._previous) == known
            return analyzer.feed(dets_of_frame, t)

    interrupted, = replay((Interrupted(), _DROP))
    assert interrupted == alone


def test_an_analysis_that_fails_leaves_no_memory_behind(monkeypatch):
    def fail(*args, **options):
        raise RuntimeError("no analysis")

    monkeypatch.setattr("juggletrack.pipeline.realtime.analyze_detections", fail)
    analyzer = RealtimeAnalyzer(RealtimeConfig(cadence_frames=1))
    with pytest.raises(RuntimeError, match="no analysis"):
        analyzer.feed(_CLEAN[0], 0.0)
    assert step_memory.get() is None


def test_live_analysis_fits_most_flights_once(monkeypatch, replay):
    """Every other test passes without a memory, so pin that it saves work."""
    calls = 0
    real = fit._fit

    def counting(arr, arc_id):
        nonlocal calls
        calls += 1
        return real(arr, arc_id)

    monkeypatch.setattr(fit, "_fit", counting)
    replay((RealtimeAnalyzer(), _DROP))
    remembering, calls = calls, 0
    forgetful = RealtimeAnalyzer()
    forgetful._memory = _Recomputing()
    replay((forgetful, _DROP))
    assert remembering < calls / 5


def test_the_memory_holds_no_more_than_two_windows():
    analyzer = RealtimeAnalyzer()
    for i, dets in enumerate(_DROP):
        analyzer.feed(dets, i / _FPS)
    memory = analyzer._memory
    assert memory._window and memory._previous
    quiet = int((analyzer.cfg.window_s + 1) * _FPS)
    for i in range(len(_DROP), len(_DROP) + quiet):
        analyzer.feed([], i / _FPS)
    assert not memory._window and not memory._previous


def test_a_result_is_kept_while_every_other_window_asks_for_it():
    memory = StepMemory()
    computed = []

    def step():
        computed.append(None)

    for _ in range(4):
        memory.recall("key", step)
        memory.recall("key", step)
        memory.next_window()
    assert len(computed) == 1, "None is a result like any other"
    memory.next_window()
    memory.recall("key", step)
    assert len(computed) == 2


def test_a_remembered_fit_is_a_new_arc_each_time():
    """The extractor tells two arcs apart by identity and gives them ids."""
    arr = np.column_stack([np.arange(6) / 30, np.linspace(0.4, 0.5, 6), np.linspace(0, 1, 6) ** 2, np.ones(6)])
    token = step_memory.set(StepMemory())
    try:
        first, second = fit.fit_arc(arr), fit.fit_arc(arr, arc_id=4)
        first.missed_fall_t = 1.0
        third = fit.fit_arc(arr)
    finally:
        step_memory.reset(token)
    assert (first.id, second.id, third.id) == (-1, 4, -1)
    assert third == fit.fit_arc(arr) and third is not first
