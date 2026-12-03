"""A claimed motion rank only counts when its supplied review agrees with source evidence."""

from copy import deepcopy

import pytest

from juggletrack.eval.seed_chain_evidence import seed_inputs


@pytest.fixture
def evidence():
    gallery = dict(
        source_sha256="a" * 64,
        width=120,
        height=80,
        clock="native",
        timestamp_mode="pts",
        source_pts_offset_s=3.0,
        frames=[],
    )
    frames = [
        dict(frame_idx=i, t=i * 0.04, source_pts_s=3 + i * 0.04, frame_rgb_sha256=str(i + 1) * 64)
        for i in range(3)
    ]
    gallery["frames"] = deepcopy(frames)
    boxes = [[20, 20, 32, 32], [24, 20, 36, 32], [28, 20, 40, 32]]
    for f, b in zip(frames[:2], boxes):
        f["box_px"] = b
    review = dict(
        gallery,
        schema_version=1,
        kind="seed_motion_candidate_review",
        previous_region_sha256="b" * 64,
        seed_region_sha256="c" * 64,
        frames=frames,
        candidates=[dict(box_px=boxes[2], ordinary_rank=1)],
    )
    track = dict(
        seed_origin="source_region",
        seed_box_px=boxes[2],
        seed_region_sha256="d" * 64,
        seed=dict(frame_idx=2, x=34 / 120, y=26 / 80, w=12 / 120, h=12 / 80),
        frames=[deepcopy(frames[2])],
        seed_selection=dict(
            method="reviewed_motion_candidate", motion_review_sha256="e" * 64, candidate_rank=1
        ),
    )
    return (
        track,
        {"e" * 64: review},
        gallery,
        {f["frame_idx"]: f["frame_rgb_sha256"] for f in frames},
    )


def test_motion_inputs_bind_selection_and_both_guide_regions(evidence):
    meta, entries = seed_inputs(*evidence)
    assert meta == dict(
        kind="motion_candidate",
        review_sha256="e" * 64,
        candidate_rank=1,
        ordinary_rank=1,
        motion_rank=1,
    )
    assert [(e["sha256"], e["frame_idx"]) for e in entries] == [
        ("d" * 64, 2),
        ("b" * 64, 0),
        ("c" * 64, 1),
    ]


def test_detached_previous_guide_can_precede_gallery(evidence):
    track, reviews, gallery, cache = evidence
    gallery["frames"] = gallery["frames"][1:]
    del cache[0]
    assert seed_inputs(track, reviews, gallery, cache)[0]["kind"] == "motion_candidate"


@pytest.mark.parametrize(
    "fault",
    [
        "no_review",
        "rank999",
        "rank_bool",
        "ordinary_bool",
        "duplicate_ordinary",
        "source",
        "future",
        "time",
        "rgb",
        "missing_cache",
        "candidate_box",
        "seed_box",
        "guide_box",
        "digest_reuse",
        "guide_digest",
        "type",
    ],
)
def test_forged_or_inconsistent_motion_evidence_fails(evidence, fault):
    track, reviews, gallery, cache = evidence
    review = reviews["e" * 64]
    if fault == "no_review":
        reviews.clear()
    elif fault == "rank999":
        track["seed_selection"]["candidate_rank"] = 999
    elif fault == "rank_bool":
        track["seed_selection"]["candidate_rank"] = True
    elif fault == "ordinary_bool":
        review["candidates"][0]["ordinary_rank"] = True
    elif fault == "duplicate_ordinary":
        review["candidates"].append(deepcopy(review["candidates"][0]))
    elif fault == "source":
        review["source_sha256"] = "f" * 64
    elif fault == "future":
        review["frames"][2]["frame_idx"] = 3
    elif fault == "time":
        review["frames"][0]["t"] += 0.01
    elif fault == "rgb":
        review["frames"][0]["frame_rgb_sha256"] = "f" * 64
    elif fault == "missing_cache":
        del cache[0]
    elif fault == "candidate_box":
        review["candidates"][0]["box_px"] = [29, 20, 41, 32]
    elif fault == "seed_box":
        track["seed"]["x"] += 0.1
    elif fault == "guide_box":
        review["frames"][0]["box_px"] = [0, 0, 1, 1]
    elif fault == "digest_reuse":
        review["previous_region_sha256"] = review["seed_region_sha256"]
    elif fault == "guide_digest":
        review["previous_region_sha256"] = "bogus"
    elif fault == "type":
        review["frames"][0] = None
    with pytest.raises(ValueError):
        seed_inputs(track, reviews, gallery, cache)


def test_legacy_and_manual_inputs_remain_distinct(evidence):
    track, reviews, gallery, cache = evidence
    del track["seed_selection"]
    assert seed_inputs(*evidence)[0] == dict(kind="source_region")
    del track["seed_origin"]
    assert seed_inputs(*evidence) == (dict(kind="unspecified"), [])
    track["seed_row"] = 0
    with pytest.raises(ValueError):
        seed_inputs(*evidence)
    track["detections_sha256"] = "c" * 64
    assert seed_inputs(*evidence) == (
        dict(kind="detector", seed_row=0, detections_sha256="c" * 64),
        [],
    )
    track["seed_row"] = False
    with pytest.raises(ValueError):
        seed_inputs(*evidence)


def test_exported_rank_uses_ordinary_rank_not_review_order(evidence):
    track, reviews, gallery, cache = evidence
    review = reviews["e" * 64]
    review["candidates"][0]["ordinary_rank"] = 2
    review["candidates"].append(dict(box_px=[50, 20, 62, 32], ordinary_rank=1))
    track["seed_selection"]["candidate_rank"] = 2
    meta, _ = seed_inputs(*evidence)
    assert meta["candidate_rank"] == meta["ordinary_rank"] == 2
    assert meta["motion_rank"] == 1
    track["seed_selection"]["candidate_rank"] = 1
    with pytest.raises(ValueError, match="box differs"):
        seed_inputs(*evidence)


def test_unchosen_review_still_exposes_both_inputs(evidence):
    from juggletrack.eval.seed_chain_evidence import guide_inputs

    _, reviews, gallery, cache = evidence
    review = reviews["e" * 64]
    assert [r["frame_idx"] for r in guide_inputs(review, 2, gallery, cache)] == [0, 1]
    review["candidates"] = []
    review["tracker_status"] = "abstained_no_pixel_component"
    assert len(guide_inputs(review, 2, gallery, cache)) == 2


def test_unchosen_clock_gap_is_valid_only_without_candidates(evidence):
    from juggletrack.eval.seed_chain_evidence import guide_inputs

    track, reviews, gallery, cache = evidence
    review = reviews["e" * 64]
    for frame in [review["frames"][2], gallery["frames"][2]]:
        frame.update(t=0.24, source_pts_s=3.24)
    with pytest.raises(ValueError, match="clock gap"):
        guide_inputs(review, 2, gallery, cache)
    review.update(candidates=[], tracker_status="abstained_clock_gap")
    assert len(guide_inputs(review, 2, gallery, cache)) == 2
    with pytest.raises(ValueError, match="clock limits"):
        seed_inputs(track, reviews, gallery, cache)
    review["tracker_status"] = "abstained_no_pixel_component"
    with pytest.raises(ValueError, match="clock gap"):
        guide_inputs(review, 2, gallery, cache)


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate_rank",
        "boolean_rank",
        "not_list",
        "wrong_rgb",
        "same_digest",
        "bad_box",
        "future",
        "bad_time",
        "huge_time",
    ],
)
def test_unchosen_review_validation(evidence, fault):
    from juggletrack.eval.seed_chain_evidence import guide_inputs

    _, reviews, gallery, cache = evidence
    review = reviews["e" * 64]
    if fault == "duplicate_rank":
        review["candidates"].append(deepcopy(review["candidates"][0]))
    elif fault == "boolean_rank":
        review["candidates"][0]["ordinary_rank"] = True
    elif fault == "not_list":
        review["candidates"] = {}
    elif fault == "wrong_rgb":
        review["frames"][0]["frame_rgb_sha256"] = "f" * 64
    elif fault == "same_digest":
        review["previous_region_sha256"] = review["seed_region_sha256"]
    elif fault == "bad_box":
        review["frames"][0]["box_px"] = [0, 0, 1, 1]
    elif fault == "future":
        review["frames"][2]["frame_idx"] = 3
    elif fault == "bad_time":
        review["frames"][0]["t"] = float("nan")
    elif fault == "huge_time":
        review["frames"][0]["t"] = 10**1000
    with pytest.raises(ValueError):
        guide_inputs(review, 2, gallery, cache)
