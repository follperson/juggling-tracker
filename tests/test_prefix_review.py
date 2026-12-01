import copy

import pytest

from juggletrack.pipeline.prefix_review import PrefixReview, apply_prefix_review


def proposals():
    primary = {"source": "primary"}
    # A supplied saved ledger can already contain supplemental confirmations.
    calibrated = {"source": "supplemental_prefix", "authoritative_baseline": True}
    added = [{"source": "supplemental_prefix", "fit": {"t_start": i},
              "evidence": {"supplemental_frames": [i, i+1, i+2]}} for i in (10, 20)]
    return {"confirmations": [primary, calibrated, *added], "catches_total": 4}


def test_source_review_required_for_each_extra():
    raw = proposals()
    first = apply_prefix_review(raw, {"video": "source-A"})
    assert first["confirmations"] == raw["confirmations"][:2]
    assert first["catches_total"] == 2 and first["supplemental_catches_total"] == 0
    decisions = first["prefix_review"]
    decisions["decisions"][0]["outcome"] = "retained"
    decisions["decisions"][1]["outcome"] = "unretained"
    decisions["review_method"] = "synthetic"
    reviewed = apply_prefix_review(raw, {"video": "source-A"}, PrefixReview.model_validate(decisions))
    assert reviewed["catches_total"] == 3 and reviewed["supplemental_catches_total"] == 1
    assert reviewed["confirmations"][:2] == raw["confirmations"][:2]
    assert reviewed["confirmations"][2]["fit"] == raw["confirmations"][2]["fit"]


@pytest.mark.parametrize("change", ["candidate", "scope", "duplicate", "method"])
def test_inconsistent_reviews_are_rejected(change):
    raw = proposals()
    scope = {"video": "source-A"}
    decisions = copy.deepcopy(apply_prefix_review(raw, scope)["prefix_review"])
    decisions["decisions"][0]["outcome"] = "retained"
    if change != "method":
        decisions["review_method"] = "model_assisted"
    if change == "candidate":
        raw["confirmations"][2]["fit"]["t_start"] += 5
    if change == "scope":
        scope["video"] = "source-B"
    if change == "duplicate":
        decisions["decisions"].append(decisions["decisions"][0])
    with pytest.raises(ValueError):
        apply_prefix_review(raw, scope, PrefixReview.model_validate(decisions))


def test_supported_slip_is_not_automatically_a_catch(tmp_path):
    from juggletrack.data.reception_pair import generate_reception_pair
    from juggletrack.pipeline.anchored_prefix import _propose_anchored_prefix
    from juggletrack.pipeline.offline import load_detections_jsonl
    from juggletrack.sim import simulate_cascade

    scene = tmp_path / "two-heights"
    generate_reception_pair(scene, fps=15, two_height=True)
    # The higher prop slips. The later intact cascade supplies two genuine anchors.
    early = load_detections_jsonl(scene / "miss" / "detections.jsonl")
    later = simulate_cascade(n_throws=12, fps=15, noise=0, dropout=0, seed=1)
    primary = [d.model_copy(update={"t": d.t + 3, "frame_idx": d.frame_idx + 45})
               for d in later.detections]
    frames = [(i, i / 15) for i in range(1 + max(d.frame_idx for d in primary))]
    proposed = _propose_anchored_prefix(primary, early, frames)
    result = apply_prefix_review(proposed, {"scene": "two-heights-slip"})
    assert len(result["prefix_candidates"]) == 1
    assert result["supplemental_catches_total"] == 0
    assert result["catches_total"] == result["primary_state"]["catches_total"] == 12
