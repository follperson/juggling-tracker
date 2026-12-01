"""Apply source review to prefix proposals before including them in a catch count."""
from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PrefixDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    outcome: Literal["unreviewed", "retained", "unretained", "uncertain"]


class PrefixReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    review_method: Literal["human", "model_assisted", "synthetic"] | None = None
    decisions: list[PrefixDecision]


def _digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def apply_prefix_review(report: dict, input_hashes: dict[str, str], review: PrefixReview | None = None) -> dict:
    """Keep the authoritative count and credit only individually reviewed retained flights."""
    input_id = _digest(input_hashes)
    decisions = {}
    if review is not None:
        if review.input_id != input_id:
            raise ValueError("prefix review belongs to different inputs")
        for decision in review.decisions:
            if decision.candidate_id in decisions:
                raise ValueError("duplicate candidate in prefix review")
            if decision.outcome != "unreviewed" and review.review_method is None:
                raise ValueError("supply review_method for reviewed decisions")
            decisions[decision.candidate_id] = decision.outcome

    confirmed = []
    candidates = []
    review_rows = []
    retained = 0
    for row in report["confirmations"]:
        if row.get("authoritative_baseline") or row["source"] != "supplemental_prefix":
            confirmed.append(row)
            continue
        candidate_id = _digest([input_id, row["fit"], row["evidence"]])
        outcome = decisions.pop(candidate_id, "unreviewed")
        candidate = {**row, "candidate_id": candidate_id, "review_outcome": outcome}
        candidates.append(candidate)
        review_rows.append({"candidate_id": candidate_id, "outcome": outcome})
        if outcome == "retained":
            confirmed.append(candidate)
            retained += 1
    if decisions:
        raise ValueError("prefix review references a candidate absent from this replay")
    return {
        **report,
        "schema_version": 1,
        "catches_total": len(confirmed),
        "supplemental_catches_total": retained,
        "confirmations": confirmed,
        "prefix_candidates": candidates,
        "prefix_review": {"input_id": input_id, "review_method": review.review_method if review else None,
                          "decisions": review_rows},
    }
