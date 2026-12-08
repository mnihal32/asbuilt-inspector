"""Final outcome per part: the edge pipeline decides, the classical inspector is a second opinion.

Decision D1a, one-way (option B, chosen after the stress test): the second opinion only acts when the
edge pipeline says Present and it says Missing; the part then becomes Needs Review. Its "Present" is not
used to overturn a Missing call: its contrast evidence also fires on a neighbouring part's edges (erase a
bolt head and the washer's edge ring remains), so it called 7 of 17 erased parts present in the stress
test. An unsure or absent second opinion changes nothing.
Decision D3a: a call within one measured sigma of flipping (certainty "review") is Needs Review.
"""
from __future__ import annotations

import numpy as np

PRESENT, MISSING, NEEDS_REVIEW, NOT_INSPECTABLE = "Present", "Missing", "Needs Review", "Not Inspectable"
OUTCOMES = (PRESENT, MISSING, NEEDS_REVIEW, NOT_INSPECTABLE)


def outcome_of(status: str, certainty: str | None, appearance_only: bool = False) -> tuple[str, str]:
    """(outcome, rule) from the edge pipeline's status and its certainty word.

    appearance_only: a Present call whose outline also matches with the part erased, so only the
    optional DINOv2 appearance check (--deep) vouches for it. Appearance has no measured noise band,
    so such a call goes to review rather than being reported with a certainty it does not have."""
    if status == "not_visible":
        return NOT_INSPECTABLE, "not in this camera view"
    if status in ("unconfirmed", "suspect"):
        return NEEDS_REVIEW, f"edge pipeline: {status}"
    if appearance_only and status == "present":
        return NEEDS_REVIEW, ("edge pipeline said present on appearance alone (--deep); appearance has "
                              "no measured noise band, so a person should confirm it")
    if certainty == "review":
        return NEEDS_REVIEW, f"edge pipeline said {status}, but within one measured sigma of flipping"
    return (PRESENT if status == "present" else MISSING), f"edge pipeline ({certainty})"


def reconcile(primary: str, second: str | None) -> tuple[str, str]:
    """(final outcome, rule): a Present call the classical check sees as Missing becomes Needs Review;
    nothing else changes (a disagreement the other way is recorded in the rule, not acted on)."""
    if primary == PRESENT and second == MISSING:
        return NEEDS_REVIEW, "the two inspectors disagree (edge pipeline Present, classical check Missing)"
    return primary, "edge pipeline" + ("" if second is None else f"; classical check {second}")


def second_opinion(photo_bgr: np.ndarray, labels: np.ndarray, parts) -> dict:
    """Classical inspector (Step 3, policy "both") on one photo: {part name: Decision}."""
    from .classification import Policy, classify, classify_large
    from .detection import measure_large_parts, measure_parts
    from .visibility import assess

    vis = assess(labels, parts)
    ms = {m.part: m for m in measure_parts(photo_bgr, labels, vis)}
    lms = {m.part: m for m in measure_large_parts(photo_bgr, labels, vis)}
    return {v.name: (classify_large(v, lms[v.name]) if v.name in lms else classify(v, ms.get(v.name), Policy("both")))
            for v in vis}
