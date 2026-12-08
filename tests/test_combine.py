"""Four outcomes (Present / Missing / Needs Review / Not Inspectable) and the reconcile rule (D1a, one-way: option B)."""
import pytest

from asbuilt.combine import MISSING, NEEDS_REVIEW, NOT_INSPECTABLE, PRESENT, outcome_of, reconcile


@pytest.mark.parametrize("status, certainty, want", [
    ("present", "clear", PRESENT),
    ("present", "borderline", PRESENT),
    ("present", "review", NEEDS_REVIEW),          # within one measured sigma of flipping
    ("missing", "borderline", MISSING),
    ("missing", "review", NEEDS_REVIEW),
    ("unconfirmed", "clear", NEEDS_REVIEW),       # outline matches with the part erased: proves nothing
    ("suspect", None, NEEDS_REVIEW),
    ("not_visible", None, NOT_INSPECTABLE),
])
def test_outcome_from_status_and_certainty(status, certainty, want):
    assert outcome_of(status, certainty)[0] == want


@pytest.mark.parametrize("primary, second, want", [
    (PRESENT, MISSING, NEEDS_REVIEW),             # second opinion sees no part: the only case it acts on
    (MISSING, PRESENT, MISSING),                  # its "present" also fires on neighbouring parts' edges: ignored
    (PRESENT, NEEDS_REVIEW, PRESENT),             # an unsure second opinion does not override
    (MISSING, NEEDS_REVIEW, MISSING),
    (MISSING, NOT_INSPECTABLE, MISSING),
    (PRESENT, None, PRESENT),                     # no second opinion for this part
    (NEEDS_REVIEW, PRESENT, NEEDS_REVIEW),
    (NOT_INSPECTABLE, PRESENT, NOT_INSPECTABLE),
])
def test_reconcile_only_downgrades_a_present_call(primary, second, want):
    assert reconcile(primary, second)[0] == want


def test_reconcile_says_why_and_records_an_ignored_disagreement():
    assert "disagree" in reconcile(PRESENT, MISSING)[1]
    assert "classical check Present" in reconcile(MISSING, PRESENT)[1]


def test_present_resting_on_appearance_alone_goes_to_review_with_the_true_reason():
    outcome, rule = outcome_of("present", "review", appearance_only=True)
    assert outcome == NEEDS_REVIEW
    assert "appearance" in rule and "sigma of flipping" not in rule


def test_stress_counts_any_part_whose_outcome_got_worse():
    from asbuilt.evaluate import newly_flagged
    before = {"a": PRESENT, "b": NEEDS_REVIEW, "c": MISSING, "d": NOT_INSPECTABLE, "e": PRESENT}
    after = {"a": NEEDS_REVIEW, "b": MISSING, "c": MISSING, "d": MISSING, "e": PRESENT}
    assert newly_flagged(before, after, skip=set()) == ["a", "b"]
    assert newly_flagged(before, after, skip={"b"}) == ["a"]
