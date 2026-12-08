"""Decision logic that does not need the assignment images."""
import numpy as np

from asbuilt import combine as C
from asbuilt.features import EdgeEvidence, Template
from asbuilt.pipeline import (MISSING, PRESENT, SUSPECT, UNCONFIRMED, ImageResult, PartResult,
                              Thresholds, decide, part_type, sibling_groups)
from asbuilt.report import verdict

TH = Thresholds()


def tpl(x0, y0, w, h, area=None):
    return Template(np.arange(4), np.arange(4), np.zeros(4, int), area or w * h, area or w * h, (x0, y0, x0 + w, y0 + h))


def ev(score, coverage):
    return EdgeEvidence(score, coverage, 0, 0, 0.0, score)


def result(outcomes: dict[str, str]) -> ImageResult:
    parts = [PartResult(n, i, "present", "", outcome=o) for i, (n, o) in enumerate(outcomes.items())]
    return ImageResult("case", "p.png", "p", 10, 10, {}, parts, 0.0)


def test_part_type_strips_the_instance_number():
    assert part_type("Bolts_M8_3") == "Bolts_M8"
    assert part_type("hex nut style 1 gradeab_iso-7_BRep_1.019") == "hex nut style 1 gradeab_iso-7_BRep_1"


def test_siblings_need_same_type_and_similar_shape():
    visible = {
        "bolt_1": tpl(0, 0, 40, 40), "bolt_2": tpl(100, 0, 42, 38), "bolt_3": tpl(200, 0, 40, 40),
        "bolt_4": tpl(300, 0, 20, 80),   # same type and area, seen edge-on (other shape): not a sibling
        "bolt_5": tpl(350, 0, 12, 12),   # same type and shape, far smaller: not a sibling
        "nut_1": tpl(400, 0, 40, 40),    # same shape, different type: not a sibling
    }
    sib = sibling_groups(visible)
    assert sorted(sib["bolt_1"]) == ["bolt_2", "bolt_3"]
    assert sib["bolt_4"] == [] and sib["bolt_5"] == [] and sib["nut_1"] == []


def test_verdict_wording():
    P, M, R, N = C.PRESENT, C.MISSING, C.NEEDS_REVIEW, C.NOT_INSPECTABLE
    assert verdict(result({"a": P, "b": P, "c": N})) == ("ok", "All 2 decided parts present")
    assert verdict(result({"a": M, "b": M, "c": P})) == ("bad", "2 of 3 decided parts missing")
    assert verdict(result({"a": P, "b": P, "c": R})) == ("ok", "All 2 decided parts present, 1 needs review")
    assert verdict(result({"a": M, "b": P, "c": R, "d": R}))[1] == "1 of 2 decided parts missing, 2 need review"


def test_outcome_counts_cover_all_four_outcomes():
    c = result({"a": C.PRESENT, "b": C.NEEDS_REVIEW, "c": C.NEEDS_REVIEW}).outcome_counts()
    assert c == {C.PRESENT: 1, C.MISSING: 0, C.NEEDS_REVIEW: 2, C.NOT_INSPECTABLE: 0}


# Erase-and-recheck: an outline that still matches after the part is erased from the photo
# comes from something else (the box edge a thin, edge-on part lies along) and proves nothing.

def test_outline_that_survives_erasing_the_part_is_unconfirmed():
    status, reason = decide(ev(0.98, 0.98), ev(0.86, 0.93), None, 0, TH)
    assert status == UNCONFIRMED and "erased" in reason


def test_outline_that_vanishes_when_the_part_is_erased_is_present():
    assert decide(ev(0.98, 0.98), ev(0.40, 0.45), None, 0, TH)[0] == PRESENT


def test_borderline_erased_outline_still_counts_as_gone():
    # real parts keep at most ~0.68 / 0.77 after erasing; the cut-off sits above that
    assert decide(ev(0.80, 0.85), ev(0.68, 0.77), None, 0, TH)[0] == PRESENT


def test_without_an_erase_check_the_edge_decision_stands():
    # large structural parts (box, plates) are not erased
    assert decide(ev(0.90, 0.90), None, None, 0, TH)[0] == PRESENT


def test_failed_outline_is_missing_whatever_the_erase_check_says():
    assert decide(ev(0.55, 0.56), ev(0.20, 0.10), None, 0, TH)[0] == MISSING
    assert decide(ev(0.55, 0.56), None, None, 0, TH)[0] == MISSING


def test_matching_siblings_confirm_a_part_its_outline_cannot():
    status, reason = decide(ev(0.98, 0.98), ev(0.86, 0.93), 0.95, 3, TH)
    assert status == PRESENT and "identical parts" in reason


def test_odd_one_out_is_suspect_even_with_an_unspecific_outline():
    assert decide(ev(0.90, 0.90), ev(0.86, 0.93), 0.60, 3, TH)[0] == SUSPECT
