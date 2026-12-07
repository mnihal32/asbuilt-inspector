"""Decision logic that does not need the assignment images."""
import json
from pathlib import Path

import numpy as np

from asbuilt.evaluate import score_image
from asbuilt.features import EdgeEvidence, Template
from asbuilt.pipeline import (MISSING, NOT_VISIBLE, PRESENT, SUSPECT, UNCONFIRMED, ImageResult, PartResult,
                              Thresholds, _conf, decide, part_type, sibling_groups)
from asbuilt.report import verdict

KEY = Path(__file__).resolve().parents[1] / "eval" / "answer_key.json"
TH = Thresholds()


def tpl(x0, y0, w, h, area=None):
    return Template(np.arange(4), np.arange(4), np.zeros(4, int), area or w * h, area or w * h, (x0, y0, x0 + w, y0 + h))


def ev(score, coverage):
    return EdgeEvidence(score, coverage, 0, 0, 0.0, score)


def result(statuses: dict[str, str]) -> ImageResult:
    parts = [PartResult(n, i, s, 0.9, "") for i, (n, s) in enumerate(statuses.items())]
    return ImageResult("case", "p.png", "p", 10, 10, {}, parts, 0.0)


def test_confidence_is_half_on_the_threshold_and_rises_smoothly():
    assert _conf(0.0, 0.05) == 0.5
    assert 0.70 < _conf(0.05, 0.05) < 0.76      # one scale unit from the line
    assert _conf(0.02, 0.05) < _conf(0.05, 0.05) < _conf(0.2, 0.05)
    assert _conf(-0.05, 0.05) == _conf(0.05, 0.05)  # symmetric: distance, not sign
    assert _conf(5.0, 0.05) == 0.99             # capped: never claims certainty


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


def test_linked_flag_is_accepted_but_counted_apart():
    res = result({"head": SUSPECT, "washer": SUSPECT, "box": PRESENT, "hidden": NOT_VISIBLE})
    s = score_image(res, absent={"head"}, linked={"washer"})
    assert (s.tp, s.fn, s.fp, s.lk, s.tn) == (1, 0, 0, 1, 1)
    assert s.n == 3 and s.accuracy == 1.0
    s2 = score_image(res, absent={"head"})       # without the linked rule the washer is a false alarm
    assert s2.fp == 1


def test_missing_part_reported_present_is_a_miss():
    s = score_image(result({"head": PRESENT, "box": PRESENT}), absent={"head"})
    assert (s.tp, s.fn, s.tn) == (0, 1, 1)


def test_verdict_wording():
    assert verdict(result({"a": PRESENT, "b": PRESENT, "c": NOT_VISIBLE})) == ("ok", "All 2 checked parts present")
    assert verdict(result({"a": MISSING, "b": MISSING, "c": PRESENT}))[1] == "2 of 3 checked parts missing"
    assert verdict(result({"a": SUSPECT, "b": PRESENT}))[1] == "1 of 2 checked parts suspect"
    assert verdict(result({"a": MISSING, "b": SUSPECT, "c": PRESENT}))[1] == "1 missing and 1 suspect, of 3 checked parts"
    assert verdict(result({"a": PRESENT, "b": PRESENT, "c": UNCONFIRMED})) == (
        "ok", "All 2 checked parts present, 1 unconfirmed")
    assert verdict(result({"a": MISSING, "b": PRESENT, "c": UNCONFIRMED}))[1] == "1 of 2 checked parts missing, 1 unconfirmed"


# Erase-and-recheck: an outline that still matches after the part is erased from the photo
# comes from something else (the box edge a thin, edge-on part lies along) and proves nothing.

def test_outline_that_survives_erasing_the_part_is_unconfirmed():
    status, conf, reason = decide(ev(0.98, 0.98), ev(0.86, 0.93), None, 0, TH)
    assert status == UNCONFIRMED and 0.5 <= conf <= 0.99
    assert "erased" in reason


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
    status, _, reason = decide(ev(0.98, 0.98), ev(0.86, 0.93), 0.95, 3, TH)
    assert status == PRESENT and "identical parts" in reason


def test_odd_one_out_is_suspect_even_with_an_unspecific_outline():
    assert decide(ev(0.90, 0.90), ev(0.86, 0.93), 0.60, 3, TH)[0] == SUSPECT


def test_unconfirmed_parts_are_not_scored_but_an_absent_one_is_a_miss():
    s = score_image(result({"head": PRESENT, "edge_on": UNCONFIRMED}), absent=set())
    assert s.n == 1 and s.tn == 1
    s2 = score_image(result({"edge_on": UNCONFIRMED, "box": PRESENT}), absent={"edge_on"})
    assert s2.fn == 1 and s2.tp == 0


def test_answer_key_shape():
    key = json.loads(KEY.read_text())
    for case in ("TestCase1", "TestCase2"):
        for photo, entry in key[case].items():
            assert photo.endswith(".png") and isinstance(entry["absent"], list) and entry["why"]
