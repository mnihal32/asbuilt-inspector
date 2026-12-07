"""Decision logic that does not need the assignment images."""
import json
from pathlib import Path

import numpy as np

from asbuilt.evaluate import score_image
from asbuilt.features import Template
from asbuilt.pipeline import (MISSING, NOT_VISIBLE, PRESENT, SUSPECT, ImageResult, PartResult, _conf,
                              part_type, sibling_groups)
from asbuilt.report import verdict

KEY = Path(__file__).resolve().parents[1] / "eval" / "answer_key.json"


def tpl(x0, y0, w, h, area=None):
    return Template(np.arange(4), np.arange(4), np.zeros(4, int), area or w * h, area or w * h, (x0, y0, x0 + w, y0 + h))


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
    assert verdict(result({"a": PRESENT, "b": PRESENT, "c": NOT_VISIBLE})) == ("ok", "All 2 visible parts present")
    assert verdict(result({"a": MISSING, "b": MISSING, "c": PRESENT}))[1] == "2 of 3 visible parts missing"
    assert verdict(result({"a": SUSPECT, "b": PRESENT}))[1] == "1 of 2 visible parts suspect"
    assert verdict(result({"a": MISSING, "b": SUSPECT, "c": PRESENT}))[1] == "1 missing and 1 suspect, of 3 visible parts"


def test_answer_key_shape():
    key = json.loads(KEY.read_text())
    for case in ("TestCase1", "TestCase2"):
        for photo, entry in key[case].items():
            assert photo.endswith(".png") and isinstance(entry["absent"], list) and entry["why"]
