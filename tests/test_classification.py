import numpy as np
import pytest

from asbuilt.classification import Policy, classify, classify_large
from asbuilt.detection import LargeMeasurement, Measurement
from asbuilt.visibility import PartVisibility

INSPECTABLE = PartVisibility("bolt", 2, "inspectable", 2000, 1, 1800, (0, 0, 50, 50))


def _m(grad=5.0, spread=5.0, bright=5.0, dark=5.0, bg=0.0, face_on=False, pos=1.0, cons=3.0, core=3.0):
    margin = {"grad_ratio": grad, "spread_ratio": spread, "bright_frac": bright, "dark_frac": dark}
    structure = {"face_on": face_on}
    if face_on:
        margin.update(edge_ring_consistency=cons, core_ratio=core)
        structure.update(edge_ring_pos=pos)
    empty = np.zeros((2, 2), bool)
    return Measurement("bolt", 2, "panel", 5, 100, 100, bg, {}, {}, 40, (0, 0, 2, 2), empty, empty,
                       margin=margin, structure=structure)


def test_not_inspectable_part():
    v = PartVisibility("nut", 3, "not_inspectable", 30, 12, 0)
    assert classify(v, None).outcome == "Not Inspectable"
    assert classify(PartVisibility("nut", 4, "not_in_view", 0, 0, 0), None).outcome == "Not Inspectable"


def test_region_indistinguishable_from_bare_surface_is_missing():
    d = classify(INSPECTABLE, _m(grad=-4.0, spread=-7.0, bright=-1.0, dark=-1.0))
    assert d.outcome == "Missing" and "bare surface" in d.reason


def test_textured_part_not_seen_face_on_is_present():
    assert classify(INSPECTABLE, _m()).outcome == "Present"


def test_face_on_head_confirmed_by_both_structure_checks_is_present():
    assert classify(INSPECTABLE, _m(face_on=True, pos=1.0, cons=2.0, core=2.0)).outcome == "Present"


def test_face_on_empty_opening_is_missing():
    d = classify(INSPECTABLE, _m(face_on=True, pos=0.68, cons=3.0, core=-0.5))
    assert d.outcome == "Missing" and "opening" in d.reason


def test_structure_checks_disagreeing_means_needs_review():
    d = classify(INSPECTABLE, _m(face_on=True, pos=0.70, cons=3.0, core=2.0))
    assert d.outcome == "Needs Review"


def test_inconsistent_ring_means_needs_review():
    assert classify(INSPECTABLE, _m(face_on=True, pos=1.0, cons=-2.0, core=2.0)).outcome == "Needs Review"


def test_part_on_the_object_outline_needs_review():
    d = classify(INSPECTABLE, _m(bg=0.35))
    assert d.outcome == "Needs Review" and "background" in d.reason


def test_brightness_only_difference_needs_review():
    assert classify(INSPECTABLE, _m(grad=-0.5, spread=1.5, bright=-1.8, dark=-4.5)).outcome == "Needs Review"


def test_missing_null_statistics_need_review():
    assert classify(INSPECTABLE, _m(grad=float("nan"))).outcome == "Needs Review"


@pytest.mark.parametrize("variant,expected", [
    ("contrast", "Present"),          # structure ignored
    ("ring", "Missing"),              # ring inside + consistent decides alone
    ("core", "Present"),              # textured core decides alone
    ("both", "Needs Review"),         # they disagree
])
def test_single_feature_variants_for_evaluation(variant, expected):
    m = _m(face_on=True, pos=0.70, cons=3.0, core=2.0)
    assert classify(INSPECTABLE, m, Policy(structure=variant)).outcome == expected


def test_large_part_outline_check():
    big = PartVisibility("box", 1, "inspectable", 10 ** 6, 1, 10 ** 6, (0, 0, 1000, 1000))
    assert classify_large(big, LargeMeasurement("box", 1, 0.9, 4.0, 36, 5000, 10)).outcome == "Present"
    assert classify_large(big, LargeMeasurement("box", 1, 0.2, -1.0, 36, 5000, 10)).outcome == "Needs Review"
