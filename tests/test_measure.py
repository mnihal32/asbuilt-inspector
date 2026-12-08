"""Part 2 proof of concept: px and % first, mm only as a labelled extra (decision 3B), no hard-coded names (X1)."""
from pathlib import Path

import pytest

from asbuilt.dataset import discover_cases
from asbuilt.measure import describe_delta, displacement_demo, pick_demo_part
from asbuilt.pipeline import Inspector
from asbuilt.report import layout_cases

DATA = Path(__file__).resolve().parents[2] / "data"
needs_data = pytest.mark.skipif(not DATA.exists(), reason="assignment data not present")


def test_describe_delta():
    assert describe_delta((40, 0)) == "40 px right"
    assert describe_delta((0, 60)) == "60 px down"
    assert describe_delta((-50, -50)) == "50 px left, 50 px up"


def test_layout_puts_the_single_photo_case_first_and_the_many_photo_case_in_the_grid():
    assert layout_cases({"TestCase1": 4, "TestCase2": 1}) == ("TestCase2", "TestCase1")
    assert layout_cases({"A": 3}) == ("A", "A")
    assert layout_cases({"A": 1, "B": 1}) == ("B", "A")


@needs_data
def test_demo_part_is_found_without_naming_it_and_mm_is_optional():
    (case,) = discover_cases(DATA / "TestCase1")
    insp = Inspector(case, use_second=False)
    target = pick_demo_part(insp)
    assert target == "hex nut style 1 gradeab_iso-7_BRep_1.020"           # the centre bolt head
    assert pick_demo_part(insp, among={"large_washer_2"}) is None          # a ring is never picked
    demo = displacement_demo(insp, case.real_paths[0], target, [(40, 0)], px_per_mm=None)
    m = demo["moves"][0]
    assert m["err_px"] is not None and m["err_pct"] is not None and m["err_mm"] is None
    assert demo["noise_px_median"] <= demo["noise_px_max"] and demo["noise_mm_median"] is None
