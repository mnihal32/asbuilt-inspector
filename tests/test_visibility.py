from pathlib import Path

import numpy as np
import pytest

from asbuilt.dataset import Part, discover_cases
from asbuilt.visibility import assess

DATA = Path(__file__).resolve().parents[2] / "data"
needs_data = pytest.mark.skipif(not DATA.exists(), reason="assignment data not present")


def _labels():
    lab = np.zeros((60, 80), np.int32)
    lab[10:50, 10:50] = 5            # solid 40x40 square
    lab[5, 55:75] = 6                # 1-px line: a render sliver, no interior
    lab[20, 60] = 6
    lab[30, 70] = 6                  # scattered single pixels of the same part
    return lab


def test_solid_part_is_inspectable_and_reports_its_solid_core():
    vis = {v.name: v for v in assess(_labels(), [Part("plate", 5)], min_solid_px=100)}
    p = vis["plate"]
    assert p.status == "inspectable"
    assert p.raw_px == 1600
    assert p.largest_solid_px == 38 * 38   # 3x3 erosion of a 40x40 square
    assert p.bbox == (10, 10, 50, 50)      # x0, y0, x1, y1 (end-exclusive)


def test_sliver_only_part_is_not_inspectable():
    (p,) = assess(_labels(), [Part("washer", 6)], min_solid_px=1)
    assert p.status == "not_inspectable"
    assert p.raw_px == 22 and p.largest_solid_px == 0
    assert p.pieces == 3


def test_part_missing_from_mask_is_not_in_view():
    (p,) = assess(_labels(), [Part("hidden_nut", 7)])
    assert p.status == "not_in_view" and p.raw_px == 0 and p.bbox is None


def test_small_solid_part_below_minimum_is_not_inspectable():
    (p,) = assess(_labels(), [Part("plate", 5)], min_solid_px=2000)
    assert p.status == "not_inspectable"


@needs_data
@pytest.mark.parametrize("case_dir,expected", [
    ("TestCase1", {"box", "large_washer_1", "large_washer_2", "large_washer_3", "large_washer_4",
                   "large_washer_5", "M8_nuts_3",
                   *(f"hex nut style 1 gradeab_iso-7_BRep_1.{n}" for n in
                     ("017", "018", "019", "020", "021", "003", "028"))}),
    ("TestCase2", {"Box", "Side cover-1", "Bolts_M8_1", "Bolts_M8_2", "Bolts_M8_3", "Bolts_M8_4",
                   "Bolts_M10_1", "Bolts_M10_5"}),
])
def test_real_cases_inspectable_parts(case_dir, expected):
    (case,) = discover_cases(DATA / case_dir)
    vis = assess(case.load_mask(), case.parts)
    assert {v.name for v in vis if v.status == "inspectable"} == expected
    assert len(vis) == 32
