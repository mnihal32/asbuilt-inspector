"""End-to-end decisions on the assignment photos (skipped when ../data is absent)."""
from pathlib import Path

import pytest

from asbuilt.dataset import discover_cases
from asbuilt.combine import OUTCOMES
from asbuilt.pipeline import MISSING, PRESENT, UNCONFIRMED, Inspector

DATA = Path(__file__).resolve().parents[2] / "data"
needs_data = pytest.mark.skipif(not DATA.exists(), reason="assignment data not present")


@needs_data
def test_testcase2_edge_on_side_bolts_are_unconfirmed_not_present():
    (case,) = discover_cases(DATA / "TestCase2")
    insp = Inspector(case, use_deep=False)
    st = {p.name: p.status for p in insp.inspect(case.real_paths[0]).parts}
    # thin side bolts seen edge-on along the box silhouette: their outline stays when they are erased
    assert st["Bolts_M10_1"] == UNCONFIRMED and st["Bolts_M10_5"] == UNCONFIRMED
    # face-on plate bolts: outline vanishes when erased, so their presence is proven
    assert st["Bolts_M8_3"] == PRESENT and st["Bolts_M8_4"] == PRESENT
    assert st["Bolts_M8_1"] == MISSING and st["Bolts_M8_2"] == MISSING
    assert st["Box"] == PRESENT and st["Side cover-1"] == PRESENT


@needs_data
def test_testimage3_scribbled_head_is_within_noise_of_the_line_so_its_certainty_is_review():
    """main called it missing by a coverage margin of 0.008; that is under one measured sigma (D3a)."""
    (case,) = discover_cases(DATA / "TestCase1")
    insp = Inspector(case, use_deep=False)
    photo = next(p for p in case.real_paths if p.name == "BG_00_TestImage3.png")
    r = {p.name: p for p in insp.inspect(photo).parts}["hex nut style 1 gradeab_iso-7_BRep_1.017"]
    assert r.status == MISSING and r.certainty == "review" and r.distance_sigma < 1.0


@needs_data
def test_every_part_gets_one_of_four_outcomes_and_the_testcase2_calls_hold():
    (case,) = discover_cases(DATA / "TestCase2")
    parts = {p.name: p for p in Inspector(case).inspect(case.real_paths[0]).parts}
    assert all(p.outcome in OUTCOMES for p in parts.values())
    assert parts["Bolts_M8_1"].outcome == "Missing" and parts["Bolts_M8_2"].outcome == "Missing"
    assert parts["Bolts_M8_3"].outcome == "Present" and parts["Bolts_M8_4"].outcome == "Present"
    assert parts["Bolts_M10_1"].outcome == "Needs Review"            # edge-on: unconfirmed
    assert parts["Bolts_M8_4"].second_outcome == "Needs Review"      # unsure second opinion: no override
