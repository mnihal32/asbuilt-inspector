"""End-to-end decisions on the assignment photos (skipped when ../data is absent)."""
from pathlib import Path

import pytest

from asbuilt.dataset import discover_cases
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
