"""Certainty words from measured score noise (decision D3a): review < 1 sigma <= borderline < 2 sigma <= clear."""
import json

import pytest

from asbuilt.certainty import Sigma, distance, load_sigma, word
from asbuilt.pipeline import MISSING, PRESENT, UNCONFIRMED, Thresholds

TH = Thresholds()                                           # edge 0.68 / 0.70, erased 0.75 / 0.82
SIG = Sigma(edge_score=0.02, edge_coverage=0.04, erased_score=0.03, erased_coverage=0.05)


def test_present_with_wide_margins_is_clear():
    d = distance(PRESENT, 0.80, 0.90, None, None, TH, SIG)  # (0.80-0.68)/0.02 = 6; (0.90-0.70)/0.04 = 5
    assert d == pytest.approx(5.0) and word(d) == "clear"


def test_present_decided_by_a_coverage_half_a_sigma_above_the_line_is_review():
    d = distance(PRESENT, 0.80, 0.72, None, None, TH, SIG)  # coverage margin 0.02 / 0.04 = 0.5
    assert d == pytest.approx(0.5) and word(d) == "review"


def test_missing_needs_every_failing_check_to_rise_so_the_largest_deficit_counts():
    d = distance(MISSING, 0.80, 0.64, None, None, TH, SIG)  # only coverage fails, 0.06 / 0.04 = 1.5
    assert d == pytest.approx(1.5) and word(d) == "borderline"
    d2 = distance(MISSING, 0.66, 0.50, None, None, TH, SIG)  # deficits 1.0 and 5.0: flipping needs both
    assert d2 == pytest.approx(5.0)


def test_present_after_erase_check_flips_only_if_both_erased_scores_reach_their_lines():
    # erased score 0.66 is 3 sigma below 0.75; erased coverage 0.85 is already above 0.82
    d = distance(PRESENT, 0.80, 0.90, 0.66, 0.85, TH, SIG)
    assert d == pytest.approx(3.0) and word(d) == "clear"


def test_unconfirmed_distance_is_the_smaller_erased_margin():
    d = distance(UNCONFIRMED, 0.80, 0.90, 0.78, 0.92, TH, SIG)  # (0.78-0.75)/0.03 = 1; (0.92-0.82)/0.05 = 2
    assert d == pytest.approx(1.0)


def test_band_edges():
    assert word(0.999) == "review" and word(1.0) == "borderline" and word(1.999) == "borderline" and word(2.0) == "clear"


def test_load_sigma_reads_the_measured_file(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"sigma": {"edge_score": 0.1, "edge_coverage": 0.2, "erased_score": 0.3,
                                       "erased_coverage": 0.4}, "n_samples": 5}))
    assert load_sigma(p) == Sigma(0.1, 0.2, 0.3, 0.4)
