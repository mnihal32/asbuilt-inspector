from pathlib import Path

import numpy as np
import pytest

from asbuilt.dataset import Part, discover_cases
from asbuilt.validation import validate, validate_case

DATA = Path(__file__).resolve().parents[2] / "data"
needs_data = pytest.mark.skipif(not DATA.exists(), reason="assignment data not present")


def _raw_red(labels):
    raw = np.zeros(labels.shape + (3,), np.uint8)
    raw[..., 2] = labels
    return raw


def codes(issues, level=None):
    return {i.code for i in issues if level is None or i.level == level}


def test_clean_inputs_have_no_issues():
    lab = np.zeros((20, 30), np.uint8)
    lab[2:8, 2:8] = 1
    issues = validate(_raw_red(lab), [Part("a", 1), Part("b", 2)], (20, 30), {"photo.png": (20, 30)})
    assert issues == []


def test_mask_value_missing_from_part_list_is_an_error():
    lab = np.zeros((20, 30), np.uint8)
    lab[2:8, 2:8] = 9
    issues = validate(_raw_red(lab), [Part("a", 1)], (20, 30), {"photo.png": (20, 30)})
    assert "unknown_mask_value" in codes(issues, "error")


def test_duplicate_stencil_values_are_an_error():
    lab = np.zeros((20, 30), np.uint8)
    issues = validate(_raw_red(lab), [Part("a", 1), Part("b", 1)], (20, 30), {"p.png": (20, 30)})
    assert "duplicate_stencil_value" in codes(issues, "error")


def test_conflicting_mask_channels_are_a_warning():
    lab = np.zeros((20, 30), np.uint8)
    lab[2:8, 2:8] = 1
    raw = _raw_red(lab)
    raw[10:12, 10:12, 1] = 1          # green carries different part ids
    issues = validate(raw, [Part("a", 1)], (20, 30), {"p.png": (20, 30)})
    assert "ambiguous_mask_channels" in codes(issues, "warning")


def test_photo_size_mismatch_warns_and_aspect_mismatch_errors():
    lab = np.zeros((20, 30), np.uint8)
    parts = [Part("a", 1)]
    same_aspect = validate(_raw_red(lab), parts, (20, 30), {"big.jpg": (40, 60)})
    assert "photo_resized" in codes(same_aspect, "warning")
    other_aspect = validate(_raw_red(lab), parts, (20, 30), {"odd.jpg": (40, 40)})
    assert "photo_aspect_mismatch" in codes(other_aspect, "error")


@needs_data
@pytest.mark.parametrize("case_dir", ["TestCase1", "TestCase2"])
def test_shared_data_passes_validation(case_dir):
    (case,) = discover_cases(DATA / case_dir)
    assert [i for i in validate_case(case) if i.level == "error"] == []
