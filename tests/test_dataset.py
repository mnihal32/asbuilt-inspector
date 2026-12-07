import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from asbuilt.dataset import decode_mask, discover_cases, load_parts, photo_label

DATA = Path(__file__).resolve().parents[2] / "data"
needs_data = pytest.mark.skipif(not DATA.exists(), reason="assignment data not present")


def test_decode_mask_picks_channel_with_stencil_values():
    labels = np.zeros((4, 5), np.uint8)
    labels[1:3, 1:4] = 7
    raw = np.zeros((4, 5, 4), np.uint8)  # B, G, R, A
    raw[:, :, 2] = labels                 # values live in red
    raw[:, :, 3] = 255                    # alpha is constant noise
    out = decode_mask(raw, [7])
    assert out.ndim == 2
    assert (out == labels).all()


def test_load_parts_accepts_any_first_key(tmp_path):
    p = tmp_path / "parts.json"
    p.write_text(json.dumps({"0000_00.bmp": [{"NodeId": 0, "Name": "Box", "StencilValue": 32}]}))
    parts = load_parts(p)
    assert parts[0].name == "Box" and parts[0].value == 32


def test_email_naming_layout_is_discovered(tmp_path):
    img = np.zeros((8, 8, 3), np.uint8)
    cv2.imwrite(str(tmp_path / "A1_Real.jpeg"), img)
    cv2.imwrite(str(tmp_path / "A1_CAD.png"), img)
    cv2.imwrite(str(tmp_path / "A1_Mask.png"), img)
    (tmp_path / "A1_PartNamesToPixelMap.json").write_text(json.dumps({"A1_Mask.png": [{"Name": "bolt", "StencilValue": 1}]}))
    cases = discover_cases(tmp_path)
    assert len(cases) == 1
    c = cases[0]
    assert c.cad_path.name == "A1_CAD.png" and c.mask_path.name == "A1_Mask.png"
    assert [p.name for p in c.real_paths] == ["A1_Real.jpeg"]


def test_photo_label():
    assert photo_label(Path("BG_00.png")) == "Original photo"
    assert photo_label(Path("BG_00_TestImage2.png")) == "TestImage2"


@needs_data
def test_testcase1_layout():
    (case,) = discover_cases(DATA / "TestCase1")
    assert len(case.parts) == 32
    assert [p.name for p in case.real_paths] == [
        "BG_00.png", "BG_00_TestImage.png", "BG_00_TestImage2.png", "BG_00_TestImage3.png"]
    mask = case.load_mask()
    assert mask.shape == (3024, 4032)
    assert len(set(np.unique(mask)) - {0}) == 29  # 29 of 32 parts visible in this view


@needs_data
def test_testcase2_json_key_mismatch_is_fine():
    (case,) = discover_cases(DATA / "TestCase2")
    assert len(case.parts) == 32
    assert case.load_mask().shape == (2176, 2902)
